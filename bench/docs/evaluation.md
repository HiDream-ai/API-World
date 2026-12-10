# Evaluation Guide

This guide documents the end-to-end evaluation pipeline, semantic and quantitative scoring formulas, VLM API requirements, CLI commands, checkpoint recovery, and output file formats for API World Bench.

## Pipeline overview

For each run, `api-world-bench evaluate` executes six deterministic stages:

1. **Contract & input verification**: Exports the frozen contract (`benchmark/public.json`, `benchmark/scoring.json`), verifies every initial image SHA-256, and hashes every submitted video.
2. **Video decoding**: Decodes each submitted video with PyAV (`av`) while preserving exact original presentation timestamps (`PTS`) and time bases (supporting variable frame rates). Missing or undecodable videos are marked `invalid_submission` and score `0`.
3. **Semantic verification**: Sends whole-video timestamped frames (`8 fps`) and the initial reference image to the VLM judge, with an optional single same-context follow-up round of consecutive original frames when the judge flags ambiguity.
4. **First-frame calibration**: For the 31 mixed task families (868 episodes), loads the SHA-256-verified calibration record (`calibration/<scene>/realistic.json`), projects coordinates if resolution differs, and runs SAM 3 instance localization on the submitted video's decoded first frame.
5. **Tracking & quantitative measurement**: Tracks required objects with SAM 3 (using content-hashed mask caches protected by per-video file locks) and computes every numerical metric from the observed intervals and original timestamps.
6. **Scoring & reporting**: Combines step-level semantic scores, numerical accuracy, and matched physical ratios into JSON, CSV, and interactive HTML reports.

## Semantic verification

### Frame sampling and responsibility boundary

The VLM receives:
- The episode's English generation prompt.
- The task-specific checklist with each check's step rubric (`sequence` flag and per-step criteria).
- `numeric_scoring_scope`, explicitly listing which numerical accuracies belong to the quantitative backend.
- The reference image (`dataset/<scene>/first_frame.png`).
- Frames sampled at `8 fps` across the complete video (nearest original PTS to `0.125 s` intervals, always including the first and last frames), encoded as `832 × 480` JPEG (quality 95, 4:4:4 subsampling, `detail="high"`), each labeled with its exact original PTS in seconds and frame index.

The judge evaluates whether required objects, actions, mechanisms, directions, discrete interactions, and causal order actually occur. Numerical errors within `numeric_scoring_scope` (such as placement offset, rotation angle error, speed/acceleration error, or `TC` timing offset) must not cause semantic failure—those errors are scored by the quantitative stage.

### Step-level semantic scoring (`completed_steps`)

Each semantic check defines a rubric of weighted action steps in `api_world_bench/milestones.py`:
- **Ordered rubric (`sequence: true`)**: Steps must appear in order with chronological frame evidence (`max(evidence_step) >= earliest`). Credit accumulates across the valid prefix until the first missing or out-of-order step.
- **Unordered rubric (`sequence: false`)**: Each supported step earns its weight independently.

The check score is $100 \times \frac{\sum w_{\text{earned}}}{\sum w_{\text{total}}} \in [0, 100]$. Episode `semantic_score` is the weighted sum of check scores using each task's semantic branch weights (defined in `api_world_bench/scoring.py`).

### Single-round consecutive-frame refinement

If `8 fps` sampling leaves a required interaction ambiguous, the judge may return `verdict: null` together with `refine_range_s: [start_s, end_s]` within the video's original PTS bounds. The evaluator brackets every requested interval to the enclosing original frames, deduplicates overlapping ranges, and appends **all consecutive original full frames** to the exact same conversation (replaying full assistant output, including `reasoning.encrypted_content`). Only one supplemental round is permitted, and final verdicts must be strictly `pass` or `fail`.

### VLM API requirements, budgets, and retries

The semantic client (`api_world_bench/semantic.py`) targets an OpenAI **Responses API** service (`POST <base_url>/responses`) with:
- Vision input support (`input_image` data URLs, `detail="high"`).
- Streaming SSE (`stream: true`) with terminal events (`response.completed` / `response.failed` / `response.incomplete`).
- Strict structured outputs (`text.format.type = "json_schema"`, `strict: true`).
- Stateless multi-turn replay (`store: false`, `truncation: "disabled"`, `include: ["reasoning.encrypted_content"]`).
- Configurable reasoning (`reasoning: {"effort": "high"}`, `max_output_tokens: 16384`).

Preflight budget guards (frozen in `benchmark/scoring.json`, never truncating or subsampling):
- Context limit: `1,050,000` estimated tokens (`1,024` est. tokens/image + UTF-8 JSON bytes + `16,384` output + `8,192` reserve).
- Maximum images per request: `1,500`; maximum request payload: `512 MiB`; timeout: `1,800 s`.

Retry behavior:
- **Transient transport/server errors** (connection/stream breaks, HTTP `408`/`409`/`429`/`5xx`, retryable error codes such as `server_error`, `rate_limit_exceeded`, `timeout`, `overloaded_error`): 1 immediate identical transport retry, then queued for up to **3 retry rounds** with a **30 s** delay between rounds (configurable with `--semantic-retry-delay` and `--semantic-unlimited-retries`). Completed initial stages are checkpointed in `semantic-checkpoints/` and reused without re-sending.
- **Permanent errors** (invalid key, quota/billing exhaustion, `model_not_found`, refusal, truncated output, invalid JSON schema, budget overflow): never retried; recorded as `evaluator_error`.

## Quantitative measurement and scoring formulas

### Calibration, tracking, and measurement windows

- **Calibration**: First-frame calibration uses reviewed annotations in `calibration/<scene>/realistic.json` bound to the reference image SHA-256. Frontoparallel rectangles/grids use affine fitting; oblique planes use homography; constrained side-view scenes use 1D weak-perspective scale when justified. Persistent camera drift or unphysical object-size change invalidates fixed first-frame scale.
- **Tracking**: SAM 3 tracks required roles across the decoded frames. Masks are cached under `.cache/sam3/` and `.cache/sam3-first-frame/` using hashes of video content, checkpoint SHA-256, and prompts.
- **Windows**: The judge supplies coarse `measurement_windows` for observed phases. When a window is `null` or `--numeric-only` is used, `api_world_bench/numeric_windows.py` attempts to locate the phase from observed trajectories and original PTS. Only `TC` families score exact event times (`bracket_midpoint`); non-`TC` release/start/wait timing is judged approximately in the semantic stage. Derivative fits require at least 5 clear samples (`0.25 s` velocity / `0.40 s` acceleration window) and never bridge occlusions or phase transitions.

### Metric scoring primitives

Numerical errors are mapped to $[0, 100]$ via three primitives (`api_world_bench/core.py`):

- **Linear tolerance (`mode = "C"`)**:
  $$C(e, \tau) = 100 \cdot \max\!\left(0,\, 1 - \frac{e}{\tau}\right)$$
- **Relative target error (`mode = "Q"`)**:
  $$Q(a, t) = C(|a - t|, |t|) = 100 \cdot \max\!\left(0,\, 1 - \frac{|a - t|}{|t|}\right)$$
- **Symmetric positive ratio (`mode = "B"`)**:
  $$B(a, t) = 100 \cdot \frac{\min(a, t)}{\max(a, t)} \quad (a > 0,\; t > 0;\text{ otherwise } 0)$$

When an observation bounds a score to an interval (e.g., partial visibility or timing bracket), the midpoint of the score bounds is used before composing products or sums. Unmeasurable metrics (`status = "fail"`) and rule-zero outcomes (`status = "missing_event"`) receive `0.0`.

### Episode score and aggregation

1. **Tasks with quantitative metrics (31 families)**:
   - The numerical score $N$ evaluates `numeric_expression(task.core)` without gating on semantic pass/fail verdicts (renormalizing weights within each numerical sum group).
   - For **`PF01`–`PF05`**, $N$ is scaled by a matched-condition physical ratio factor:
     $$N = A_{\text{phys}} \cdot \left(0.9 + 0.1 \cdot \frac{R}{100}\right)$$
     where $A_{\text{phys}}$ is the unadjusted numerical score and $R \in [0, 100]$ is computed with $B(\cdot, \cdot)$:
     - `PF01`–`PF04`: pairwise ratio comparisons across different instruction conditions within the **same visual scene** (comparing `Q_displacement`, `Q_bounce`, `Q_stop_distance`, and `Q_acceleration`, respectively). When diagnosing cross-episode ratios with `--only`, include all matched variants of the visual scene together.
     - `PF05`: within-episode red-to-blue speed ratio compared against the prescribed mass-determined target ratio.
   - The episode score combines step-level semantic credit and numerical accuracy using the weights frozen in `benchmark/scoring.json` (currently `0.30` semantic and `0.70` numeric):
     $$\text{Score} = 0.30 \cdot S_{\text{semantic}} + 0.70 \cdot N$$
2. **Semantic-only tasks (7 families: `SU03`, `PF06`, `CR01`, `CC01`–`CC04`)**:
   $$\text{Score} = S_{\text{semantic}}$$
3. **Hierarchical aggregation**:
   - **Family score**: mean of all 28 episode scores in the family.
   - **Dimension score**: mean of all family scores in the dimension (`SU`, `TC`, `PF`, `CR`, `PL`, `CC`, `CP`).
   - **Overall score**: equal mean of the 7 dimension scores (reported only for complete 1,064-episode runs; diagnostic `--only` runs report `subset_score`).
   - Aggregation uses full unrounded floats; published JSON/CSV/HTML scores are rounded to one decimal place.
   - Reports also include separate `lab` and `everyday` breakdowns and `appearance_deltas` measuring score differences across visual appearances on shared variants `01`–`03`.

## CLI reference

All subcommands accept the global option `--root <path>` (default: repository checkout root) before the subcommand name.

### `prepare`

Validate all public inputs and export `public.json`, `scoring.json`, and `release.json`, printing the `contract_hash`.

```bash
api-world-bench prepare --out runs/prepared
```

### `evaluate`

Run semantic verification, quantitative measurement, and reporting on a submission.

```bash
api-world-bench evaluate --submission submission.json --out runs/my-model [options]
```

| Flag | Default | Description |
| --- | --- | --- |
| `--submission <path>` | required | Path to submission JSON mapping episode IDs to video paths |
| `--out <path>` | required | Output directory (must be empty unless `--resume` is set) |
| `--only <id ...>` | all 1,064 | Evaluate a diagnostic subset of episode IDs (reports `subset_score`, not `overall`) |
| `--resume` | off | Resume an interrupted run in the same `--out` directory |
| `--semantic-workers <int>` | `1` | Max concurrent VLM semantic evaluations (adjustable on `--resume`) |
| `--numeric-workers <int>` | `1` | Max concurrent SAM 3 tracking/numeric worker processes (adjustable on `--resume`; each uses GPU VRAM) |
| `--vlm-model <name>` | `gpt-6.2-sol` | Responses API model name |
| `--vlm-url <url>` | `OPENAI_BASE_URL` or OpenAI | Override API base URL |
| `--vlm-env-file <path>` | process env | Read `OPENAI_API_KEY` / `OPENAI_BASE_URL` from a key=value file (parsed as data, never executed) |
| `--vlm-revision <label>` | none | Optional service revision tag recorded in `run.json` |
| `--sam-checkpoint <path>` | `$SAM3_CHECKPOINT` or `checkpoints/sam3.pt` | Path to `sam3.pt` |
| `--semantic-retry-delay <float>` | `30.0` | Seconds between semantic retry rounds; `0` disables waiting (persisted on `--resume`) |
| `--semantic-unlimited-retries` | off | Retry transient semantic errors without a 3-round cap and require semantic completion before numeric stage (persisted on `--resume`) |
| `--semantic-replay <path>` | none | Replay verified semantic checks and windows from a provenance JSON without calling the VLM (mutually exclusive with `--numeric-only`) |
| `--numeric-only` | off | Skip VLM calls (no API credentials read); semantic score remains `pending_semantic` |
| `--tracking {sam3,color}` | `sam3` | Tracking backend (`color` is diagnostic only) |

### `audit-initials`

Audit first-frame SAM 3 localization and calibration on benchmark initial images (or on every submitted video's decoded first frame with `--submission`):

```bash
api-world-bench audit-initials --only SU01_lab --out runs/initial-audit
api-world-bench audit-initials --submission submission.json --only SU01_lab_01 --out runs/sub-audit
```

Supports `--sam-checkpoint`, `--submission`, and `--only` (scene IDs without `--submission`, episode IDs with `--submission`). Returns `0` when all audited frames calibrate and localize every expected visible object, or `2` otherwise.

### `score`

Recompute reports from existing `episodes/*.json` measurements produced under the exact same frozen `contract_hash`:

```bash
api-world-bench score --measurements runs/my-model/episodes --out runs/rescored [--only ...]
```

### Diagnostic helpers

- `python -m api_world_bench.numeric_replay --base-run <dir> --out <dir> --families <F ...> [--numeric-workers 8]`: Maintainer utility for provenance-preserving numerical recomputation on selected task families from a completed run without new VLM requests.

### Exit codes

- `0`: Run completed with no evaluator/service errors (normal task failures and missing videos are valid evaluation outcomes and still return `0`).
- `2`: Unresolved evaluator, API, calibration, or validation errors occurred; affected episode/family/dimension/overall scores remain `null` until resolved.

## Checkpointing and resuming

Interrupted runs can be resumed by passing `--resume` with the same `--out`, `--submission`, and scoring options. Before resuming, the evaluator acquires `.run.lock` and verifies:
- `contract_hash` and `evaluator_hash` match the saved run.
- Submission JSON SHA-256, submitted video SHA-256s, initial image SHA-256s, VLM endpoint URL, and SAM 3 checkpoint SHA-256 are unchanged.

Completed semantic checks, initial-pass checkpoints (for interrupted refinement rounds), first-frame calibrations, and numeric episode results are reused automatically.

## Output files

| File / directory | Contents |
| --- | --- |
| `index.html` | Self-contained interactive report viewer with video playback, trajectory overlay, calibration preview, semantic checks, and metric breakdown |
| `summary.json`, `summary.csv` | Overall (or `subset_score`), dimension, family, and domain (`lab`/`everyday`) scores, coverage counters, `appearance_deltas`, and `evaluation_status` |
| `report.json` | Complete report JSON including every episode's scores, step-check details, metric traces, and matched-pair `PF01`–`PF04` ratios |
| `episodes.csv` | Per-episode summary table (`score`, `semantic_score`, `numeric_score`, `K`, `R`, `status`, `score_status`) |
| `episodes/<episode_id>.json` | Raw per-episode `Measurement` records used for `--resume` and `score` |
| `metrics.csv`, `checks.csv` | Flattened per-metric quantitative results and per-check semantic verdicts, evidence frames, completed steps, and rationales |
| `observations.json`, `episode-observations/` | Per-frame PTS tables, pixel/world tracks, anomalies, and geometry overlay links |
| `geometry/<episode_id>.{json,png}` | First-frame calibration transforms, localized object contours, and visual debug overlays |
| `media/` | Relative symlinks to submitted videos for playback in `index.html` |
| `semantic-queue.json` | Retry queue state, round history, error records, and cumulative API token usage |
| `semantic-requests.jsonl` | Full request/response audit log (model, reasoning config, usage, latency, raw responses) |
| `semantic-checkpoints/` | Validated initial/refinement pass checkpoints for resuming mid-episode semantic evaluation |
| `run.json`, `benchmark/` | Frozen contract snapshot (`public.json`, `scoring.json`), input hashes, package versions, execution settings, and run status |
| `*.error.log` | Tracebacks written if a semantic, geometry, or per-episode worker exception occurs |

### Status values

- **Episode `status`**: `evaluated`, `invalid_submission` (missing/undecodable video, scores `0`), `pending` / `pending_semantic` / `pending_numeric`, `evaluator_error`, `not_evaluated` (outside `--only`).
- **Metric `status`**: `measured` (finite score in `[0, 100]`), `fail` (insufficient calibration/tracking/window evidence, scores `0`), `missing_event` (rule-based zero, scores `0`), `evaluator_error` (score `null`).
