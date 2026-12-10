## Benchmark Design

- **Scale:** Each of the 38 task families has one laboratory (`lab`) and one everyday-object (`everyday`) base scene (`76` base scenes × `4` photorealistic appearances = `304` initial images), paired with `3` instruction variants on appearances `01`–`02` and `4` on `03`–`04` (`28` episodes per family; `1,064` total).
- **Scoring:** Quantitative task families combine step-level semantic credit and quantitative accuracy as `0.30 × semantic + 0.70 × numeric`, while semantic-only families use `semantic` directly. Scores are averaged equally across episodes within a family, across families within a dimension, and across all 7 dimensions to produce **Overall** (aggregated unrounded and displayed to one decimal place).
- **Contents:** Full benchmark dataset (`dataset/`: 304 initial PNGs, original `*.prompt.txt`, refined `*.prompt.refined.txt`, and per-scene `config.json`), frozen manifests and scoring contract ([benchmark/public.json](benchmark/public.json), [benchmark/scoring.json](benchmark/scoring.json)), reviewed first-frame calibrations ([calibration/README.md](calibration/README.md)), and the evaluation and reporting pipeline.
- **Prompts (`*.prompt.txt` vs. `*.prompt.refined.txt`):** Each episode in `dataset/<scene>/` provides two prompt files: `<episode_id>.prompt.txt` is the original task specification recorded in [benchmark/public.json](benchmark/public.json) and referenced by the evaluator contract (`contract_hash`), while `<episode_id>.prompt.refined.txt` is the refined prompt used as generation input for the reported Leaderboard results (rewritten with explicit visible scene details and step-by-step outcomes).

### Dimensions and Episode Distribution

| Dimension | Code | Task families | Visual scenes | Evaluation episodes |
|---|---|---:|---:|---:|
| Spatial Understanding | `SU` | 6 | 48 | 168 |
| Temporal Controlling | `TC` | 6 | 48 | 168 |
| Physical Factuality | `PF` | 9 | 72 | 252 |
| Causal Reasoning | `CR` | 5 | 40 | 140 |
| Planning | `PL` | 3 | 24 | 84 |
| Cross-View Consistency | `CC` | 4 | 32 | 112 |
| Counterfactual Prediction | `CP` | 5 | 40 | 140 |
| **Total** | | **38** | **304** | **1,064** |

## VLM Judge & SAM 3 Configuration

- **VLM judge:** Export `OPENAI_API_KEY` (and `OPENAI_BASE_URL` if using a custom OpenAI Responses API endpoint, or pass `--vlm-url` / `--vlm-env-file`). Default `--vlm-model` is `gpt-6.2-sol`. To use another compatible vision reasoning model, pass `--vlm-model <model>` and report both the judge model and `contract_hash` alongside your scores. See [docs/evaluation.md](docs/evaluation.md) for the exact Responses API protocol and retry settings.
- **SAM 3:** Install PyTorch with CUDA and [SAM 3](https://github.com/facebookresearch/sam3/tree/660a5e9e1b8b4c02c0ad97229b88a09a6e4ff5b7), then set `SAM3_CHECKPOINT=/path/to/sam3.pt` (default fallback: `checkpoints/sam3.pt`) or pass `--sam-checkpoint`.
- **Contract verification:** Run `api-world-bench prepare --out runs/prepared` and confirm that the printed `contract_hash` matches [benchmark/release.json](benchmark/release.json).

## CLI Commands

Run commands with `api-world-bench` or `python -m api_world_bench` (`--help` is available on every subcommand):

| Command | Description |
|---|---|
| `api-world-bench prepare --out DIR` | Validate all 304 initial images, prompts, and calibrations; export manifests and print `contract_hash`. Omitting `--out` overwrites `benchmark/` in place. |
| `api-world-bench evaluate --submission FILE --out DIR [options]` | Run semantic verification, SAM 3 quantitative measurement, and reporting (`--only`, `--resume`, `--semantic-workers`, `--numeric-workers`, `--vlm-model`, `--sam-checkpoint`, `--numeric-only`). |
| `api-world-bench audit-initials --out DIR [--submission FILE] [--only ...]` | Audit first-frame SAM 3 localization and calibration on benchmark initial images or submitted videos. |
| `api-world-bench score --measurements DIR --out DIR [--only ...]` | Recompute reports from existing `episodes/*.json` produced under the same `contract_hash`. |

- Exit code `0` indicates completion without evaluator errors; exit code `2` indicates unresolved API or evaluator errors (affected scores remain `null`).
- Each new `evaluate` run requires an empty `--out` directory. If interrupted, re-run with `--resume` (`--semantic-workers`, `--numeric-workers`, `--semantic-retry-delay`, and `--semantic-unlimited-retries` may be adjusted when resuming).

## Output Layout

```text
runs/my-model/
├── index.html                  # Interactive report viewer (video, track overlay, calibration, checks)
├── summary.json / summary.csv  # Overall (or subset_score), 7-dimension, family, and domain scores
├── report.json                 # Full per-episode scores, traces, and PF01–PF04 matched ratios
├── episodes.csv                # Flat per-episode score summary (semantic_score, numeric_score, score)
├── metrics.csv / checks.csv    # Flattened quantitative metrics and semantic step evidence
├── episodes/<episode_id>.json  # Per-episode measurement checkpoints (used by --resume and score)
├── observations.json           # Frame PTS tables, pixel/world tracks, and overlay links
├── geometry/<episode_id>.*     # First-frame calibration JSON and visual debug overlay PNG
├── media/                      # Relative symlinks to submitted videos for index.html playback
├── semantic-queue.json         # Retry queue state, error history, and cumulative API token usage
├── semantic-requests.jsonl     # Full VLM request/response audit log
├── semantic-checkpoints/       # Saved initial/refinement pass checkpoints for resuming
├── run.json                    # Contract/input hashes, model identity, execution config, and status
└── benchmark/                  # Frozen public.json and scoring.json snapshot for this run
```

## Documentation

| Document | Contents |
|---|---|
| [docs/evaluation.md](docs/evaluation.md) | Complete scoring formulas, VLM API requirements, full CLI flags, exit codes, and output schemas |
| [docs/task-families.md](docs/task-families.md) | Specifications for all 38 task families, 4 variants, semantic checks, and numerical tolerances |
| [docs/benchmark-construction.md](docs/benchmark-construction.md) | Base scenes, photorealistic appearances, and all 38 fourth-instruction variants |
| [docs/appearances.csv](docs/appearances.csv) | Inventory mapping the 228 additional appearances (`02`–`04`) to base scenes and variant indices |
| [calibration/README.md](calibration/README.md) | Structure and verification of the 248 image-bound calibration records |
