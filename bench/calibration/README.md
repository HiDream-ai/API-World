# First-Frame Calibration Records

This directory stores reviewed, image-bound first-frame calibration annotations used by the quantitative measurement backend (`api_world_bench/reviewed.py`, `api_world_bench/localize.py`, `api_world_bench/geometry.py`).

## Coverage

- **248 numeric visual scenes** (`31 mixed task families × 2 domains × 4 appearances`) each contain `realistic.json`, bound by SHA-256 to `dataset/<visual_scene_id>/first_frame.png`.
- The remaining **56 visual scenes** belong to the 7 pure-semantic task families (`SU03`, `PF06`, `CR01`, `CC01`–`CC04`) and require no spatial calibration.

## Record structure and integrity

Each calibration JSON records:
- `scene_id`, `review_status` (must be `"verified"`), `image`, and `image_sha256` verifying the source image file.
- `observation`: visible geometric anchors (calibrated rulers, grids, known-dimension rectangles/segments, ground lines, or maze road graphs for `PL01`–`PL03`), viewing-geometry assumptions (`view`: `frontoparallel` / `oblique` / `side`), and per-object SAM 3 point/box prompts and verified initial contours.
- `variants` (optional): per-variant overrides selecting variant-specific targets, exits, keys, or road graphs without changing shared scene geometry.
- `numeric_review`: summary of the verified numeric object sets per variant.

All scale references come solely from dimensions explicitly published in the episode prompts—never from ground-truth trajectories, event times, or simulator state. In `TC01`, the red target is completely hidden behind the occluder at `t = 0`, so only the visible occluder and scale references are calibrated in the first frame; the target is localized from video segmentation once it emerges.

During evaluation, the evaluator uses the submitted video's decoded first frame together with `realistic.json`:
- If a submitted video has a different pixel resolution than the `832 × 480` reference image, pixel annotations are scaled proportionally (`scale_observation`), and SAM 3 re-segments the submitted first frame against the verified prompts.
- Calibration remains fixed across the clip; sustained camera drift or unphysical object-size distortion invalidates first-frame scale rather than rescaling per frame.
- Every calibration JSON's SHA-256 is included in `benchmark/scoring.json` and `contract_hash`.

## Auditing calibration

Inspect calibration and first-frame SAM 3 localization on benchmark initial images or on a submission's actual decoded first frames:

```bash
# Audit one benchmark visual scene
api-world-bench audit-initials --only SU01_lab --out runs/initial-audit

# Audit submitted videos' actual first frames
api-world-bench audit-initials --submission submission.json \
  --only SU01_lab_01 --out runs/submission-audit
```
