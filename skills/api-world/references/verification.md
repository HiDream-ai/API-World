# VLM Acceptance via High-Effort Subagent

Visual acceptance of both **initial scene builds** (`--frames 1`) and **multi-frame rollouts** (`--frames N`) must be delegated to a **fresh, independent, vision-capable verifier subagent** with **reasoning effort set to `high`**.

Do not grade your own renders solely in the authoring context, do not run edits inside the verifier subagent (keep it read-only), and never prescribe a target score or hint at a desired verdict in the subagent prompt.

## When to invoke the verifier subagent

1. **Initial scene acceptance (Virtual World Building):** After `wa rollout PROJECT OUTPUT --frames 1 [--software]`, before simulating multi-frame motion.
2. **Rollout acceptance (Continuous World Evolution):** After `wa rollout PROJECT OUTPUT --state PREVIOUS/world_state.json [--action ACTION.json] --frames N [--software]`, before handing off the rollout.

## Inputs to pass to the verifier subagent

Give the subagent concrete file paths so it can read images and structured state directly:

- **Task context:** The user's natural-language instruction (and reference image plus `wa image-depth` outputs `000_input.png`, `000_depth.png`, `000_confidence.png`, `manifest.json`, if provided).
- **Initial scene (`--frames 1`):**
  - `semantic/000000.png` (`semantic_first`) and `project/palette.json`
  - `godot_depth/000_depth.png` and `godot_depth/manifest.json`
  - `world_state.json`, `project/scene.gd`, and (when using an external solver) `simulation.json` / `project/model.json`
- **Multi-frame rollout (`--frames N`):**
  - Representative frames from `semantic/` covering Frame 0, key interaction/contact moments, and the final frame (or `semantic.mp4` when the subagent supports direct video inspection) alongside `project/palette.json`
  - Relevant `godot_depth/NNN_depth.png` previews and `godot_depth/manifest.json` for 3D occlusion/clearance checks
  - `trajectory.json`, `world_state.json`, the preceding `world_state.json` (for continuations), and `simulation.json` / `solver_report.json` when using an external solver

## Verification criteria

Instruct the verifier subagent to evaluate strictly from observable evidence:

- **Modality roles:** `semantic/` RGB values encode semantic categories from `palette.json` (not realistic surface appearance or textures); `godot_depth/` grayscale encodes camera-Z depth (bright = near, magenta = sky/invalid).
- **Initial scene checks:** Verify all essential objects and counts, layout, relative scale, camera framing and FOV, depth ordering/occlusions, physical support without interpenetration, and authored physical/material modeling (per [physics.md](physics.md#material-properties)).
  - Unless explicitly requested otherwise, third-person people use one sphere head and one box torso; judge them only by overall size and occupied volume relative to other objects, not internal head/torso proportions or gaps.
  - First-person limbs must keep fixed, realistic segment lengths and attached hands/feet.
- **Rollout checks:** Verify Frame 0 continuity against the preceding `world_state.json`, action execution, event ordering, trajectories, contacts, clearances, swept paths, gravity/inertia/balance, absence of interpenetration/tunneling/hovering/teleportation, material/solver fidelity, and completeness of the ending `world_state.json`.
- **Blocking vs. non-blocking:**
  - **Blocking (`score < 90`):** Missing key objects, major layout/occlusion/scale errors, confirmed missing or wrong physical material behavior, interpenetration/tunneling/impossible support, wrong event order, or broken state continuity.
  - **Non-blocking (`score >= 90`):** Minor silhouette simplifications, small nonessential offsets, or uncertain observations without concrete visual or state evidence.

## Expected verifier output

Require the verifier subagent to return a concise JSON report:

```json
{
  "score": 92,
  "passed": true,
  "issues": [
    {
      "object_id": "Crate01",
      "time_range": [0.5, 1.2],
      "category": "motion",
      "severity": "minor",
      "evidence": "semantic/000018.png and trajectory.json frame 18",
      "problem": "Brief factual description of the issue",
      "suggestion": "Concrete fix"
    }
  ]
}
```

- `score`: numeric `0–100` (`90–100` ready, `70–89` essential correction needed, `0–69` major failure); `passed` is `score >= 90`.
- `category`: `"layout"`, `"physics"`, `"motion"`, or `"continuity"`.
- `severity`: `"blocking"`, `"minor"`, or `"uncertain"`. Use `"issues": []` when no issues are found, and `time_range: null` for single-frame checks.

## Main agent assessment and iteration budget

1. **Independently assess every report:** Cross-check each reported issue against the actual rendered frames, `godot_depth/`, `trajectory.json`, and `scene.gd` before editing. Fix confirmed blocking defects (including any you uncover yourself) and ignore contradicted or ungrounded findings. Never alter or fabricate the verifier's score.
2. **Edit and re-verify cleanly:** Apply fixes to a working copy of the candidate project, re-run `wa rollout` into a **fresh output directory** (from the same `--state` for continuations), and invoke a fresh `high`-effort verifier subagent on the new rollout.
3. **Attempt limit:** Allow up to **5 verification attempts** per stage (initial build or rollout turn). Stop once a candidate passes (`score >= 90` with no confirmed blockers). If none reaches `90` after 5 attempts, retain the highest-scoring candidate (breaking ties in favor of the latest attempt) and report its actual score and remaining findings honestly.
