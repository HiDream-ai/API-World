---
name: api-world
description: Build and evolve persistent executable Godot worlds from natural-language instructions or reference images, and export unified semantic rollouts with native depth alignment using the API World Model modeling harness.
---

# Agent-Driven Virtual-World Simulation

The coding agent authors and evolves the executable Godot world. Use `wa` from the installed environment or `./wa` from the repository root. Place projects and rollouts in separate directories under `runs/<world>/`, and always render into a fresh output directory outside the input project.

## Virtual World Building

1. **Parse the specification.** Identify all entities, spatial relations, physical/material properties, camera viewpoint, and interaction rules in the instruction. Record uncertain dimensions, initial velocities, or material parameters explicitly as modeling assumptions.
   - If given a reference image, use perspective, relative sizes, and occlusions to place the camera and objects.
   - When VGGT-Omega is configured (`wa doctor` shows `optional.vggt_omega.checkpoint_present: true`), run `wa image-depth IMAGE OUTPUT` and inspect `manifest.json` (especially `vertical_fov_degrees`), `000_input.png`, `000_depth.png` (bright = near, magenta = invalid/low confidence), and `000_confidence.png`.
2. **Respect explicit starting conditions.** If the instruction or reference image depicts an event already in progress, initialize the world at that instant, including ongoing velocities or phase state. Record inferred initial values as modeling assumptions.
3. **Scaffold and author the project.** Create a candidate project with `wa project-new DIRECTORY` (Godot rigid-body physics) or `wa physics-new DIRECTORY --profile PROFILE` (bundled external solver). Replace the starter content in `scene.gd`.
   - Follow every hard validation rule, metadata key, and snapshot contract in [references/godot-scene.md](references/godot-scene.md) (notably: every `MeshInstance3D` requires `semantic_id` in `palette.json` and a `CollisionObject3D` ancestor with an enabled `CollisionShape3D` for visible meshes; `palette.json` must retain `"sky"`).
   - Select the physical backend and model object materials according to [references/physics.md](references/physics.md).
4. **Verify the initial observation and depth alignment via a VLM subagent.** Run a 1-frame rollout and verify the result before simulating full interactions:
   ```bash
   wa rollout PROJECT OUTPUT --frames 1 [--software]
   ```
   Use `--software` on hosts without NVIDIA VirtualGL EGL (`wa doctor` reports `ready.software` and `ready.gpu`). Follow [references/verification.md](references/verification.md) to invoke a **fresh, read-only vision-capable verifier subagent with reasoning effort set to `high`**, passing `semantic_first` (`semantic/000000.png`), `godot_depth/000_depth.png`, `godot_depth/manifest.json`, `project/palette.json`, `project/scene.gd`, `world_state.json`, and the instruction (plus any reference image and `wa image-depth` output).
   - Independently assess the subagent's report against the actual files; fix confirmed blocking defects in the candidate project and render into a fresh output directory until accepted (`score >= 90`, up to 5 attempts).
   - For dynamics or events already in progress, also run a short multi-frame probe and check frames 0–3 in `trajectory.json` to confirm motion continues cleanly from the opening pose.

## Continuous World Evolution

1. **Carry forward project and ending state.** Start each interaction from the previous rollout's `project/` and `world_state.json`. If editing `scene.gd` or solver inputs, copy `project/` to a new candidate directory first so `palette.json` and any `simulation_cache/` checkpoints are preserved without mutating earlier outputs.
2. **Preserve identity and extend coverage.** Keep existing `instance_id` values and node paths stable for continuing entities. Extend scene geometry, collisions, and semantic labels wherever the camera or actors will look or move into previously unmodeled areas. Implement the requested action and its physical consequences (for example, disabling or removing a support before gravity advances a supported body).
3. **Execute and verify the rollout via a VLM subagent.**
   ```bash
   wa rollout PROJECT OUTPUT --state PREVIOUS/world_state.json [--action ACTION.json] \
     --frames N [--software]
   ```
   `--action` is optional for scenes with self-contained scripted behavior. Follow [references/verification.md](references/verification.md) to invoke a **fresh, read-only vision-capable verifier subagent with reasoning effort set to `high`** to verify Frame 0 continuity, trajectories, contacts, clearances, swept paths, event ordering, physical/material fidelity, and the ending `world_state.json` from representative `semantic/` frames (or `semantic.mp4`), `godot_depth/` previews, `trajectory.json`, and `world_state.json`.
   - Independently assess the subagent's report; if confirmed blocking defects appear, edit the candidate project and re-run from the same `--state` into a fresh output directory until accepted (`score >= 90`, up to 5 attempts).

## World Memory and Reference Retrieval

Follow [references/world-memory.md](references/world-memory.md) to bridge Godot modeling, downstream video rendering, and persistent visual memory across turns. Execute these steps **automatically** whenever an opening image or rendered video is supplied—do not wait for the user to explicitly request World Memory updates or reference packs:
- **Initialize memory (`init`):** After initial scene acceptance with a real opening image, run `wa memory inspect`, select `view_updates` for all identifiable visible instances, and run `wa memory update --options ...` (SAM 3 extracts RGBA cutouts automatically whenever `view_updates` fills an empty slot).
- **Prepare and retrieve (`prepare` + `retrieve`):** After a multi-frame rollout passes acceptance, run `wa memory update --stage prepare --previous MEMORY`, ensure every visible dynamic object with usable real observations has at least one verified SAM 3 cutout (filling missing cutouts via `view_updates` before retrieval), inspect visible dynamic entities (`wa memory retrieve --inspect`), and build a frozen reference bundle (`wa memory retrieve --out REF_DIR --options '{"object_views": ...}'`) to pass to the user's downstream video renderer.
- **Update after video generation (`update`):** Once the user supplies the aligned generated/observed real video (`832×480 @ 24 fps`), inspect sampled frames (`wa memory inspect --video VIDEO` / `wa frame`), record newly revealed `view_updates` (via SAM 3) and any lasting `appearance_updates` (`wa memory update --previous PREPARED --chunk N --video VIDEO --options ...`), verify with `wa memory validate`, and carry the new memory directory into the next turn.

## Handoff outputs

Return the editable output `project/` and ending `world_state.json` together, alongside `semantic_rollout` (`semantic.mp4`, for multi-frame rollouts) or `semantic_first` (for single-frame checks), `godot_depth` (using the artifact paths in `render.json`), the final VLM acceptance outcome, and any created World Memory snapshot or reference pack.
