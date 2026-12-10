# Modeling Harness Reference

Technical reference for the `api-world` modeling harness and `wa` CLI. For installation and the agent-driven interactive quickstart, see the [main README](../README.md#quickstart).

## Capabilities

- **Virtual World Building:** Project scaffolding, Godot 4 validation and capture runner, agent skills/contracts, and optional VGGT-Omega image depth alignment.
- **Continuous World Evolution:** Exact state, velocity, and custom-state restoration (`--state`), JSON action inputs (`--action`), solver checkpoints, and counterfactual branching.
- **Semantic Rollout & Geometry:** Unified lossless category-labeled `semantic.mp4` + exact-palette PNGs, per-frame camera intrinsics/pose in `trajectory.json`, and native `godot_depth/` camera-Z depth, surface instance IDs, and world normals.
- **World Memory & Retrieval:** Persistent entity records with 4 object-relative RGBA view slots (SAM 3 cutouts), 3D surface-overlap historical frame retrieval, and model-agnostic multimodal reference pack assembly (`wa memory`).
- **External Physical Solvers:** Built-in Godot rigid-body physics out of the box, plus an external solver protocol and 5 editable FiPy/Genesis templates (`wa physics-new`).

## CLI Commands

Use `wa` (after `pip install -e .`) or `./wa` from the repository root (`--help` is available on every subcommand):

| Command | Description |
|---|---|
| `wa doctor` | Check Godot ≥ 4.3, `xvfb-run`, `xauth`, FFmpeg, software/GPU readiness, and optional VGGT-Omega / SAM 3 checkpoints. |
| `wa project-new DIRECTORY` | Scaffold an editable Godot starter world with `scene.gd` and `palette.json`. |
| `wa physics-new DIRECTORY --profile PROFILE` | Scaffold an editable external-solver world (`genesis-rigid`, `genesis-smoke`, `fipy-heat`, `fipy-combustion`, `fipy-phase-change`). |
| `wa simulators [BACKEND]` | Show supported physics backends, local launcher paths, bundled profiles, and Genesis coupling rules. |
| `wa image-depth IMAGE DIRECTORY` | Estimate relative depth and camera intrinsics from an input image using VGGT-Omega (optional CUDA tool). |
| `wa rollout PROJECT DIRECTORY [options]` | Bake physics once and render the semantic rollout + native depth/surface bundle (`--frames 1..336`, `--action FILE`, `--state FILE`, `--software`). |
| `wa frame VIDEO INDEX OUTPUT` | Extract a single 0-based frame (supports negative indices like `-1`) from a video to PNG. |
| `wa memory {inspect,update,retrieve,validate}` | Inspect candidate real frames, update persistent entity/view memory, retrieve 3D-matched historical frames + reference packs, and validate memory snapshots. |

## Rollout Output Layout

`wa rollout` prints a JSON artifact index to stdout (also saved in `render.json`) and writes:

```text
<output>/
├── project/                 # Isolated copy of the world (+ simulation_cache/ for external solvers)
├── trajectory.json          # Full per-frame world states & camera intrinsics/pose (24 fps)
├── world_state.json         # Final frame snapshot for continuation
├── simulation.json          # Solver backend, config, hashes, and timings
├── simulation_request.json  # Present when using an external solver driver
├── renderer.json            # OpenGL adapter/vendor metadata
├── render.json              # Top-level artifact index + trajectory SHA-256
├── semantic.mp4             # Lossless RGB semantic rollout (multi-frame rollouts only)
├── semantic/                # Exact-palette PNG frames (000000.png, ...)
└── godot_depth/             # Native depth & surface geometry bundle (manifest.json, NNN.npz with depth/instance/normal, previews)
```

## Optional Extensions & Environment Variables

- **FFmpeg & SAM 3 overrides:** FFmpeg is bundled via `imageio-ffmpeg` (override with `IMAGEIO_FFMPEG_EXE`). SAM 3 resolves `API_WORLD_SAM3_CHECKPOINT` → `SAM3_CHECKPOINT` → `checkpoints/sam3.pt` (optionally set `API_WORLD_SAM3_SOURCE` if using a local checkout).
- **Image-Guided Depth Alignment (VGGT-Omega):** `wa image-depth IMAGE OUTPUT` estimates relative depth and vertical FOV from a reference image for alignment with `godot_depth/`. Requires a CUDA PyTorch environment, a local checkout of [VGGT-Omega](https://arxiv.org/abs/2605.15195), and its gated 512 px checkpoint (`vggt_omega_1b_512.pt` from [facebook/VGGT-Omega](https://huggingface.co/facebook/VGGT-Omega)). Set `API_WORLD_VGGT_SOURCE` (and optionally `API_WORLD_VGGT_CHECKPOINT`).
- **External Physical Simulators:** For heat conduction, combustion, phase change, smoke grids, or custom solvers (MuJoCo, Warp, Taichi, etc. via `"backend": "custom"`), see [simulators.md](simulators.md) and [skills/api-world/references/physics.md](../skills/api-world/references/physics.md).

## Agent Skills and Contracts

- [AGENTS.md](../AGENTS.md): Repository instructions loaded automatically by coding agents.
- [skills/api-world/SKILL.md](../skills/api-world/SKILL.md): Core world-modeling and multi-turn continuation workflow.
- [skills/api-world/references/world-memory.md](../skills/api-world/references/world-memory.md): World Memory update, retrieval, and reference pack workflow.
- [skills/api-world/references/verification.md](../skills/api-world/references/verification.md): Independent visual & geometric verification protocol.
