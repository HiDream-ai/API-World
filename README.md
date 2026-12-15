# Agentic, Programmable, and Interactive (API) World Model

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](pyproject.toml)
[![Godot 4.3+](https://img.shields.io/badge/Godot-4.3%2B-478cbf.svg)](https://godotengine.org/)
[![Episodes: 1,064](https://img.shields.io/badge/Episodes-1%2C064%20%2838%20Families%29-2ea44f.svg)](bench/benchmark/public.json)

[Paper](docs/HiDream_Video.pdf) · [Installation](#installation) · [Quickstart](#quickstart) · [API World Bench](#api-world-bench) · [Examples](examples/README.md)

A coding agent translates natural-language instructions (and optional reference images) into an editable Godot 4 virtual world, evolving scene states under authored behavior scripts and physical simulation to export restorable world states, camera trajectories, lossless **semantic rollouts**, native depth, and persistent **World Memory**. This repository includes both the **modeling harness** (repository root, `wa`) and **API World Bench** ([`bench/`](bench/README.md), `api-world-bench`).

![HiDream-A1 and API World Bench overview](docs/assets/teaser.png)



https://github.com/user-attachments/assets/b08e4c55-550f-4294-bb24-04c5ce9c5871



## Installation

**Requirements:** Linux with Python 3.10+, a CUDA GPU with **SAM 3**, and (for the modeling harness) **Godot 4.3+**, `Xvfb`, `xauth`, and Mesa OpenGL.

### 1. Install system dependencies and Godot *(modeling harness only)*

Ubuntu / Debian example:

```bash
sudo apt-get update
sudo apt-get install -y xvfb xauth libgl1-mesa-dri libgl1
```

Download the Linux binary for **Godot 4.3+** from [godotengine.org](https://godotengine.org/download/linux/) and place it on your `PATH` as `godot`.

### 2. Clone and install Python packages

```bash
git clone https://github.com/HiDream-ai/API-World.git
cd API-World
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .        # Modeling harness (wa)
python -m pip install -e ./bench  # API World Bench (api-world-bench)
```

Verify the modeling harness environment with `wa doctor` (`ready.software: true` enables CPU rendering via `--software`; `ready.gpu: true` enables VirtualGL hardware rendering).

### 3. Install SAM 3 (CUDA GPU)

- Install PyTorch with CUDA and [SAM 3](https://github.com/facebookresearch/sam3), then download `sam3.pt`.
- Export `SAM3_CHECKPOINT=/path/to/sam3.pt` (shared by both `wa` and `api-world-bench`; default fallback: `checkpoints/sam3.pt`).

## Quickstart

Open a skill-aware coding agent in the repository root ([AGENTS.md](AGENTS.md) and [skills/api-world/SKILL.md](skills/api-world/SKILL.md) are discovered automatically). Follow these steps to reproduce the 3-turn [chair_living_room](examples/chair_living_room/) example from [first_frame.png](examples/chair_living_room/first_frame.png):

1. **Turn 1 (7 s):**

   > Using the `api-world` skill, start from `examples/chair_living_room/first_frame.png` (save under `runs/chair_living_room/`) and generate a 7-second rollout: turn the camera left to look at the left wall while the man picks up the wooden chair with the red white-cross cushion and carries it around the wooden side table toward the right wall. Preserve the off-camera carrying state at the end, and keep all other furniture in place.

2. **Render Turn 1 and continue with Turn 2 (4 s):**

   Pass the Turn 1 reference pack to your semantic-conditioned video model to render `runs/chair_living_room/chunk1_real.mp4` (`832×480 @ 24 fps`), then continue:

   > Here is the rendered Turn 1 video: `runs/chair_living_room/chunk1_real.mp4`. Continue for 4 seconds: turn back right from the left wall to return to the initial front-facing camera view without resetting the moved chair or man, while the man finishes carrying the chair and cushion off-camera and sets them down stably beside the right wall.

3. **Render Turn 2 and continue with Turn 3 (4 s):**

   Render the Turn 2 reference pack to `runs/chair_living_room/chunk2_real.mp4`, then continue:

   > Here is the rendered Turn 2 video: `runs/chair_living_room/chunk2_real.mp4`. Continue for 4 seconds: smoothly turn the camera right by about 60 degrees from the front-facing view to look toward the right wall, showing the wooden chair with the red white-cross cushion resting in its new spot and the man standing naturally beside it.

4. **Render Turn 3 and compare:**

   Render the Turn 3 reference pack to `runs/chair_living_room/chunk3_real.mp4` and compare with [examples/chair_living_room/semantic.mp4](examples/chair_living_room/semantic.mp4) and [examples/chair_living_room/real.mp4](examples/chair_living_room/real.mp4).

- **More examples:** See [examples/](examples/README.md) for 6 paired semantic rollouts and rendered videos across spatial, physical, causal, planning, counterfactual, and multi-turn interactive scenarios.
- **Reference & extensions:** See [docs/harness.md](docs/harness.md) for `wa` CLI commands, rollout output layout, World Memory commands, optional VGGT-Omega depth alignment, and [docs/simulators.md](docs/simulators.md) for external physics solvers (`FiPy` / `Genesis` / custom).

## API World Bench

**API World Bench** evaluates whether a world model can generate a continuous video that faithfully executes an instruction from a realistic initial image—covering spatial relations, event timing, quantitative physics, causal propagation, goal-directed planning, cross-view persistence, and counterfactual rules. Across **7 dimensions**, **38 task families**, and **1,064 episodes** (`304` initial scenes included in [bench/dataset/](bench/dataset)), it combines VLM-based **semantic verification** with calibrated **SAM 3 quantitative measurement**.

![Representative initial scenes across the seven API World Bench dimensions](bench/docs/assets/benchmark_preview.png)

### Leaderboard

Results across all **1,064 episodes** (generated with `bench/dataset/*/*.prompt.refined.txt`) on a 0–100 scale (higher is better; best score per column in bold):

| Rank | Model | SU | TC | PF | CR | PL | CC | CP | Overall |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **HiDream-A1** | **85.0** | **87.8** | **87.4** | **90.2** | **72.2** | **72.5** | **84.0** | **82.7** |
| 2 | HiDream-O1-Video | 78.5 | 54.2 | 57.7 | 74.9 | 51.7 | 52.9 | 66.8 | 62.4 |
| 3 | Seedance 2.5 | 64.9 | 62.6 | 53.1 | 64.4 | 40.0 | 48.0 | 56.4 | 55.6 |
| 4 | Wan 3.0 | 66.8 | 56.6 | 51.1 | 61.2 | 45.5 | 44.0 | 59.6 | 55.0 |
| 5 | Kling 4.0 | 71.6 | 56.2 | 52.8 | 64.5 | 36.7 | 46.6 | 51.6 | 54.3 |
| 6 | MiniMax-H3 | 60.3 | 51.4 | 47.5 | 61.8 | 40.6 | 41.4 | 54.6 | 51.1 |
| 7 | Veo 3.1 | 52.5 | 33.8 | 45.6 | 41.9 | 7.2 | 19.4 | 42.7 | 34.7 |
| 8 | Wan 2.2-14B | 42.1 | 35.8 | 31.9 | 42.5 | 13.5 | 18.9 | 24.8 | 30.0 |
| 9 | Wan 2.1 | 21.8 | 22.8 | 21.5 | 32.5 | 3.7 | 9.9 | 22.9 | 19.3 |
| 10 | LTX-Video-0.9.8-13B | 16.6 | 15.2 | 22.6 | 12.1 | 2.7 | 2.1 | 19.5 | 13.0 |
| 11 | HunyuanVideo-I2V | 14.2 | 12.7 | 9.7 | 7.5 | 2.7 | 4.6 | 20.1 | 10.2 |

### Evaluation

1. Export `OPENAI_API_KEY` (and `OPENAI_BASE_URL` if using a custom Responses API endpoint; default `--vlm-model` is `gpt-6.2-sol`) and ensure `SAM3_CHECKPOINT` is set.
2. Map exact episode IDs from [bench/benchmark/public.json](bench/benchmark/public.json) to continuous `832×480 @ 24 fps` videos in `submission.json` (relative paths resolve from the submission file's directory):

```json
{
  "method_id": "my-model",
  "videos": {
    "CR01_lab_01": "videos/CR01_lab_01.mp4",
    "SU01_lab03_04": "videos/SU01_lab03_04.mp4"
  }
}
```

3. Launch the full 1,064-episode evaluation:

```bash
api-world-bench evaluate \
  --submission submission.json \
  --semantic-workers 4 \
  --numeric-workers 2 \
  --out runs/my-model
```

Open `runs/my-model/index.html` to inspect overall and per-dimension scores, overlays, calibrations, and semantic evidence. If a run is interrupted, re-run the same command with `--resume` to continue from saved checkpoints.

- **Benchmark reference:** See [bench/README.md](bench/README.md) for the 7-dimension breakdown, scoring formula, VLM judge configuration, `api-world-bench` CLI reference, output layout, and full specification docs ([evaluation protocol](bench/docs/evaluation.md), [38 task families](bench/docs/task-families.md), [benchmark construction](bench/docs/benchmark-construction.md), and [calibrations](bench/calibration/README.md)).

## Citation

If you find HiDream-A1 (HiDream-API-World) Model or API World Bench useful in your research,
please consider citing our work:

```bibtex
@techreport{hidream2026apiworld,
  title       = {HiDream Video: Advancing Physical and Causal Intelligence from Native Generation to Agentic, Programmable, and Interactive Worlds},
  author      = {Ai, Hao and Cai, Qi and Chen, Jingwen and Chen, Yang and others},
  institution = {HiDream.ai},
  year        = {2026}
}
```

## License

Project code and benchmark assets are released under the [MIT License](LICENSE). The Genesis-derived `genesis_smoke.py` adapter carries its upstream Apache-2.0 license notice at [api_world/templates/physics/LICENSE.genesis](api_world/templates/physics/LICENSE.genesis). The SAM 3 implementation and checkpoint are obtained separately under their upstream license terms.
