# Physical Simulators

By default, `wa rollout` advances dynamics with **Godot's built-in CPU rigid-body physics**. When a scene needs specialized material laws or solvers (fluid/smoke grids, heat conduction, combustion, phase change, deformable IPC contact, or any custom solver), supply a `simulation` block in `action.json`. The harness runs the external driver once, stores its trajectory and checkpoints inside the copied project, and lets Godot replay and render the unified semantic rollout and native depth alignment bundle from the observation camera.

## Simulation tiers

1. **Built-in (`godot`)** — Ready out of the box. Configure optional substeps (`1..64`) via `{"simulation": {"backend": "godot", "substeps": 4}}`.
2. **Bundled editable profiles (`genesis`, `fipy`)** — Scaffolded via `wa physics-new DIRECTORY --profile PROFILE`. Each profile creates a self-contained project with `simulate.py`, `driver_support.py`, `model.json`, `action.json`, and a Godot replay `scene.gd`.
3. **Custom external solvers (`custom` or catalogued backend IDs)** — Author your own `simulate.py` driver following the [physical simulation contract](../skills/api-world/references/physics.md) and point `simulation.command` to any Python interpreter or native executable.

## Bundled editable profiles

| Profile | Backend | Device | Physical system & scope | Continuation checkpoint |
|---|---|---|---|---|
| `genesis-rigid` | `genesis` | CUDA | Free rigid boxes colliding with a fixed floor (SI units). | Native Genesis scene checkpoint (`.gstraj`). |
| `genesis-smoke` | `genesis` | CUDA | Single jet passive smoke density in a closed unit grid; no buoyancy, combustion, or solid coupling. Rendered as a density isosurface (no solid collision). | Full grid fields (`v`, `v_tmp`, `div`, `p`, `q`) and physical time (`.npz`). |
| `fipy-heat` | `fipy` | CPU | 3D homogeneous fixed solid heat conduction (`rho*cp*dT/dt = div(k*grad T)`), one prescribed-temperature face, others insulated (SI / kelvin). | Temperature field and step count (`.npz`). |
| `fipy-combustion` | `fipy` | CPU | Closed free-slip cavity one-step fuel/oxidizer reaction, conservative FiPy transport, and Boussinesq buoyancy (constant-density approximation). Rendered as a flame envelope + sparse smoke markers (no solid collision). | Species, thermal energy, heat release, MAC velocities, pressure, and cumulative budgets (`.npz`). |
| `fipy-phase-change` | `fipy` | CPU | Melting and solidification in a full closed cavity using enthalpy-porosity flow, latent heat, equal phase densities, and anchored solid. Remaining solid retains matching collision geometry; liquid envelope has no rigid collision. | Enthalpy, liquid fraction, MAC velocities, pressure, and cumulative heat budgets (`.npz`). |

Default `model.json` values are illustrative modeling assumptions—adjust physical parameters to match your scene before the first rollout. All bundled profiles use `simulation.contract = 1` (hash-checked checkpoints and `solver_report.json`).

## Configuring FiPy and Genesis launchers

`wa physics-new` writes the solver launcher path into `action.json`'s `simulation.command`, looked up under `API_WORLD_SIMULATORS` (default: `~/.local/share/api-world/simulators`):

- **FiPy profiles (`fipy-heat`, `fipy-combustion`, `fipy-phase-change`)**: expected launcher at `$API_WORLD_SIMULATORS/bin/fipy-python`.
  Install `fipy==4.0.3`, `numpy`, and `scipy` in an isolated environment, then symlink its Python executable:
  ```bash
  python3 -m venv ~/.local/share/api-world/simulators/envs/fipy
  ~/.local/share/api-world/simulators/envs/fipy/bin/pip install 'fipy==4.0.3' numpy scipy
  mkdir -p ~/.local/share/api-world/simulators/bin
  ln -sf ~/.local/share/api-world/simulators/envs/fipy/bin/python \
    ~/.local/share/api-world/simulators/bin/fipy-python
  ```
- **Genesis profiles (`genesis-rigid`, `genesis-smoke`)**: expected launcher at `$API_WORLD_SIMULATORS/bin/python310`.
  Install CUDA-capable PyTorch and `genesis-world` (plus `numpy` and `scipy`) in a Python 3.10+ environment, then symlink that interpreter to `$API_WORLD_SIMULATORS/bin/python310`.

Alternatively, edit the first element of `simulation.command` in the generated `action.json` directly to any absolute interpreter path.

Example FiPy run and continuation:

```bash
wa simulators fipy
wa physics-new runs/heat/world --profile fipy-heat
wa rollout runs/heat/world runs/heat/first \
  --action runs/heat/world/action.json --frames 24 --software
wa rollout runs/heat/first/project runs/heat/next \
  --action runs/heat/first/project/action.json \
  --state runs/heat/first/world_state.json --frames 24 --software
```

## Using a custom or specialized solver

Use `"backend": "custom"` to plug in any external solver (for example, MuJoCo, Taichi, Warp, PyBullet, or a domain-specific PDE solver). Keep the driver inside the candidate Godot project and optionally pass `command` as an argv list (no shell expansion):

```json
{
  "simulation": {
    "backend": "custom",
    "driver": "simulate.py",
    "command": ["/path/to/solver-env/bin/python", "simulate.py"],
    "reason": "Articulated manipulation simulated in MuJoCo."
  }
}
```

If `command` is omitted, the harness runs `[sys.executable, driver]` using the active Python interpreter.

`wa simulators` also catalogues specialized research solver backend IDs (`libuipc`, `splishsplash`, `mls-mpm`, `ck-mpm`, `mpm-lite`, `hot`, `anisompm`, `cd-mpm`, `silly-rubber`, `iq-mpm`, `ppf`) with their typical material regimes and expected launcher names under `$API_WORLD_SIMULATORS/bin/`. Those third-party solvers are **not** bundled with this repository; install the upstream solver in its own environment and author a project-local driver conforming to the [physical simulation contract](../skills/api-world/references/physics.md).
