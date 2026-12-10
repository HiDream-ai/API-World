# Select and Run Physical Simulation

Read before initialization modeling, adding or replacing objects, and motion authoring.

## Material properties

Preserve every modeled object's material properties and physical structure from initialization onward, including background, stationary, and currently noninteracting objects. Simplification is limited to appearance details; retain the applicable mass/inertia, deformability, compressibility, elasticity, dissipation, and contact response.

Pay particular attention to every object explicitly named in the user's instructions. Check each object's material, construction, and resulting physical behavior against its name, modifiers, and scene context. Infer ordinary physical properties without requiring the user to restate them; explicit user-defined materials or world rules take precedence within their scope. Record uncertain material parameters as modeling assumptions rather than measured facts.

Implement those properties in the physical model beyond appearance descriptions or semantic labels. For example, a fabric-filled pillow needs a deformable, compressible model rather than a rigid collider with low restitution. Keep material definitions and assumed parameters in the project, preserve evolving solver state through export and restoration, and inspect contacts and support in the resulting trajectory.

## Simulator selection

Compute physical motion and deformation with the selected simulator, then replay its frozen states in Godot.

| Backend ID | Availability in this repo | Suitable regime |
|---|---|---|
| `godot` | **Built-in** | Rigid-body dynamics, collisions, and constraints using Godot's built-in CPU physics. |
| `genesis` | **Bundled profiles** (`genesis-rigid`, `genesis-smoke`) + external Genesis env | Rigid contact, manipulation, FEM/MPM/SPH/PBD coupling, and Stable Fluid smoke grids. |
| `fipy` | **Bundled profiles** (`fipy-heat`, `fipy-combustion`, `fipy-phase-change`) + external FiPy env | Heat conduction, reduced combustion, and solid/liquid enthalpy-porosity phase change with MAC cavity flow. |
| `custom` | **Bring your own solver** | Any user-authored external solver driver (e.g., MuJoCo, Taichi, Warp, PyBullet, custom PDE). |
| `libuipc`, `splishsplash`, `mls-mpm`, `ck-mpm`, `mpm-lite`, `hot`, `anisompm`, `cd-mpm`, `silly-rubber`, `iq-mpm`, `ppf` | **Catalogued IDs** (user-installed solver + scene driver required) | Specialized IPC contact, SPH liquids, MPM/CPIC elasticity/plasticity/fracture, viscoelasticity, and contact-rich shells/rods. |

Run `wa simulators [BACKEND]` to inspect capabilities, local launcher presence (`$API_WORLD_SIMULATORS/bin/`), bundled profiles, and Genesis coupling pairs. Read [docs/simulators.md](../../../docs/simulators.md) for FiPy/Genesis setup, profile scope limits, and custom solver configuration.

### Bundled editable profiles

For a matching scenario, `wa physics-new DIRECTORY --profile PROFILE` scaffolds an editable `simulate.py`, `driver_support.py`, `model.json`, `action.json`, and Godot replay `scene.gd` for `genesis-rigid`, `genesis-smoke`, `fipy-heat`, `fipy-combustion`, or `fipy-phase-change`:

- `genesis-smoke` renders a passive density envelope (`Area3D`, no solid collision); native depth in `godot_depth/` is envelope depth.
- `fipy-heat` stores temperature fields in kelvin without altering semantic colors.
- `fipy-combustion` models closed-cavity constant-density gas reaction, heat release, and buoyancy; smoke uses sparse cell-density markers so the reacting interior remains visible; flame/smoke envelopes have no rigid collision and native depth describes proxy geometry.
- `fipy-phase-change` models latent heat, liquid convection, and evolving solid collision geometry in a full closed cavity with equal phase densities and anchored solid; the liquid envelope has no rigid collision.

Neither reactive profile supplies free-surface motion, evaporation/condensation, compressible explosions, or detailed chemistry. Adjust `model.json` parameters for the task—the scaffolded defaults are modeling assumptions.

### Coupling and solver discipline

- A solver's material support does not guarantee arbitrary two-way coupling. For Genesis, optional `solvers`, `coupler` (`legacy`, `sap`, or `ipc`), and `interactions` declare the intended combination—e.g. `"solvers": ["rigid", "fem"], "coupler": "ipc", "interactions": [["rigid", "fem"]]`—and must also be configured in the driver. `sap` requires double precision and implicit FEM; `ipc` requires `libuipc`; `sf` smoke has no solid coupling pair in this contract.
- Use one solver for interacting materials when possible, or exchange forces/contact state explicitly at substeps. Independent uncoupled paths do not model two-way interaction.
- Never silently replace a failed or unavailable simulation with hand-keyframed positions presented as physical results.

## Godot physics

`action.json` may include:

```json
{"simulation": {"backend": "godot", "substeps": 4, "reason": "Rigid props collide and fall under gravity."}}
```

When omitted, the harness defaults to `godot` with `substeps = 1`. Increase `substeps` (integer `1..64`) for fast contacts while keeping output at 24 fps. `scene.step(delta)` receives `delta = 1.0 / (24.0 * substeps)` and drives controls, forces, collision-aware movement, and discrete events while Godot integrates passive rigid bodies. Linear/angular velocities, sleep state, and custom state are captured automatically for continuation.

## External solver driver

Keep the scene adapter, solver inputs, and driver inside the candidate Godot project:

```json
{
  "simulation": {
    "backend": "custom",
    "driver": "simulate.py",
    "command": ["/path/to/solver-env/bin/python", "simulate.py"],
    "reason": "Deformable cloth contact simulated externally."
  }
}
```

- `driver` must be a project-relative file inside the candidate project.
- `command` is an optional non-empty argv list (no shell expansion); when omitted, the harness runs `[sys.executable, driver]`.
- The harness appends `--request /absolute/simulation_request.json --output /absolute/cache` and runs the driver once before Godot replay. Execution failures abort the rollout; solver diagnostics go to stderr.

The request JSON provides `backend`, copied `project`, `fps` (`24`), `frames`, full `action`, previous ending `state`, `output` (the cache directory inside the project), and project-relative `cache_resource` (`res://simulation_cache/<id>`).

Driver requirements:
1. Initialize from `state` when non-empty, retaining velocities, material/solver history, and contacts needed for continuation.
2. Convert units and axes consistently to Godot's right-handed Y-up coordinate system.
3. Choose a stable internal solver timestep and sample at exact `i / 24` timestamps. Frame 0 is the restored starting state before integration.
4. Write `OUTPUT/trajectory.json` with exactly `frames` samples and finite numeric values:
   ```json
   {
     "fps": 24,
     "frames": [
       {"frame": 0, "time": 0.0, "nodes": {}, "custom": {"simulation_frame": 0, "cache": "res://simulation_cache/..."}},
       {"frame": 1, "time": 0.041666666666666664, "nodes": {}, "custom": {"simulation_frame": 1, "cache": "res://simulation_cache/..."}}
     ]
   }
   ```
5. Each sample must be independently restorable. `nodes` optionally uses the [snapshot format](godot-scene.md#snapshot-format); `custom` is passed to `scene.restore_state()` and must round-trip through `scene.export_state()`.
6. Store generated meshes, fields, and solver checkpoints inside `output`, reference them via `cache_resource` (`res://...`), and keep ending checkpoint metadata in `custom` state. Avoid absolute external paths so project copies stay self-contained.

Godot imports generated assets, then recaptures and renders the semantic rollout and native depth bundle with physics disabled and without calling `step()`. Mark moving/deforming entities as `dynamic`, preserve `instance_id` where identity persists, and give independent fragments new IDs. Both semantic and depth passes restore the exact same custom state.

`simulation.json` records the configuration, trajectory/driver/request SHA-256 hashes, cache path, elapsed time, and cache size.

## Contract-1 checkpoints and continuation validation

Bundled profiles set `"contract": 1`. Their ending frame's `custom.physics` binds the checkpoint to `backend`, `profile`, `version`, `model_sha256`, `adapter_sha256`, `step`, `checkpoint` (`res://...`), and `checkpoint_sha256`:

- Preserve `custom.physics` unchanged through `restore_state` / `export_state`.
- Checkpoints must stay inside the project and pass SHA-256 verification before continuation.
- Changing model parameters, adapter code (including helper files), or solver version requires an explicit state migration rather than silently restarting from initial conditions.
- The driver writes `solver_report.json` with `backend`, `profile`, `version`, `device`, `model_sha256`, and physical metrics.

Validate continuation by comparing an uninterrupted run against a split run restored in a fresh process/project copy (including the split's frame 0 before integration) across all physical state fields, constitutive/contact history, and conservation metrics (penetration, mass/energy balance, divergence).
