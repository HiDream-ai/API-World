# Godot Scene, Validation, and Snapshot Contract

`wa rollout` copies the source project into `OUTPUT/project` (ignoring `.godot/`) and refreshes the harness files `runner.gd`, `depth.gdshader`, `surface.gdshader`, and `limbs.gd` from package templates. Edit `scene.gd` (and project-owned `palette.json`, `model.json`, solver drivers, or custom assets) in your candidate project—do not rely on edits to the four refreshed harness files.

## Required `scene.gd` methods

| Method | Contract |
|---|---|
| `build(action: Dictionary)` | Construct scene geometry, collision bodies, lights/environment, behaviors, and an active `Camera3D` (`current = true`). Read optional JSON inputs from `action`. |
| `step(delta: float)` | Apply controls, forces, collision-aware motion, and discrete events at fixed timestep `delta = 1.0 / (24.0 * substeps)`. Let Godot integrate passive `RigidBody3D` motion. |
| `export_state() -> Dictionary` | Return JSON-compatible behavioral/custom state (timers, latch/door states, phase indices, solver cache references, non-default character dimensions). |
| `restore_state(state: Dictionary)` | Restore behavioral state and recreate or remove any dynamic topology **before** `runner.gd` restores saved node transforms and velocities. Must accept `{}` at startup. |

## Execution lifecycle

1. `wa rollout` runs `godot --headless --editor --import` and `--check-only` syntax checks on `runner.gd` and `scene.gd`.
2. **`bake` mode (built-in Godot physics)**: `runner.gd` disables `_process` and `_physics_process` on every node in `scene`, sets `Engine.physics_ticks_per_second = 24 * substeps`, awaits two physics frames, restores `--state` (or `{}`), validates the scene, captures frame 0, then steps `substeps` physics frames + `scene.step(delta)` per output frame (`1..N-1`).
3. **`recapture` and graphical passes (`semantic`, `depth`, `instance`, `normal`)**: `scene.process_mode` is set to `Node.PROCESS_MODE_DISABLED`, all `RigidBody3D` nodes are set to `freeze = true`, and `step()` is never called. Every pass restores the exact same snapshots from `trajectory.json`.

## Hard scene validation rules

`runner.gd`'s `validate_scene()` aborts the rollout (exit code 1) if any of the following fail:

- **Active camera**: `get_viewport().get_camera_3d()` must be non-null.
- **Semantic palette**: Every `MeshInstance3D` must set `set_meta("semantic_id", id)` where `str(id)` exists in `res://palette.json`. Always resolve IDs from `palette.json` by label name rather than hardcoding integers. `palette.json` **must** contain a `"sky"` entry (used for the semantic background color). Append new categories with distinct RGB colors without renumbering existing IDs.
- **Collision hierarchy**: Every `MeshInstance3D` must have a `CollisionObject3D` ancestor (`StaticBody3D`, `RigidBody3D`, `CharacterBody3D`, or `Area3D`).
- **Enabled collision shape**: For every **visible** `MeshInstance3D`, its nearest `CollisionObject3D` ancestor must have at least one direct child `CollisionShape3D` with `shape != null` and `disabled == false`. For non-blocking volumetric proxies (e.g., smoke/flame envelopes), use an `Area3D` with `collision_layer = 0`, `collision_mask = 0`, and an enabled `CollisionShape3D`.
- **Unique entity identity**: Every object root must have a non-empty, unique `instance_id` and `entity_kind` equal to `"static"` or `"dynamic"`.

## Entity metadata

| Node | Metadata key | Required | Purpose |
|---|---|---|---|
| Entity root (`Node3D` / `CollisionObject3D`) | `instance_id` | Recommended (fallback: root path) | Persistent whole-object ID preserved across turns in `trajectory.json` and `world_state.json`. |
| Entity root | `entity_label` | Recommended (fallback: node name) | Semantic category name recorded in snapshot `objects`. |
| Entity root | `entity_kind` | Must be `"static"` or `"dynamic"` | Defaults to `"dynamic"` for `CharacterBody3D`, else `"static"`. |
| Entity root | `appearance`, `appearance_version` | Optional | Descriptive appearance state/version string carried across snapshots. |
| `MeshInstance3D` | `semantic_id` | **Required** | Key into `palette.json` for category-level semantic rendering. |

Keep collision volumes aligned with visible surfaces, keep resting bodies supported without interpenetration, and check swept paths for scripted transforms (bodies, actors, props, and camera). Persist dynamic lights, material changes, and deformed mesh/solver references in `custom` state (`res://...` project-relative paths).

## Snapshot format

`trajectory.json` stores `{"fps": 24, "width": 832, "height": 480, "frames": [...], "simulation": {...}}`. `world_state.json` is the final frame (`frames[-1]`). Each frame snapshot has the form:

```json
{
  "frame": 0,
  "time": 0.0,
  "camera_fov": 55.0,
  "camera": {
    "path": "Camera",
    "fov": 55.0,
    "near": 0.05,
    "far": 4000.0,
    "width": 832,
    "height": 480,
    "intrinsic": [[460.96, 0.0, 416.0], [0.0, 460.96, 240.0], [0.0, 0.0, 1.0]],
    "camera_transform": [[0.759, 0.0, -0.651], [-0.264, 0.914, -0.308], [0.595, 0.406, 0.694], [6.0, 4.0, 7.0]]
  },
  "custom": {},
  "objects": {
    "NPC01": {
      "instance_id": "NPC01",
      "path": "NPC01",
      "label": "person",
      "kind": "dynamic",
      "appearance": "",
      "appearance_version": "0",
      "visible": true,
      "transform": [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0.9, 2]]
    }
  },
  "nodes": {
    "NPC01": {
      "basis": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
      "origin": [0.0, 0.9, 2.0],
      "visible": true,
      "instance_id": "NPC01",
      "entity_label": "person",
      "entity_kind": "dynamic",
      "velocity": [0.0, 0.0, 0.0],
      "collision_layer": 1,
      "collision_mask": 1
    }
  }
}
```

Additional per-node fields captured and restored by `runner.gd`:
- **`Camera3D`**: `camera_transform` (global `[basis.x, basis.y, basis.z, origin]`), `fov`, `current`, `near`, `far`, `projection`, `size`, `keep_aspect`, `frustum_offset`, `h_offset`, `v_offset`.
- **`RigidBody3D`**: `velocity` (`linear_velocity`), `angular_velocity`, `sleeping`.
- **`CharacterBody3D`**: `velocity`.
- **`CollisionShape3D`**: `disabled`.
- **`CollisionObject3D`**: `collision_layer`, `collision_mask`.

On restore, `runner.gd` runs `scene.restore_state(snapshot.custom)` first and then applies `snapshot.nodes` to matching node paths.

## Character representation

- **Third-person people** (anyone viewed from outside their own eyes, including NPCs in first-person shots): represent visible geometry with **only one sphere head and one rectangular box torso** (matching the starter `scene.gd`), plus collision body. Do not add separate articulated arms, hands, legs, or feet unless explicitly requested; express walking/carrying via whole-body transforms and interaction state.
- **First-person viewpoint character**: when the camera wearer's own limbs are visible, use `const Limbs = preload("res://limbs.gd")`:
  - `Limbs.dimensions(height = 1.75)` returns segment lengths (`upper_arm = 0.19h`, `forearm = 0.15h`, `hand = 0.10h`, `arm_max = 0.44h`, `thigh = 0.25h`, `shin = 0.25h`, `foot_height = 0.05h`, `leg_max = 0.55h`; at `height = 1.75`, shoulder-to-fingertip reach is `0.77` and hip-to-sole reach is `0.9625`).
  - `Limbs.solve(root, target, bend_direction, upper_length, lower_length)` returns `{"joint", "end", "reachable"}` with fixed segment lengths. Keep limb segment geometry fixed across poses and move the body when a target is out of reach; persist non-default dimensions in `custom` state.

## Semantic Rollout and native depth alignment

All renders run at **832 × 480**, **24 fps** (`1–336` frames) via OpenGL Compatibility (`gl_compatibility` / `opengl3`):

- **`semantic`**: Unshaded exact palette colors with AA, shadows, and lights disabled; small framebuffer quantization errors are snapped back to exact palette RGB before saving `semantic/NNNNNN.png` and encoding multi-frame `semantic.mp4` using lossless `libx264rgb` (`rgb24`). Unexpected colors outside tolerance fail the rollout. Because `rgb24` H.264 is not decoded by many browsers or QuickTime, inspect `semantic.mp4` with `mpv`, `vlc`, or `ffplay` (or view PNGs in `semantic/`).
- **`godot_depth/` (native depth & surface geometry bundle)**: Every rollout runs native `depth`, `instance`, and `normal` passes (`depth.gdshader` and `surface.gdshader`) and exports:
  - `godot_depth/manifest.json`: `method: "godot"`, `units: "scene_units"`, `depth_axis: "camera_z"`, `confidence_kind: "validity_mask"`, `encoding_bits: 21`, `rgb_sha256`, `trajectory_sha256`, `world_state_sha256`, `guidance`, and per-frame `items` (`near`, `far`, `intrinsic`, `camera_transform`, `valid_fraction`, `vertical_fov_degrees`, per-surface `instances` mapping `{surface_id, instance_id, geometry_version, transform}`, and relative filenames).
  - `godot_depth/NNN.npz`: `depth` (float32 camera-space Z, 0 for sky), `confidence` (float32 validity mask), `relative_depth` (2–98% log-depth normalized), `valid` (bool mask), `intrinsic` (float32 3×3), `instance` (int32 per-surface code, 0 for sky), and `normal` (float32 world-space surface normals, 0 for sky).
  - `godot_depth/NNN_input.png` (paired semantic frame), `NNN_depth.png` (bright = near, magenta = sky/invalid), and `NNN_confidence.png` (validity mask).
  Compare `godot_depth/` directly with `wa image-depth` (VGGT-Omega) output to check 3D depth ordering, occlusions, and vertical FOV alignment.
