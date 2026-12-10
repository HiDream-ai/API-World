from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from .common import TEMPLATES, FPS, WIDTH, HEIGHT, read_json, write_json, fingerprint
from .media import encode_frames, restore_palette
from . import physics


def display_command(software=False):
    """VirtualGL redirects Xvfb's OpenGL rendering to the NVIDIA EGL device."""
    if software:
        return ["xvfb-run", "-a"]
    return ["xvfb-run", "-a", "-s", "-screen 0 1024x768x24", "vglrun",
            "-d", "egl"]


def export_depth(output, result, count, source_frames=None):
    """Decode native depth, mesh identities and world-space normals."""
    import numpy as np
    from PIL import Image

    from .depth import GUIDANCE, export_prediction

    def digits(mode, index):
        with Image.open(output / mode / f"{index:06d}.png") as image:
            return np.asarray(image.convert("RGB"), dtype=np.int32) - 64

    def unpack(rgb):
        return (rgb[..., 0] << 14) | (rgb[..., 1] << 7) | rgb[..., 2]

    directory = output / "godot_depth"
    directory.mkdir()
    items = []
    for index in range(count):
        metadata = read_json(output / "depth" / f"{index:06d}.json")
        metadata["instances"] = read_json(output / "instance" / f"{index:06d}.json")
        depth_digits = digits("depth", index)
        if np.any((depth_digits < 0) | (depth_digits > 127)):
            raise ValueError("Native depth transport was altered by rendering/postprocessing.")
        code = unpack(depth_digits)
        values = code.astype(np.float32) * (metadata["far"] / 2097151.0)
        valid = code > 0
        confidence = valid.astype(np.float32)

        instance_digits = digits("instance", index)
        normal_digits = digits("normal", index)
        instance = np.zeros(code.shape, np.int32)
        normal = np.zeros((*code.shape, 3), np.float32)
        instance[valid] = unpack(instance_digits[valid])
        surface = valid & (instance > 0)
        if (any(key not in metadata["instances"] for key in map(str, np.unique(instance[surface])))
                or np.any((instance_digits[valid] < 0) | (instance_digits[valid] > 127))
                or np.any((normal_digits[surface] < 0) | (normal_digits[surface] > 127))):
            raise ValueError("Native surface transport was altered by rendering/postprocessing.")
        normal[surface] = normal_digits[surface].astype(np.float32) * (2 / 127) - 1

        copied = directory / f"{index:03d}_input.png"
        shutil.copy2(output / "semantic" / f"{index:06d}.png", copied)
        source_index = index if source_frames is None else source_frames[index]
        item = export_prediction(directory, index, {
            "path": str(copied), "role": f"Godot native depth, frame {index}",
            "frame": index, "time": source_index / FPS, "method": "godot", **metadata,
            **({"source_frame": source_index} if source_frames is not None else {}),
        }, values, confidence, metadata["intrinsic"])
        array_path = directory / item["data"]
        with np.load(array_path) as arrays:
            depth_arrays = dict(arrays)
        np.savez_compressed(array_path, **depth_arrays, instance=instance, normal=normal)
        item["path"] = copied.name
        items.append(item)

    observation = (result["semantic_end"] if source_frames is not None
                   else result.get("semantic_rollout") or result["semantic_first"])
    write_json(directory / "manifest.json", {
        "method": "godot", "units": "scene_units", "depth_axis": "camera_z",
        "confidence_kind": "validity_mask", "encoding_bits": 21,
        "width": WIDTH, "height": HEIGHT, "fps": FPS, "frames": count,
        "rgb_sha256": fingerprint(observation),
        **({"source_frames": source_frames} if source_frames is not None else {}),
        "trajectory_sha256": fingerprint(result["trajectory"]),
        "world_state_sha256": fingerprint(result["world_state"]), "guidance": GUIDANCE, "items": items,
    })
    for mode in ("depth", "instance", "normal"):
        shutil.rmtree(output / mode)
    result["godot_depth"] = str(directory)


def scaffold(destination):
    from .palette import labels

    destination = Path(destination).resolve()
    shutil.copytree(TEMPLATES / "godot", destination)
    write_json(destination / "palette.json", {
        str(index): {"label": label, "color": list(color)}
        for index, (label, color) in enumerate(labels.items())})
    return {"project": str(destination)}


def render(request, directory):
    source_project = Path(request["project"]).resolve(strict=True)
    output = Path(directory).resolve()
    if output.is_relative_to(source_project):
        raise ValueError("Choose a rollout directory outside the source project.")
    count = request.get("frames", 1)
    if type(count) is not int or not 1 <= count <= 336:
        raise ValueError("Render frames must be an integer in 1..336.")
    output.mkdir(parents=True, exist_ok=False)
    # Render an isolated project with the current capture contract; accepted worlds
    # and the author's working candidate stay intact, including older runner versions.
    project = output / "project"
    shutil.copytree(source_project, project, ignore=shutil.ignore_patterns(".godot"))
    for name in ["runner.gd", "depth.gdshader", "surface.gdshader", "limbs.gd"]:
        shutil.copy2(TEMPLATES / "godot" / name, project / name)
    env = {**os.environ, "GODOT_SILENCE_ROOT_WARNING": "1"}
    software = request.get("software", False)
    display = display_command(software)
    if software:
        env["LIBGL_ALWAYS_SOFTWARE"] = "1"
    else:
        env.pop("LIBGL_ALWAYS_SOFTWARE", None)
    base = ["godot", "--path", str(project), "--audio-driver", "Dummy", "--fixed-fps", str(FPS)]
    def execute(args):
        subprocess.run(args, env=env, check=True, timeout=1800, stdout=sys.stderr)
    # Import generated assets before the script is loaded.
    execute(["godot", "--headless", "--editor", "--path", str(project), "--import"])
    for script in ["runner.gd", "scene.gd"]:
        execute(["godot", "--headless", "--path", str(project), "--check-only", "--script", f"res://{script}"])
    source_frames = None
    trajectory = Path(request.get("trajectory", output / "trajectory.json")).resolve()
    common = [f"--output={output}", f"--frames={count}",
              f"--state={request.get('state', '')}", f"--action={request.get('action', '')}"]
    simulation = None
    if not request.get("trajectory"):
        action = read_json(request["action"]) if request.get("action") else {}
        config = physics.configuration(action)
        if config["backend"] == "godot":
            ticks = FPS * config["substeps"]
            bake_base = [*base[:-1], str(ticks)]
            execute(bake_base + ["--headless", "--", "--mode=bake",
                                f"--substeps={config['substeps']}", *common])
            simulation = config
        else:
            initial = read_json(request["state"]) if request.get("state") else {}
            trajectory, simulation = physics.simulate(config, project, output, count, action, initial)
            request = {**request, "trajectory": str(trajectory), "recapture": True}
            # Import solver-generated meshes before restoring their snapshots.
            execute(["godot", "--headless", "--editor", "--path", str(project), "--import"])
    data = read_json(trajectory)
    recapture = request.get("recapture", False)
    missing_camera = any("camera" not in frame for frame in data["frames"])
    if recapture or missing_camera:
        # Restore the authored timeline in the edited scene and capture actual nodes
        # and custom state, including additions and removals, without advancing time.
        execute(base + ["--headless", "--", "--mode=recapture", f"--trajectory={trajectory}", *common])
        trajectory = output / "trajectory.json"
        captured = read_json(trajectory)
        if recapture:
            data = captured
        else:
            # Backfill camera calibration in legacy timelines while retaining the saved states.
            for frame, snapshot in zip(data["frames"], captured["frames"]):
                frame.setdefault("camera", snapshot["camera"])
            write_json(trajectory, data)
    if simulation is not None:
        data["simulation"] = simulation
        write_json(trajectory, data)
    if request.get("frame_indices") is not None:
        source_frames = request["frame_indices"]
        if (not source_frames or source_frames != sorted(set(source_frames)) or
                source_frames[0] < 0 or source_frames[-1] != len(data["frames"]) - 1):
            raise ValueError("Sampled frames must be sorted, unique, in range and include the ending.")
        data = {**data, "frames": [data["frames"][index] for index in source_frames]}
        trajectory = output / "trajectory.json"
        write_json(trajectory, data)
    if len(data["frames"]) != count:
        raise ValueError("Trajectory frame count mismatch")
    write_json(output / "world_state.json", data["frames"][-1])
    result = {"trajectory": str(trajectory), "world_state": str(output / "world_state.json"), "project": str(project)}
    if data.get("simulation") is not None:
        provenance = output / "simulation.json"
        write_json(provenance, {**data["simulation"], "fps": FPS, "frames": count,
                               "trajectory_sha256": fingerprint(trajectory)})
        result["simulation"] = str(provenance)
    for mode in ["semantic", "depth", "instance", "normal"]:
        execute([*display, *base, "--display-driver", "x11",
                 "--rendering-method", "gl_compatibility", "--rendering-driver", "opengl3",
                 "--resolution", f"{WIDTH}x{HEIGHT}", "--disable-vsync",
                 "--", f"--require-gpu={str(not software).lower()}", f"--mode={mode}",
                 f"--trajectory={trajectory}", *common])
        frames = sorted((output / mode).glob("*.png"))
        if len(frames) != count:
            raise ValueError(f"{mode}: expected {count} frames, got {len(frames)}; inspect Godot log")
        if mode == "semantic":
            restore_palette(output / "semantic", read_json(project / "palette.json"))
            if count > 1 and source_frames is None:
                video = output / "semantic.mp4"
                encode_frames(output / "semantic", video, semantic=True)
                result["semantic_rollout"] = str(video)
            result.update(semantic_first=str(frames[0]), semantic_end=str(frames[-1]))
    export_depth(output, result, count, source_frames)
    write_json(output / "render.json", {"artifacts": result, "trajectory_sha256": fingerprint(trajectory),
                                        "renderer": read_json(output / "renderer.json")})
    return result
