"""Assemble and verify model-agnostic multimodal reference bundles."""
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from . import memory
from .common import FPS, fingerprint, read_json, write_json
from .views import select_history


def object_locations(native_directory, objects):
    items = read_json(Path(native_directory) / "manifest.json")["items"]
    locations = {identity: [] for identity in objects}
    if not locations:
        return {}
    for frame, item in enumerate(items):
        with np.load(Path(native_directory) / item["data"]) as arrays:
            masks = memory.object_masks(item, arrays, locations)
        for identity, mask in masks.items():
            yy, xx = np.where(mask)
            if len(xx):
                locations[identity].append({"frame": frame, "time": frame / FPS,
                    "box": [int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)]})
    result = {}
    for identity, observations in locations.items():
        if not observations:
            continue
        intervals = []
        for value in observations:
            frame = value["frame"]
            if not intervals or frame != intervals[-1][1] + 1:
                intervals.append([frame, frame])
            else:
                intervals[-1][1] = frame
        anchors = {0, len(items) // 2, len(items) - 1, *(f for span in intervals for f in span)}
        result[identity] = {"visible_intervals": intervals,
                            "proxy_locations": [v for v in observations if v["frame"] in anchors]}
    return result


def dynamic_object_locations(rendered, objects, trajectory, native):
    moved, _ = memory.movement(trajectory, native)
    dynamic = {}
    for frame in trajectory["frames"]:
        for identity, record in frame.get("objects", {}).items():
            if record["kind"] == "dynamic" or objects.get(identity, {}).get("kind") == "dynamic" or identity in moved:
                dynamic.setdefault(identity, record["label"])
    return {identity: {"label": dynamic[identity], **location}
            for identity, location in object_locations(rendered["godot_depth"], dynamic).items()}


def inspect_inputs(rollout_dir, memory_dir):
    rendered = memory.rollout_paths(rollout_dir)
    trajectory, native = memory.load_geometry(rendered["trajectory"], rendered["godot_depth"])
    memory_dir = Path(memory_dir).expanduser().resolve(strict=True)
    manifest = memory.validate(memory_dir)
    locations = dynamic_object_locations(rendered, manifest["objects"], trajectory, native)
    objects = {}
    for identity, location in locations.items():
        views = manifest["objects"].get(identity, {}).get("views", {})
        objects[identity] = {**location, "views": {
            view: {**image, "path": str(memory_dir / image["path"])}
            for view, image in views.items()}}
    return {"inspection": True, "dynamic_object_locations": objects, **rendered,
            "guidance": "Choose available object_views for visible dynamic instances. Prefer one view "
                        "that covers the visible appearance; add views for distinct exposed sides. "
                        "Historical frames supply compatible static appearance."}


def selected_views(objects, locations, choices):
    if not isinstance(choices, dict) or set(choices) - locations.keys():
        raise ValueError("object_views must map visible dynamic instance IDs to available view names.")
    selected = []
    for identity in sorted(choices):
        names = choices[identity]
        available = objects.get(identity, {}).get("views", {})
        if (not isinstance(names, list) or not 1 <= len(names) <= len(memory.VIEWS)
                or any(not isinstance(view, str) or view not in available for view in names)
                or len(set(names)) != len(names)):
            raise ValueError("object_views must select distinct available views per object.")
        selected.extend((identity, view) for view in memory.VIEWS if view in names)
    return selected


def prepare_cutout(source, destination):
    """Center an RGBA observation on a square neutral-gray RGB canvas."""
    with Image.open(source) as image:
        edge = max(image.size)
        canvas = Image.new("RGB", (edge, edge), (128, 128, 128))
        canvas.paste(image, ((edge - image.width) // 2, (edge - image.height) // 2), image.getchannel("A"))
        canvas.save(destination)


def build(rollout_dir, memory_dir, output_dir, *, first_frame=None, last_second=None,
          object_views=None, exclude_history=(), chunk=None):
    if first_frame is not None and last_second is not None:
        raise ValueError("Provide at most one of first_frame and last_second.")
    first_frame = memory.input_file(first_frame) if first_frame is not None else None
    last_second = memory.input_file(last_second) if last_second is not None else None
    rendered = memory.rollout_paths(rollout_dir)
    semantic = rendered["semantic_rollout"]
    if semantic is None:
        raise ValueError("References require semantic.mp4 in the target rollout.")
    trajectory, native = memory.load_geometry(rendered["trajectory"], rendered["godot_depth"])
    if native.get("rgb_sha256") and fingerprint(semantic) != native["rgb_sha256"]:
        raise ValueError("Semantic video does not match the target native depth bundle.")
    memory_dir = Path(memory_dir).expanduser().resolve(strict=True)
    manifest = memory.validate(memory_dir)
    if chunk is None:
        chunk = manifest["chunk"] + (memory.stage_name(manifest["stage"]) != "prepare")
    if type(chunk) is not int or chunk < 0:
        raise ValueError("Reference chunk must be a nonnegative integer.")
    if not isinstance(exclude_history, (list, tuple)) or any(
            not isinstance(item, dict) or set(item) != {"chunk", "frame"}
            or any(type(i) is not int or i < 0 for i in item.values()) for item in exclude_history):
        raise ValueError("exclude_history must list nonnegative integer chunk/frame pairs.")

    locations = dynamic_object_locations(rendered, manifest["objects"], trajectory, native)
    choices = {} if object_views is None else object_views
    chosen = selected_views(manifest["objects"], locations, choices)
    history = manifest["history"]
    if first_frame:
        opening_sha = fingerprint(first_frame)
        history = [source for source in history
                   if not source.get("image") or fingerprint(source["image"]) != opening_sha]
    matches = select_history(history, manifest["objects"], rendered["godot_depth"], trajectory, exclude_history)
    sources = [str(memory_dir), rendered["trajectory"], rendered["godot_depth"], semantic]
    sources.extend(path for path in (first_frame, last_second) if path)
    directory = memory.output_directory(output_dir, [*sources, *(item["path"] for item in manifest["source_evidence"])])
    items = []

    def add(kind, key, role, write, suffix, **metadata):
        name = f"{len(items):03d}_{key}{suffix}"
        destination = directory / name
        write(destination)
        label = "Picture" if kind == "image" else "Video"
        number = sum(item["type"] == kind for item in items) + 1
        items.append({"path": name, "sha256": fingerprint(destination), "type": kind, "key": key,
                      "label": f"<{label} {number}>", "role": role, **metadata})

    def copy(path, kind, key, role):
        add(kind, key, role, lambda destination: shutil.copy2(path, destination), Path(path).suffix)

    try:
        if first_frame:
            copy(first_frame, "image", "first_frame", "Opening appearance and identity.")
        for index, match in enumerate(matches, start=1):
            source, frame = match["source"], match["frame"]
            add("image", f"history_{index}", "Historical appearance in matched regions.",
                lambda destination: memory.source_image(source, frame, destination), ".png",
                source_chunk=source["chunk"], source_frame=frame, source_time=frame / FPS,
                matched_instances=match["matched_instances"], target_frames=match["target_frames"],
                new_samples=match["new_samples"], new_coverage_ratio=match["new_coverage_ratio"],
                coverable_samples=match["coverable_samples"], selection_rank=match["selection_rank"])
            sources.append(source["video"] if "video" in source else source["image"])
        for identity, view in chosen:
            obj = manifest["objects"][identity]
            observation = obj["views"][view]
            source = memory_dir / observation["path"]
            location = locations[identity]
            add("image", f"object_{len(items)}_{view}", f"Observed {view} view of {obj['label']} ({identity}).",
                lambda destination: prepare_cutout(source, destination), ".png",
                instance_id=identity, view=view, view_note=observation["note"],
                appearance_version=observation["appearance_version"],
                observed_appearance_version=observation["observed_appearance_version"],
                source_chunk=observation["chunk"], source_frame=observation["frame"],
                visible_intervals=location["visible_intervals"], proxy_locations=location["proxy_locations"])
            sources.append(str(source))
        copy(semantic, "video", "proxy", "Current semantic structure, motion and timing.")
        if last_second:
            copy(last_second, "video", "last_second", "Previous observation for appearance and motion continuity.")
        frames = len(trajectory["frames"])
        indices = sorted({0, frames // 2, frames - 1, *memory.state_events(trajectory)})
        states = [{"frame": i, "time": i / FPS, "objects": trajectory["frames"][i].get("objects", {}),
                   "custom": trajectory["frames"][i].get("custom", {})} for i in indices]
        write_json(directory / "manifest.json", {"version": 1, "chunk": chunk, "frames": frames,
            "items": items, "object_views": choices, "semantic_states": states, "guidance": memory.GUIDANCE,
            "source_evidence": memory.source_evidence(sources)})
        return describe(directory)
    except Exception:
        shutil.rmtree(directory)
        raise


def validate(directory):
    directory = Path(directory).expanduser().resolve(strict=True)
    manifest = read_json(directory / "manifest.json")
    if manifest.get("version") != 1:
        raise ValueError("Unsupported reference pack version.")
    counts = {"image": 0, "video": 0}
    keys, paths = {}, set()
    for item in manifest["items"]:
        kind, key = item["type"], item["key"]
        if kind not in counts:
            raise ValueError("Unsupported reference type.")
        counts[kind] += 1
        prefix = "Picture" if kind == "image" else "Video"
        if item["label"] != f"<{prefix} {counts[kind]}>" or key in keys:
            raise ValueError("Reference labels and keys must be unique and ordered.")
        keys[key] = kind
        relative = Path(item["path"])
        path = (directory / relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(directory) or path in paths or not path.is_file():
            raise ValueError("Reference items must use distinct files inside the pack.")
        paths.add(path)
        if fingerprint(path) != item["sha256"]:
            raise ValueError("Reference media changed after selection.")
    if (keys.get("proxy") != "video" or ("first_frame" in keys and "last_second" in keys)
            or keys.get("first_frame", "image") != "image" or keys.get("last_second", "video") != "video"):
        raise ValueError("References require a semantic video and allow one optional opening or continuation anchor.")
    if not memory.verify_evidence(manifest["source_evidence"]):
        raise ValueError("Reference pack is missing its source evidence.")
    return manifest


def describe(directory):
    manifest = validate(directory)
    return {"references": str(Path(directory).expanduser().resolve()), "reference_map": manifest["items"],
            "chunk": manifest["chunk"], "semantic_states": manifest["semantic_states"], "guidance": manifest["guidance"]}
