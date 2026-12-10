"""Observed entity views and history with immutable source evidence."""
from copy import deepcopy
import hashlib
from pathlib import Path
import shutil
import uuid

import numpy as np
from PIL import Image

from .common import FPS, WIDTH, HEIGHT, fingerprint, read_json, write_json

STAGES = ("init", "prepare", "update")
VIEWS = ("front", "back", "side", "top")
GUIDANCE = (
    "Current Godot proxy and timed semantic state govern object count, layout, presence, motion and changes. "
    "Historical pictures supply only still-valid appearance in matched regions; do not restore old "
    "positions, departed objects, writing or other superseded states. Complete unobserved regions coherently. "
    "Object pictures are actual segmented observations. Pictures with the same instance ID depict one "
    "object from different views. Ignore the gray padding. "
    "Preserve observed identity while applying current changes; missing views are unknown. "
)


def sample_frames(frames, extra=()):
    if type(frames) is not int or frames < 1:
        raise ValueError("Memory needs a positive frame count.")
    if any(type(i) is not int or not 0 <= i < frames for i in extra):
        raise ValueError("Memory extra frames must be original video frame indices in range.")
    return sorted({*range(0, frames, FPS // 4), frames - 1, *extra})


def movement(trajectory, native=None):
    """Track world-space whole-object/child motion for references and sampling."""
    seen, moved, events = {}, set(), set()
    for index, snapshot in enumerate(trajectory["frames"]):
        records = [(("object", identity), identity, record["transform"])
                   for identity, record in snapshot.get("objects", {}).items()]
        if native is not None:
            records += [(("surface", s["surface_id"], s["instance_id"]), s["instance_id"], s["transform"])
                        for s in native["items"][index].get("instances", {}).values()]
        for key, identity, transform in records:
            current = np.asarray(transform)
            if key in seen and not np.allclose(seen[key], current, rtol=1e-6, atol=1e-6):
                if identity not in moved:
                    events.update((max(0, index - 1), index))
                moved.add(identity)
            seen[key] = current
    return moved, sorted(events)


def state_events(trajectory):
    """Include boundaries of discrete appearance, visibility and custom changes."""
    previous, events = None, set()
    for i, snapshot in enumerate(trajectory["frames"]):
        value = ({key: {field: obj.get(field) for field in ("visible", "appearance", "appearance_version")}
                  for key, obj in snapshot.get("objects", {}).items()}, snapshot.get("custom", {}))
        if previous is not None and value != previous:
            events.update((i - 1, i))
        previous = value
    return sorted(events)


def object_masks(item, arrays, objects):
    masks = {identity: np.zeros(arrays["depth"].shape, bool) for identity in objects}
    for code, surface in item.get("instances", {}).items():
        identity = surface["instance_id"]
        if identity in masks:
            masks[identity] |= arrays["instance"] == int(code)
    return masks


def input_file(path):
    path = Path(path).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"Expected a file: {path}")
    return str(path)


def rollout_paths(rollout):
    directory = Path(rollout).expanduser().resolve(strict=True)
    depth = directory / "godot_depth"
    input_file(depth / "manifest.json")
    semantic = directory / "semantic.mp4"
    return {"trajectory": input_file(directory / "trajectory.json"), "godot_depth": str(depth),
            "semantic_rollout": input_file(semantic) if semantic.is_file() else None}


def load_geometry(trajectory, godot_depth):
    timeline = read_json(trajectory)
    native = read_json(Path(godot_depth) / "manifest.json")
    frames, items = timeline["frames"], native["items"]
    if (not frames or len(frames) != len(items)
            or any(item["frame"] != index for index, item in enumerate(items))
            or any("instances" not in item for item in items)):
        raise ValueError("Memory requires matching trajectory frames and native depth with instance capture.")
    if native.get("trajectory_sha256") and fingerprint(trajectory) != native["trajectory_sha256"]:
        raise ValueError("Native depth does not match the rollout trajectory.")
    return timeline, native


def stage_name(stage):
    stage = stage.removeprefix("memory_")
    if stage not in STAGES:
        raise ValueError("Memory stage must be init, prepare or update.")
    return stage


def make_request(rollout, *, stage=None, previous=None, first_frame=None, video=None,
                 final_depth=None, chunk=None, extra_frames=(), view_updates=None, appearance_updates=None):
    """Resolve a request from rollout and observation paths."""
    stage = stage_name(stage or ("init" if previous is None else "update" if video else "prepare"))
    if (stage == "init") != (previous is None):
        raise ValueError("Provide previous Memory for prepare or update. Start init with a fresh registry.")
    request = rollout_paths(rollout)
    timeline, _ = load_geometry(request["trajectory"], request["godot_depth"])
    frames = len(timeline["frames"])
    if previous is not None:
        previous = str(Path(previous).expanduser().resolve(strict=True))
    if chunk is None:
        chunk = 0 if previous is None else read_json(Path(previous) / "manifest.json")["chunk"] + 1
    if type(chunk) is not int or chunk < 0:
        raise ValueError("Memory chunk must be a nonnegative integer.")
    if not isinstance(extra_frames, (list, tuple)):
        raise ValueError("extra_frames must be a list of frame indices.")
    sample_frames(frames, extra_frames)
    if stage == "update" and video is None:
        raise ValueError("Memory update requires an observed video.")
    if stage == "init" and video is None and (frames != 1 or first_frame is None):
        raise ValueError("Memory init requires an observed video or a first frame with a one-frame rollout.")
    first_frame = input_file(first_frame) if first_frame is not None else None
    video = input_file(video) if video is not None else None
    if video:
        from .media import check_video
        check_video(video, frames)
    if final_depth is not None:
        final_depth = str(Path(final_depth).expanduser().resolve(strict=True))
        input_file(Path(final_depth) / "manifest.json")
    world_state = input_file(Path(rollout).expanduser().resolve() / "world_state.json")
    request.update(stage=stage, chunk=chunk, frames=frames, world_state=world_state,
                   first_frame=first_frame, previous=previous, video=video, final_depth=final_depth,
                   extra_frames=extra_frames, view_updates={} if view_updates is None else view_updates,
                   appearance_updates={} if appearance_updates is None else appearance_updates)
    request["sources"] = list(dict.fromkeys(p for p in (
        first_frame, previous, request["trajectory"], request["godot_depth"],
        world_state, video, final_depth) if p))
    return request


def source_evidence(paths):
    return [{"path": path, "sha256": fingerprint(path)} for path in dict.fromkeys(paths)]


def verify_evidence(items):
    paths = set()
    for item in items:
        path = item["path"]
        if path in paths or fingerprint(path) != item["sha256"]:
            raise ValueError(f"Duplicate or changed source evidence: {path}")
        paths.add(path)
    return paths


def output_directory(directory, sources):
    directory = Path(directory).expanduser().resolve()
    if any(directory.is_relative_to(Path(source).resolve()) for source in sources):
        raise ValueError("Choose an output directory outside the input sources.")
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def appearance_version(record, stored):
    semantic = record.get("appearance_version", "0")
    if stored.get("semantic_appearance_version", stored.get("appearance_version", "0")) == semantic:
        return stored.get("appearance_version", semantic)
    return semantic


def index_source(request, objects, previous_objects=None):
    """Index accepted media without decoding RGB or invoking a model."""
    timeline = read_json(request["trajectory"])
    native = read_json(Path(request["godot_depth"]) / "manifest.json")
    _, motion_events = movement(timeline, native)
    indices = sample_frames(request["frames"], [*motion_events, *state_events(timeline), *request.get("extra_frames", [])])
    source = {key: request[key] for key in ("chunk", "frames", "trajectory", "godot_depth", "world_state")}
    source.update({"video": request["video"]} if request.get("video") else {"image": request["first_frame"]})
    if request.get("final_depth"):
        source["final_depth"] = request["final_depth"]
    source["samples"] = []
    for frame in indices:
        snapshot = timeline["frames"][frame].get("objects", {})
        item = native["items"][frame]
        with np.load(Path(source["godot_depth"]) / item["data"]) as arrays:
            masks = object_masks(item, arrays, snapshot)
        versions = {key: appearance_version(obj, (previous_objects or {}).get(key, {})) for key, obj in snapshot.items()}
        if frame == request["frames"] - 1:
            versions.update({key: obj.get("appearance_version", "0") for key, obj in objects.items()})
        source["samples"].append({"frame": frame, "visible": {key: int(mask.sum()) for key, mask in masks.items() if mask.any()},
                                  "appearance_versions": versions})
    return source


def source_image(source, frame, output):
    from .media import image_frame
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if "video" in source:
        return image_frame(source["video"], frame, output)
    if frame != 0:
        raise ValueError("An initial image has only frame 0.")
    with Image.open(source["image"]) as image:
        image.convert("RGB").save(output, format="PNG")
    return str(output)


def prepare_manifest(request, inspect_only=False):
    """Construct the registry and apply explicit appearance invalidations, without SAM."""
    stage = stage_name(request["stage"])
    old = validate(request["previous"]) if request.get("previous") else {
        "objects": {}, "retired_ids": [], "history": [], "source_evidence": []}
    if old.get("chunk", -1) >= request["chunk"] and not (
            stage_name(old["stage"]) == "prepare" and stage == "update" and old["chunk"] == request["chunk"]):
        raise ValueError("Memory chunk must advance, or finalize a prepared chunk with update.")
    timeline = read_json(request["trajectory"])
    native = read_json(Path(request["godot_depth"]) / "manifest.json")
    final = read_json(request["world_state"])
    if "objects" not in final or any("objects" not in frame for frame in timeline["frames"]):
        raise ValueError("Memory requires the Godot object capture contract.")
    moved, _ = movement(timeline, native)
    current = {}
    for frame in timeline["frames"]:
        for identity, record in frame["objects"].items():
            current.setdefault(identity, record)
    previously_retired = set(old["retired_ids"]) & (current.keys() | final["objects"].keys())
    if previously_retired:
        raise ValueError(f"Retired instance IDs cannot be reused: {sorted(previously_retired)}")
    if stage == "update":
        current = final["objects"]
    changes = request.get("appearance_updates", {})
    additions = request.get("view_updates", {})
    if not isinstance(changes, dict) or not isinstance(additions, dict):
        raise ValueError("Memory updates must be maps keyed by instance ID.")
    unknown = (set(changes) | set(additions)) - set(current)
    if unknown:
        raise ValueError(f"Unknown Memory instance IDs: {sorted(unknown)}")
    if changes and stage != "update":
        raise ValueError("Apply lasting appearance changes during update with an observed video.")
    manifest = deepcopy(old)
    manifest.update(version=3, stage=stage, chunk=request["chunk"], objects={},
        decisions={"view_updates": deepcopy(additions), "appearance_updates": deepcopy(changes)},
        update_report=[], source_evidence=list({
            **{item["path"]: item for item in old["source_evidence"]},
            **{item["path"]: item for item in source_evidence(request["sources"])}}.values()))
    manifest["retired_ids"] = sorted(set(old["retired_ids"]) | (set(old["objects"]) - set(current)))
    for identity, record in current.items():
        prior = old["objects"].get(identity, {})
        obj = {**deepcopy(prior), **record, "views": deepcopy(prior.get("views", {}))}
        obj["kind"] = "dynamic" if record["kind"] == "dynamic" or prior.get("kind") == "dynamic" or identity in moved else "static"
        obj["appearance_version"] = appearance_version(record, prior)
        obj["semantic_appearance_version"] = record.get("appearance_version", "0")
        if prior and obj["appearance_version"] == prior.get("appearance_version", "0"):
            obj["appearance"] = prior.get("appearance", record.get("appearance", ""))
        if stage == "prepare" and prior:
            # The accepted starting appearance is used until the new video is observed.
            for field in ("appearance", "appearance_version", "semantic_appearance_version"):
                if field in prior:
                    obj[field] = prior[field]
        change = changes.get(identity)
        version_changed = prior and obj["appearance_version"] != prior.get("appearance_version", "0")
        if version_changed and change is None and not inspect_only:
            raise ValueError(f"{identity}: specify appearance_updates.invalidate_views for the changed appearance.")
        if change is not None:
            if (not isinstance(change, dict) or not isinstance(change.get("description"), str)
                    or not change["description"].strip() or not isinstance(change.get("invalidate_views"), list)
                    or any(v not in VIEWS for v in change["invalidate_views"])
                    or len(set(change["invalidate_views"])) != len(change["invalidate_views"])):
                raise ValueError("Appearance updates need description and unique invalidate_views from front/back/side/top.")
            obj["appearance"] = change["description"]
            if obj["appearance_version"] == prior.get("appearance_version", "0"):
                obj["appearance_version"] = f"{obj['appearance_version']}@{request['chunk']}"
            for view in change["invalidate_views"]:
                obj["views"].pop(view, None)
            for image in obj["views"].values():
                image.update(appearance_version=obj["appearance_version"], retained_at_chunk=request["chunk"])
        manifest["objects"][identity] = obj
    if stage != "prepare":
        manifest["history"].append(index_source(request, manifest["objects"], old["objects"]))
    return manifest


def source_version(source, identity, frame):
    indexed = [item for item in source["samples"] if item["frame"] <= frame]
    return indexed[-1]["appearance_versions"].get(identity) if indexed else None


def selected_observations(request, manifest):
    """Validate agent decisions before inference; occupied slots are no-ops."""
    sources = {source["chunk"]: source for source in manifest["history"]}
    selected = []
    for identity, updates in request.get("view_updates", {}).items():
        if not isinstance(updates, list):
            raise ValueError("view_updates values must be lists of view/chunk/frame/note records.")
        seen, frames = set(), set()
        obj = manifest["objects"][identity]
        for update in updates:
            if not isinstance(update, dict):
                raise ValueError("Selected observations must be view/chunk/frame/note records.")
            view = update.get("view")
            if view not in VIEWS or view in seen:
                raise ValueError("Each object may update each of front/back/side/top at most once.")
            seen.add(view)
            if view in obj["views"]:
                manifest["update_report"].append({"instance_id": identity, "view": view, "status": "occupied"})
                continue
            if not isinstance(update.get("note"), str) or not update["note"].strip():
                raise ValueError("Selected observations need a note describing the actual view and selection reason.")
            chunk, frame = update.get("chunk"), update.get("frame")
            source = sources.get(chunk) if type(chunk) is int else None
            if source is None or type(frame) is not int or not 0 <= frame < source["frames"]:
                raise ValueError("Selected observation must be a valid frame of accepted/current media.")
            if (chunk, frame) in frames:
                raise ValueError("One observation cannot fill multiple views of the same object.")
            frames.add((chunk, frame))
            changed = identity in request.get("appearance_updates", {})
            if changed and chunk != request["chunk"]:
                raise ValueError("Appearance updates require observations from the current accepted video.")
            version = source_version(source, identity, frame)
            if version != obj.get("appearance_version", "0"):
                # An observed change can precede the indexed ending annotation.
                snapshot = read_json(source["trajectory"])["frames"][frame].get("objects", {}).get(identity, {})
                observed_change = changed and snapshot.get("appearance_version", "0") == obj["semantic_appearance_version"]
                new_observation = chunk == request["chunk"] and not snapshot and update.get("box") is not None
                if not (observed_change or new_observation):
                    raise ValueError("Selected observation has a stale or unknown appearance version.")
            box = update.get("box")
            if box is not None and (not isinstance(box, list) or len(box) != 4
                    or any(type(v) is not int for v in box)
                    or not 0 <= box[0] < box[2] <= WIDTH or not 0 <= box[1] < box[3] <= HEIGHT):
                raise ValueError("Observation boxes use integer [x0,y0,x1,y1] image pixels.")
            selected.append((identity, update, source))
    return selected


def observe_selected(request, manifest, directory):
    """Encode each selected source frame once and associate same-label peers together."""
    selected = selected_observations(request, manifest)
    if not selected:
        return
    from .segmentation import segment
    groups, objects = {}, deepcopy(manifest["objects"])
    for identity, update, source in selected:
        key = (source["chunk"], update["frame"])
        if key not in groups:
            snapshot = read_json(source["trajectory"])["frames"][update["frame"]].get("objects", {})
            for peer, record in snapshot.items():
                objects.setdefault(peer, record)
            groups[key] = {"source": source, "updates": []}
        groups[key]["updates"].append((identity, update))
    images, targets, metadata = [], [], []
    folder = directory / "observations" / f"{request['chunk']:04d}_{uuid.uuid4().hex[:12]}"
    folder.mkdir(parents=True)
    for (chunk, frame), group in groups.items():
        source = group["source"]
        item = read_json(Path(source["godot_depth"]) / "manifest.json")["items"][frame]
        with np.load(Path(source["godot_depth"]) / item["data"]) as arrays:
            masks = object_masks(item, arrays, objects)
        if source.get("final_depth") and frame == source["frames"] - 1:
            ending = read_json(Path(source["final_depth"]) / "manifest.json")["items"][-1]
            with np.load(Path(source["final_depth"]) / ending["data"]) as arrays:
                final_masks = object_masks(ending, arrays, objects)
            for identity in masks:
                if not masks[identity].any():
                    masks[identity] = final_masks[identity]
        labels = {objects[identity]["label"] for identity, _ in group["updates"]}
        for identity in masks:
            if objects[identity]["label"] not in labels:
                masks[identity][:] = False
        for identity, update in group["updates"]:
            if update.get("box") is not None:
                x0, y0, x1, y1 = update["box"]
                masks[identity][:] = False
                masks[identity][y0:y1, x0:x1] = True
        path = source_image(source, frame, folder / f"{chunk}_{frame}.png")
        with Image.open(path) as image:
            if image.size != (WIDTH, HEIGHT):
                raise ValueError(f"Observed cutouts require {WIDTH}x{HEIGHT} source images.")
        images.append(path)
        targets.append(masks)
        metadata.append(item)
    matched = segment(images, targets, objects, folder / "sam3")
    for i, ((chunk, frame), group) in enumerate(groups.items()):
        for identity, update in group["updates"]:
            mask = matched[i].get(identity)
            result = {"instance_id": identity, "view": update["view"], "chunk": chunk, "frame": frame}
            if mask is None or not mask.any():
                manifest["update_report"].append({**result, "status": "unmatched",
                    "reason": "No unambiguous SAM association; inspect the source and revise the box/frame."})
                continue
            yy, xx = np.where(mask)
            with Image.open(images[i]) as image:
                rgba = np.dstack((np.asarray(image.convert("RGB")), mask.astype(np.uint8) * 255))
            name = hashlib.sha256(identity.encode()).hexdigest()[:16]
            path = folder / f"{name}_{update['view']}.png"
            box = [int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)]
            Image.fromarray(rgba).crop(tuple(box)).save(path)
            obj = manifest["objects"][identity]
            obj["views"][update["view"]] = {
                "path": str(path.relative_to(directory)), "sha256": fingerprint(path),
                "chunk": chunk, "frame": frame, "note": update["note"], "box": box,
                "association_box": update.get("box"), "pixels": len(xx),
                "camera_transform": metadata[i]["camera_transform"],
                "source_image": str(Path(images[i]).relative_to(directory)),
                "source_sha256": fingerprint(images[i]),
                "observed_appearance_version": obj.get("appearance_version", "0"),
                "appearance_version": obj.get("appearance_version", "0")}
            manifest["update_report"].append({**result, "status": "added"})


def inspect_request(request, directory):
    """Write candidate images and contact sheets for selecting observations."""
    from PIL import ImageDraw
    manifest = prepare_manifest({**request, "view_updates": {}, "appearance_updates": {}}, inspect_only=True)
    previous = request.get("previous")
    objects = deepcopy(manifest["objects"])
    for obj in objects.values():
        for image in obj["views"].values():
            image["path"] = str(Path(previous) / image["path"])
    directory = output_directory(directory, (item["path"] for item in manifest["source_evidence"]))
    # Show the latest observed source; older sources remain addressable by chunk/frame.
    source = manifest["history"][-1] if manifest["history"] else None
    candidates, sheets = [], []
    if source:
        native = read_json(Path(source["godot_depth"]) / "manifest.json")["items"]
        timeline = read_json(source["trajectory"])["frames"]
        for sample in source["samples"]:
            frame = sample["frame"]
            path = source_image(source, frame, directory / f"{source['chunk']}_{frame}.png")
            candidates.append({**sample, "chunk": source["chunk"], "path": path,
                "camera_transform": native[frame]["camera_transform"], "godot_depth": source["godot_depth"],
                "objects": timeline[frame].get("objects", {})})
        for offset in range(0, len(candidates), 12):
            board = Image.new("RGB", (832, 420), (128, 128, 128))
            draw = ImageDraw.Draw(board)
            for n, value in enumerate(candidates[offset:offset + 12]):
                x, y = n % 4 * 208, n // 4 * 140
                with Image.open(value["path"]) as image:
                    board.paste(image.convert("RGB").resize((208, 120)), (x, y))
                draw.text((x + 3, y + 122), f"chunk {value['chunk']} frame {value['frame']}", fill="white")
            path = directory / f"contact_{offset // 12}.png"
            board.save(path)
            sheets.append(str(path))
    return {"inspection": True, "stage": manifest["stage"], "chunk": manifest["chunk"], "objects": objects,
        "candidates": candidates, "contact_sheets": sheets, "history": manifest["history"],
        "guidance": "Inspect actual images and existing views. Choose front/back/side/top by object-relative "
                    "viewpoint; describe oblique/left/right views in note. Fill only missing slots. "
                    "For lasting changes, specify affected invalidate_views; keep only confirmed unchanged views. "
                    "Submit view_updates with chunk/frame/note and optional box. Missing views stay unknown."}


def generate(request, directory):
    manifest = prepare_manifest(request)
    directory = output_directory(directory, (item["path"] for item in manifest["source_evidence"]))
    try:
        if request.get("previous"):
            shutil.copytree(request["previous"], directory, dirs_exist_ok=True)
        observe_selected(request, manifest, directory)
        write_json(directory / "manifest.json", manifest)
        validate(directory)
    except Exception:
        shutil.rmtree(directory)
        raise
    return {"memory": str(directory), "update_report": manifest["update_report"]}


def validate(directory):
    directory = Path(directory).expanduser().resolve(strict=True)
    manifest = read_json(directory / "manifest.json")
    if manifest.get("version") != 3:
        raise ValueError("Memory must use the observed-view format.")
    stage_name(manifest["stage"])
    if type(manifest["chunk"]) is not int or manifest["chunk"] < 0:
        raise ValueError("Memory chunk must be a nonnegative integer.")
    retired = manifest["retired_ids"]
    if len(set(retired)) != len(retired) or set(retired) & manifest["objects"].keys():
        raise ValueError("Retired instance IDs must be unique and absent from the active registry.")
    for identity, obj in manifest["objects"].items():
        if obj["instance_id"] != identity or obj["kind"] not in {"static", "dynamic"}:
            raise ValueError("Memory object identity/kind mismatch.")
        views = obj.get("views")
        if not isinstance(views, dict) or set(views) - set(VIEWS):
            raise ValueError("Memory views must use at most front/back/side/top.")
        for view in views.values():
            path = directory / view["path"]
            source = directory / view["source_image"]
            if (not path.resolve().is_relative_to(directory.resolve())
                    or not source.resolve().is_relative_to(directory.resolve())
                    or not path.is_file() or not source.is_file()
                    or fingerprint(path) != view["sha256"]
                    or fingerprint(source) != view["source_sha256"]):
                raise ValueError(f"Missing or changed observed view: {identity}")
            if view["appearance_version"] != obj.get("appearance_version", "0"):
                raise ValueError("Observed view has a stale effective appearance version.")
            with Image.open(path) as image:
                if image.mode != "RGBA":
                    raise ValueError("Memory observations must retain RGBA masks.")
                image.verify()
    paths = verify_evidence(manifest["source_evidence"])
    chunks = []
    for source in manifest["history"]:
        chunks.append(source["chunk"])
        evidence_fields = ("trajectory", "godot_depth", "world_state", "image", "video", "final_depth")
        if any(source[key] not in paths for key in evidence_fields if key in source):
            raise ValueError("Missing evidence for a Memory history source.")
        frames = [item["frame"] for item in source["samples"]]
        if not frames or frames != sorted(set(frames)) or frames[0] != 0 or frames[-1] != source["frames"] - 1:
            raise ValueError("Memory history samples must be ordered and include the first and last frame.")
    if chunks != sorted(set(chunks)) or (chunks and chunks[-1] > manifest["chunk"]):
        raise ValueError("Memory history chunks must be unique, ordered and no later than the manifest chunk.")
    return manifest


def summarize(directory):
    manifest = validate(directory)
    objects = manifest["objects"]
    return {"version": manifest["version"], "stage": stage_name(manifest["stage"]), "chunk": manifest["chunk"],
            "objects": len(objects), "views": sum(len(obj["views"]) for obj in objects.values()),
            "history": len(manifest["history"]), "retired": len(manifest["retired_ids"])}
