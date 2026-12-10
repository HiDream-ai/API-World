"""Retrieve accepted historical frames by native Godot surface overlap."""
from pathlib import Path

import numpy as np

from .common import read_json
from .memory import sample_frames, state_events, appearance_version, movement
from .surfaces import samples, surface_visible

MAX_HISTORY_IMAGES = 4
MIN_NEW_COVERAGE_RATIO = 0.30


def select_history(history, objects, native_directory, trajectory, excluded=()):
    """Keep the best view, then require 30% new coverage of the coverable timeline."""
    native_directory = Path(native_directory)
    native = read_json(native_directory / "manifest.json")
    snapshots = trajectory["frames"]
    moved, motion_events = movement(trajectory, native)
    indices = sample_frames(len(snapshots), [*motion_events, *state_events(trajectory)])
    targets = []
    for frame in indices:
        item = native["items"][frame]
        sample = samples(native_directory, item)
        owners = {(s["surface_id"], s["geometry_version"]): s["instance_id"]
                  for s in item.get("instances", {}).values()}
        groups, versions = {}, {}
        for key, selected in sample.get("groups", {}).items():
            identity = owners[key]
            obj = objects.get(identity, {})
            record = snapshots[frame].get("objects", {}).get(identity, {})
            if obj.get("kind") == "static" and identity not in moved and record.get("visible", False):
                groups[key] = selected
                versions[identity] = appearance_version(record, obj)
        sample["groups"] = groups
        targets.append({"frame": frame, "sample": sample, "owners": owners, "versions": versions})
    excluded = {(item["chunk"], item["frame"]) for item in excluded}
    candidates = []
    for source in history:
        directory = Path(source["godot_depth"])
        items = read_json(directory / "manifest.json")["items"]
        for record in source["samples"]:
            frame = record["frame"]
            if (source["chunk"], frame) in excluded:
                continue
            item = items[frame]
            with np.load(directory / item["data"]) as arrays:
                matches, identities, target_frames = [], set(), []
                for target in targets:
                    sample = target["sample"]
                    filtered = {**sample, "groups": {key: selected for key, selected in sample["groups"].items()
                        if record["appearance_versions"].get(target["owners"][key]) ==
                           target["versions"][target["owners"][key]]}}
                    hit = (surface_visible(filtered, item, arrays) if filtered["groups"] else
                           np.zeros(len(sample["points"]), bool))
                    matches.append(hit)
                    if hit.any():
                        target_frames.append(target["frame"])
                        identities.update(target["owners"][key] for key, selected in filtered["groups"].items()
                                          if hit[selected].any())
            if identities:
                candidates.append({"source": source, "frame": frame, "matches": matches,
                                   "matched_instances": sorted(identities), "target_frames": target_frames})
    covered = [np.zeros(len(target["sample"]["points"]), bool) for target in targets]
    # Fix the denominator before selection. Unreachable targets do not dilute useful
    # coverage, and a shrinking remainder must not admit tiny marginal gains.
    reachable = [np.zeros_like(seen) for seen in covered]
    for candidate in candidates:
        for available, hit in zip(reachable, candidate["matches"]):
            available |= hit
    coverable_samples = sum(int(available.sum()) for available in reachable)
    selected = []
    while candidates and len(selected) < MAX_HISTORY_IMAGES:
        def score(candidate):
            gain = sum(int((hit & ~seen).sum()) for hit, seen in zip(candidate["matches"], covered))
            return gain, candidate["source"]["chunk"], candidate["frame"]
        best_index = max(range(len(candidates)), key=lambda i: score(candidates[i]))
        best = candidates[best_index]
        gain = score(best)[0]
        if not gain:
            break
        new_coverage_ratio = gain / coverable_samples
        if selected and new_coverage_ratio < MIN_NEW_COVERAGE_RATIO:
            break
        candidates.pop(best_index)
        for seen, hit in zip(covered, best.pop("matches")):
            seen |= hit
        selected.append({**best, "new_samples": gain, "new_coverage_ratio": new_coverage_ratio,
                         "coverable_samples": coverable_samples, "selection_rank": len(selected) + 1})
    return sorted(selected, key=lambda item: (item["source"]["chunk"], item["frame"]))
