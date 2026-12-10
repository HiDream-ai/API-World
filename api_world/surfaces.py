"""Match sampled mesh surfaces in instance-local coordinates across motion."""
from pathlib import Path

import numpy as np

from .history import project, target_points, visible


def samples(directory, item):
    points = target_points(directory, item)
    if "instances" not in item:
        return {"points": points}
    with np.load(Path(directory) / item["data"]) as data:
        z = data["depth"][8::16, 8::16]
        mask = data["valid"][8::16, 8::16] & np.isfinite(z) & (z > 0)
        ids = data["instance"][8::16, 8::16][mask]
        normals = data["normal"][8::16, 8::16][mask]
    local = np.zeros_like(points)
    local_normals = np.zeros_like(normals)
    groups = {}
    for code, instance in item["instances"].items():
        selected = np.flatnonzero(ids == int(code))
        if not len(selected):
            continue
        groups[(instance["surface_id"], instance["geometry_version"])] = selected
        transform = np.asarray(instance["transform"])
        local[selected] = (points[selected] - transform[3]) @ np.linalg.inv(transform[:3])
        local_normals[selected] = normals[selected] @ transform[:3].T
    return {"points": points, "local": local, "normals": local_normals,
            "groups": groups}


def surface_visible(sample, item, data):
    if "groups" not in sample or "instances" not in item:
        return visible(sample["points"], item, data["depth"], data["valid"], data["intrinsic"])
    result = np.zeros(len(sample["points"]), dtype=bool)
    camera_transform = np.asarray(item["camera_transform"])
    intrinsic, depth = data["intrinsic"], data["depth"]
    destinations = {(instance["surface_id"], instance["geometry_version"]): (code, instance)
                    for code, instance in item["instances"].items()}
    for key, selected in sample["groups"].items():
        destination = destinations.get(key)
        if destination is None:
            continue
        code, instance = destination
        transform = np.asarray(instance["transform"])
        points = sample["local"][selected] @ transform[:3] + transform[3]
        matched, x, y, z = project(points, item, intrinsic, depth.shape)
        normals = sample["normals"][selected[matched]] @ np.linalg.inv(transform[:3]).T
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        observed = data["normal"][y, x]
        observed = observed / np.maximum(np.linalg.norm(observed, axis=1, keepdims=True), 1e-12)
        tolerance = np.maximum(0.02 * z, 3 * item["far"] / 2097151)
        toward_camera = camera_transform[2] if item.get("orthographic") else camera_transform[3] - points[matched]
        result[selected[matched]] = (data["valid"][y, x] & (data["instance"][y, x] == int(code)) &
            (np.abs(depth[y, x] - z) <= tolerance) & ((normals * observed).sum(axis=1) >= 0.9) &
            ((normals * toward_camera).sum(axis=1) > 0))
    return result
