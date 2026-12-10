"""Back-project sampled depth pixels and test world-space visibility."""
from pathlib import Path

import numpy as np


def target_points(directory, item):
    # Spatial sampling bounds the cost of coverage calculations.
    with np.load(Path(directory) / item["data"]) as data:
        z = data["depth"][8::16, 8::16]
        valid = data["valid"][8::16, 8::16] & np.isfinite(z) & (z > 0)
        yy, xx = np.mgrid[8:data["depth"].shape[0]:16, 8:data["depth"].shape[1]:16]
        intrinsic = data["intrinsic"]
    z = z[valid]
    # Image axes are right/down/forward; Godot camera axes are right/up/back.
    scale = 1 if item.get("orthographic") else z
    camera = np.column_stack(((xx[valid] + 0.5 - intrinsic[0, 2]) * scale / intrinsic[0, 0],
                              -(yy[valid] + 0.5 - intrinsic[1, 2]) * scale / intrinsic[1, 1], -z))
    transform = np.asarray(item["camera_transform"])
    return camera @ transform[:3] + transform[3]


def project(points, item, intrinsic, shape):
    """Return in-frame point indices, pixel coordinates and camera-Z depths."""
    transform = np.asarray(item["camera_transform"])
    camera = (points - transform[3]) @ np.linalg.inv(transform[:3])
    z = -camera[:, 2]
    front = np.flatnonzero(z > 0)
    scale = 1 if item.get("orthographic") else z[front]
    u = intrinsic[0, 0] * camera[front, 0] / scale + intrinsic[0, 2]
    v = -intrinsic[1, 1] * camera[front, 1] / scale + intrinsic[1, 2]
    inside = (u >= 0) & (u < shape[1]) & (v >= 0) & (v < shape[0])
    x, y = u[inside].astype(int), v[inside].astype(int)
    matched = front[inside]
    return matched, x, y, z[matched]


def visible(points, item, depth, valid, intrinsic):
    """Visibility mask for world points, including depth-tested occlusion."""
    result = np.zeros(len(points), dtype=bool)
    matched, x, y, expected = project(points, item, intrinsic, depth.shape)
    observed = depth[y, x]
    # Allow quantization and nearest-pixel differences while rejecting occluders.
    tolerance = np.maximum(0.02 * expected, 3 * item["far"] / 2097151)
    result[matched] = valid[y, x] & np.isfinite(observed) & (np.abs(observed - expected) <= tolerance)
    return result
