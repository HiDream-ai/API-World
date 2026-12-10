"""Copied into each world: cache paths, model identity and exact 24 fps sampling."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def positive(value, name, integer=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or
            not math.isfinite(value) or value <= 0 or (integer and type(value) is not int)):
        raise ValueError(f"{name} must be a positive {'integer' if integer else 'number'}.")
    return value


class Driver:
    def __init__(self, backend, profile, version, device, dependencies=()):
        parser = argparse.ArgumentParser()
        parser.add_argument("--request", required=True)
        parser.add_argument("--output", required=True)
        args = parser.parse_args()
        self.request = read(args.request)
        self.project = Path(self.request["project"]).resolve()
        self.output = Path(args.output).resolve()
        self.backend, self.profile = backend, profile
        self.version, self.device = version, device
        config = self.request["action"]["simulation"]
        if config["backend"] != backend or config.get("profile") != profile:
            raise ValueError("Driver does not implement the selected profile.")
        self.model = read(self.project / "model.json")
        self.model_hash = digest(self.project / "model.json")
        self.adapter_hash = hashlib.sha256(
            (digest(self.project / "simulate.py") + digest(Path(__file__)) +
             "".join(digest(self.project / name) for name in dependencies)).encode()).hexdigest()
        self.frames = self.request["frames"]
        self.substeps = positive(self.model["substeps"], "substeps", integer=True)
        self.dt = 1 / (24 * self.substeps)
        self.start_step = 0
        self.previous = None
        state = self.request["state"]
        if state:
            meta = state.get("custom", {}).get("physics", {})
            if (meta.get("backend") != backend or meta.get("profile") != profile or
                    meta.get("model_sha256") != self.model_hash or meta.get("version") != version or
                    meta.get("adapter_sha256") != self.adapter_hash):
                raise ValueError("Checkpoint model, solver version or profile changed; explicit migration required.")
            self.previous = self.resolve(meta["checkpoint"])
            if digest(self.previous) != meta["checkpoint_sha256"]:
                raise ValueError("Checkpoint hash mismatch.")
            step = meta["step"]
            # Godot's JSON round-trip represents integral values as floats.
            if (isinstance(step, bool) or not isinstance(step, (int, float)) or
                    not math.isfinite(step) or step < 0 or step != int(step)):
                raise ValueError("Checkpoint step must be a nonnegative integer.")
            self.start_step = int(step)
        self.timeline = []

    def resource(self, path):
        return "res://" + Path(path).resolve().relative_to(self.project).as_posix()

    def resolve(self, resource):
        if not resource.startswith("res://"):
            raise ValueError("Expected a project-relative resource.")
        path = (self.project / resource[6:]).resolve(strict=True)
        if not path.is_relative_to(self.project):
            raise ValueError("Resource must stay inside the project.")
        return path

    def sample(self, frame, objects, fields=None, metrics=None, camera=None):
        step = self.start_step + frame * self.substeps
        snapshot = {"objects": objects, "metrics": metrics or {}, "elapsed": step * self.dt,
                    "camera": camera or {"position": [2, 1.5, 2], "target": [0, 0.5, 0]}}
        if fields is not None:
            path = self.output / f"{frame:04d}.npz"
            for name, value in fields.items():
                if not np.isfinite(value).all():
                    raise ValueError(f"Non-finite solver field: {name}")
            np.savez_compressed(path, **fields)
            snapshot["fields"] = self.resource(path)
        path = self.output / f"{frame:04d}.json"
        write(path, snapshot)
        self.timeline.append({"frame": frame, "time": frame / 24, "nodes": {},
                              "custom": {"snapshot": self.resource(path), "elapsed": step * self.dt}})

    def finish(self, checkpoint, metrics):
        meta = {"backend": self.backend, "profile": self.profile, "version": self.version,
                "adapter_sha256": self.adapter_hash,
                "model_sha256": self.model_hash, "step": self.start_step + (self.frames - 1) * self.substeps,
                "checkpoint": self.resource(checkpoint), "checkpoint_sha256": digest(checkpoint)}
        self.timeline[-1]["custom"]["physics"] = meta
        write(self.output / "trajectory.json", {"fps": 24, "frames": self.timeline})
        write(self.output / "solver_report.json", {
            "backend": self.backend, "profile": self.profile, "version": self.version,
            "device": self.device, "model_sha256": self.model_hash, "dt": self.dt,
            "adapter_sha256": self.adapter_hash,
            "coordinates": "Godot right-handed Y-up", "frames": self.frames,
            "start_step": self.start_step, "end_step": meta["step"], "metrics": metrics})


def box(identity, size, position, label="box", dynamic=False, **values):
    return {"id": identity, "shape": "box", "size": list(size), "position": list(position),
            "label": label, "dynamic": dynamic, **values}


def density_surface(density, threshold, path, size=None):
    """Boundary triangles of occupied cells; retains the full density in the NPZ."""
    occupied = np.asarray(density) >= threshold
    shape = np.array(occupied.shape)
    triangles = []
    # Counterclockwise outward faces; reverse below for Godot's clockwise convention.
    corners = [
        [[0,0,0],[0,0,1],[0,1,1],[0,1,0]], [[1,0,0],[1,1,0],[1,1,1],[1,0,1]],
        [[0,0,0],[1,0,0],[1,0,1],[0,0,1]], [[0,1,0],[0,1,1],[1,1,1],[1,1,0]],
        [[0,0,0],[0,1,0],[1,1,0],[1,0,0]], [[0,0,1],[1,0,1],[1,1,1],[0,1,1]],
    ]
    padded = np.pad(occupied, 1)
    for face, (axis, side) in enumerate((a, s) for a in range(3) for s in (-1, 1)):
        slices = [slice(1, n + 1) for n in shape]
        slices[axis] = slice(1 + side, int(shape[axis]) + 1 + side)
        indices = np.argwhere(occupied & ~padded[tuple(slices)])
        if len(indices):
            vertices = (indices[:, None, :] + np.array(corners[face])[None, :, :]) / shape
            triangles.append(vertices[:, [0, 2, 1, 0, 3, 2], :].reshape(-1, 3))
    mesh = np.concatenate(triangles) if triangles else np.empty((0, 3))
    if size is not None:
        mesh *= np.asarray(size)
    mesh = mesh.astype("<f4")
    mesh.tofile(path)
    return len(mesh)


def density_markers(density, threshold, path, size):
    """Sparse cell-centred octahedra for an optically thin semantic gas proxy."""
    occupied = np.asarray(density) >= threshold
    spacing = np.asarray(size) / np.array(occupied.shape)
    centers = (np.argwhere(occupied) + .5) * spacing
    points = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0],
                       [0, -1, 0], [0, 0, 1], [0, 0, -1]])
    # Outward counterclockwise faces, reversed for Godot below.
    faces = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4],
                      [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])
    offsets = points[faces[:, ::-1]].reshape(-1, 3) * (.22 * spacing)
    mesh = (centers[:, None, :] + offsets).reshape(-1, 3).astype("<f4")
    mesh.tofile(path)
    return len(mesh)
