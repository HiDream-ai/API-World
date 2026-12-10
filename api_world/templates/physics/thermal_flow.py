"""Closed-cavity transport: FiPy finite volumes and a staggered MAC projection.

Lengths are metres, time seconds, temperature kelvin. Pressure is kinematic
pressure (m²/s²). Walls have zero normal velocity and free-slip tangential flow.
"""
import numpy as np
import fipy as fp
from scipy.ndimage import laplace, map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from driver_support import positive


def nonnegative(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return value


def geometry(model):
    shape = tuple(positive(n, "cells", integer=True) for n in model["cells"])
    if len(shape) != 3 or min(shape) < 2:
        raise ValueError("cells must contain three dimensions, each at least 2.")
    return shape, positive(model["spacing"], "spacing")


def slices(axis, left, right):
    result = [slice(None)] * 3
    result[axis] = slice(left, right)
    return tuple(result)


def face_average(value, axis):
    shape = list(value.shape)
    shape[axis] += 1
    result = np.zeros(shape)
    result[slices(axis, 1, -1)] = .5 * (value[slices(axis, None, -1)] + value[slices(axis, 1, None)])
    result[slices(axis, 0, 1)] = value[slices(axis, 0, 1)]
    result[slices(axis, -1, None)] = value[slices(axis, -1, None)]
    return result


class Flow:
    """Semi-Lagrangian momentum, viscous diffusion and variable-mobility projection."""
    def __init__(self, shape, dx, viscosity):
        self.shape, self.dx = shape, dx
        self.viscosity = nonnegative(viscosity, "kinematic_viscosity")
        self.velocity = []
        self.locations = []
        self.offsets = []
        self.edges = []
        indices = np.arange(np.prod(shape)).reshape(shape, order="F")
        for axis in range(3):
            extent = list(shape)
            extent[axis] += 1
            offset = np.full(3, .5)
            offset[axis] = 0
            self.offsets.append(offset)
            self.velocity.append(np.zeros(extent))
            location = (np.indices(extent).astype(float) + offset[:, None, None, None]) * dx
            self.locations.append(location)
            self.edges.append((indices[slices(axis, None, -1)].ravel(order="F"),
                               indices[slices(axis, 1, None)].ravel(order="F")))
        self.pressure = np.zeros(shape)
        self._weights = None
        self._factor = None

    def divergence(self):
        return sum(np.diff(v, axis=axis) / self.dx for axis, v in enumerate(self.velocity))

    def cell_velocity(self):
        return np.stack([.5 * (v[slices(a, None, -1)] + v[slices(a, 1, None)])
                         for a, v in enumerate(self.velocity)], axis=-1)

    def fields(self):
        return {**{f"velocity_{a}": v for a, v in enumerate(self.velocity)}, "pressure": self.pressure}

    def restore(self, saved):
        for axis in range(3):
            self.velocity[axis][:] = saved[f"velocity_{axis}"]
        self.pressure[:] = saved["pressure"]

    def step(self, force, dt, drag=None):
        if dt * self.viscosity / self.dx ** 2 > 1 / 6:
            raise ValueError("Viscous timestep exceeds stability limit; increase substeps.")
        if not np.any(force) and not any(np.any(v) for v in self.velocity):
            return
        old = [v.copy() for v in self.velocity]
        mobility = []
        for axis, location in enumerate(self.locations):
            advector = np.stack([map_coordinates(v, location / self.dx - self.offsets[a][:, None, None, None],
                                                 order=1, mode="nearest", prefilter=False)
                                 for a, v in enumerate(old)])
            back = (location - dt * advector) / self.dx - self.offsets[axis][:, None, None, None]
            value = map_coordinates(old[axis], back, order=1, mode="nearest", prefilter=False)
            value += dt * self.viscosity / self.dx ** 2 * laplace(old[axis], mode="nearest")
            value += dt * face_average(force[..., axis], axis)
            coefficient = np.ones_like(value) if drag is None else 1 / (1 + dt * face_average(drag, axis))
            value *= coefficient
            value[slices(axis, 0, 1)] = 0
            value[slices(axis, -1, None)] = 0
            self.velocity[axis] = value
            mobility.append(coefficient)
        weights = np.concatenate([a[slices(axis, 1, -1)].ravel(order="F") / self.dx ** 2
                                  for axis, a in enumerate(mobility)])
        if self._weights is None or not np.array_equal(self._weights, weights):
            left = np.concatenate([e[0] for e in self.edges])
            right = np.concatenate([e[1] for e in self.edges])
            rows = np.concatenate([left, left, right, right])
            cols = np.concatenate([left, right, left, right])
            values = np.concatenate([weights, -weights, -weights, weights])
            n = int(np.prod(self.shape))
            matrix = coo_matrix((values, (rows, cols)), shape=(n, n)).tocsc()
            # The closed-domain pressure has one arbitrary constant; pin cell zero.
            self._factor = splu(matrix[1:, 1:])
            self._weights = weights.copy()
        rhs = -self.divergence().ravel(order="F") / dt
        pressure = np.zeros_like(rhs)
        pressure[1:] = self._factor.solve(rhs[1:])
        self.pressure = pressure.reshape(self.shape, order="F")
        self.pressure -= self.pressure.mean()
        for axis, a in enumerate(mobility):
            self.velocity[axis][slices(axis, 1, -1)] -= (
                dt * a[slices(axis, 1, -1)] * np.diff(self.pressure, axis=axis) / self.dx)
        if np.max(np.abs(self.divergence())) > 1e-7:
            raise ValueError("Pressure projection did not converge to a divergence-free flux.")


class Transport:
    """Conservative implicit upwind/diffusion equations on FiPy cell volumes."""
    def __init__(self, shape, dx):
        self.shape, self.dx = shape, dx
        self.mesh = fp.Grid3D(nx=shape[0], ny=shape[1], nz=shape[2], dx=dx, dy=dx, dz=dx)
        self.face_velocity = fp.FaceVariable(mesh=self.mesh, rank=1, value=(0., 0., 0.))
        self.solver = fp.LinearLUSolver(tolerance=1e-12)
        self.variables = {}
        centers = np.asarray(self.mesh.faceCenters)
        normals = np.asarray(self.mesh.faceNormals)
        self.face_indices = []
        for axis in range(3):
            mask = np.abs(normals[axis]) > .5
            indices = np.floor(centers[:, mask] / dx).astype(int)
            indices[axis] = np.rint(centers[axis, mask] / dx).astype(int)
            for other in range(3):
                indices[other] = np.clip(indices[other], 0, shape[other] if other == axis else shape[other] - 1)
            self.face_indices.append((mask, tuple(indices)))

    def set_flow(self, flow):
        values = np.zeros((3, self.mesh.numberOfFaces))
        for axis, (mask, indices) in enumerate(self.face_indices):
            values[axis, mask] = flow.velocity[axis][indices]
        self.face_velocity.setValue(values)

    def advance(self, name, value, dt, diffusivity=0.):
        if name not in self.variables:
            variable = fp.CellVariable(mesh=self.mesh, value=0., hasOld=True)
            equation = fp.TransientTerm() + fp.UpwindConvectionTerm(coeff=self.face_velocity)
            if diffusivity:
                equation = equation == fp.DiffusionTerm(coeff=diffusivity)
            self.variables[name] = (variable, equation)
        variable, equation = self.variables[name]
        variable.setValue(np.asarray(value).ravel(order="F"))
        variable.updateOld()
        equation.solve(var=variable, dt=dt, solver=self.solver)
        return np.asarray(variable.value).reshape(self.shape, order="F").copy()


def heat_divergence(temperature, conductivity, dx, boundary):
    result = np.zeros_like(temperature)
    for axis in range(3):
        left, right = slices(axis, None, -1), slices(axis, 1, None)
        kface = 2 * conductivity[left] * conductivity[right] / (conductivity[left] + conductivity[right])
        flux = kface * (temperature[right] - temperature[left]) / dx ** 2
        result[left] += flux
        result[right] -= flux
    if boundary is not None:
        result[0] += 2 * conductivity[0] * (boundary - temperature[0]) / dx ** 2
    return result


def camera(size):
    size = np.asarray(size)
    return {"position": (size * [1.7, 1.5, 2.2]).tolist(), "target": (size / 2).tolist()}
