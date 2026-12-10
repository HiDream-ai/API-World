"""Genesis Stable Fluid grid with explicit project-owned field checkpoints.

DensityAdvection adapts Genesis' SFSolver advection (Apache-2.0; LICENSE.genesis).
The density read buffer is separate from the output grid.
Source: https://github.com/Genesis-Embodied-AI/genesis-world
"""
from importlib.metadata import version
import numpy as np
import quadrants as qd
import genesis as gs

from driver_support import Driver, density_surface, positive


@qd.data_oriented
class Jet:
    def __init__(self, center, radius, direction):
        self.center = tuple(center)
        self.radius = radius
        self.direction = tuple(direction)

    @qd.func
    def get_tan_dir(self, t):
        return qd.Vector(self.direction)

    @qd.func
    def get_factor(self, i, j, k, dx, t):
        offset = (qd.Vector([i, j, k]) + 0.5) * dx - qd.Vector(self.center)
        return qd.exp(-offset.dot(offset) / (2 * self.radius * self.radius))


@qd.data_oriented
class DensityAdvection:
    """Read a frozen density grid during transport; writes never affect neighbors."""
    def __init__(self, solver):
        self.solver = solver
        self.previous = qd.Vector.field(1, dtype=gs.qd_float, shape=solver.res)

    def __call__(self, f, t):
        self.previous.copy_from(self.solver.grid.q)
        self.advance(t)

    @qd.kernel
    def advance(self, t: qd.f32):
        for i, j, k in qd.ndrange(*self.solver.res):
            p = qd.Vector([i, j, k], dt=gs.qd_float) + 0.5
            p = self.solver.backtrace(self.solver.grid.v, p, self.solver.substep_dt)
            velocity = self.solver.trilerp(self.solver.grid.v, p)
            density = self.solver.trilerp_scalar(self.previous, p, 0)
            direction = self.solver.jets[0].get_tan_dir(t)
            factor = self.solver.jets[0].get_factor(i, j, k, self.solver.dx, t)
            velocity += direction * self.solver.inlet_s * factor * self.solver.substep_dt
            self.solver.grid.v_tmp[i, j, k] = velocity
            self.solver.grid.q[i, j, k][0] = qd.max(
                0.0, (1 - factor) * density + factor - self.solver.decay * self.solver.substep_dt)


def main():
    driver = Driver("genesis", "genesis-smoke", version("genesis-world"), "cuda")
    model = driver.model
    resolution = positive(model["resolution"], "resolution", integer=True)
    iterations = positive(model["pressure_iterations"], "pressure_iterations", integer=True)
    for key in ("decay", "inlet_strength", "jet_radius", "surface_threshold"):
        positive(model[key], key)
    center = np.asarray(model["jet_center"], dtype=float)
    direction = np.asarray(model["jet_direction"], dtype=float)
    if (center.shape != (3,) or direction.shape != (3,) or
            not np.isfinite(direction).all() or not np.isfinite(center).all() or
            np.any(center < 0) or np.any(center > 1) or np.linalg.norm(direction) == 0):
        raise ValueError("Jet needs a center in the unit grid and a nonzero finite direction.")
    gs.init(backend=gs.cuda, seed=0, logging_level="warning")
    scene = gs.Scene(show_viewer=False, sim_options=gs.options.SimOptions(dt=driver.dt),
        sf_options=gs.options.SFOptions(res=resolution, solver_iters=iterations,
            decay=model["decay"], inlet_s=model["inlet_strength"]))
    solver = scene.sim.sf_solver
    solver.set_jets([Jet(center, model["jet_radius"], direction / np.linalg.norm(direction))])
    scene.build()
    # Keep the upstream projection and velocity transport, with deterministic density reads.
    solver.advect_and_impulse = DensityAdvection(solver)
    # Upstream SF get_state/save_ckpt are empty. Persist all grid fields plus time.
    members = ("v", "v_tmp", "div", "p", "q")
    if driver.previous:
        with np.load(driver.previous, allow_pickle=False) as saved:
            for name in members:
                getattr(solver.grid, name).from_numpy(saved[name])
            solver.t = float(saved["time"])
    else:
        for name in members:
            getattr(solver.grid, name).fill(0)
    solver.reset_swap()  # Scratch is reset at each substep by the upstream solver.
    metrics = {}
    fields = {}
    for frame in range(driver.frames):
        if frame:
            for _ in range(driver.substeps):
                scene.step()
        fields = {name: getattr(solver.grid, name).to_numpy() for name in members}
        density = fields["q"][..., 0]
        surface = driver.output / f"{frame:04d}.vertices.bin"
        vertices = density_surface(density, model["surface_threshold"], surface)
        metrics = {"density_integral": float(density.mean()), "max_density": float(density.max()),
                   "velocity_max": float(np.linalg.norm(fields["v"], axis=-1).max()),
                   "surface_vertices": vertices, "surface_threshold": model["surface_threshold"]}
        driver.sample(frame, [{"id": "Smoke", "shape": "surface", "field": True, "dynamic": True,
            "vertices": driver.resource(surface), "label": "smoke",
            "appearance": "Smoke density envelope; no solid surface or collision response."}],
            {**fields, "time": np.array(solver.t)}, metrics,
            {"position": [1.8, 1.3, 2.2], "target": [.5, .5, .5]})
    checkpoint = driver.output / "checkpoint.npz"
    np.savez_compressed(checkpoint, **fields, time=np.array(solver.t))
    driver.finish(checkpoint, {**metrics, "units": "unit-domain grid / passive scalar density",
        "density_advection": "double buffered",
        "representation": "density threshold surface; native depth is envelope depth",
        "scope": "closed domain jet, no buoyancy/thermal combustion or rigid coupling"})


if __name__ == "__main__":
    main()
