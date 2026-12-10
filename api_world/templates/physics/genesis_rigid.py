"""Rigid-contact adapter using Genesis' full native checkpoint for continuation."""
from importlib.metadata import version
import numpy as np
from scipy.spatial.transform import Rotation
import genesis as gs

from driver_support import Driver, box, positive


def main():
    driver = Driver("genesis", "genesis-rigid", version("genesis-world"), "cuda")
    model = driver.model
    size = np.array([positive(v, "size") for v in model["size"]])
    position = np.array(model["position"], dtype=float)
    if size.shape != (3,) or position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError("size and position must be finite 3-vectors.")
    positive(model["gravity"], "gravity")
    positive(model["density"], "density")
    positive(model["friction"], "friction")
    contact_substeps = positive(model["contact_substeps"], "contact_substeps", integer=True)
    gs.init(backend=gs.cuda, seed=0, logging_level="warning")
    if driver.previous:
        scene = gs.Scene.load_checkpoint(driver.previous, show_viewer=False)
    else:
        scene = gs.Scene(show_viewer=False,
            sim_options=gs.options.SimOptions(dt=driver.dt, substeps=contact_substeps,
                                             gravity=(0, 0, -model["gravity"])),
            rigid_options=gs.options.RigidOptions(constraint_timeconst=None, iterations=50, tolerance=1e-8))
        material = gs.materials.Rigid(rho=model["density"], friction=model["friction"])
        scene.add_entity(gs.morphs.Plane(), material=material, name="Floor")
        scene.add_entity(gs.morphs.Box(size=tuple(size[[0, 2, 1]]),
            pos=tuple(position[[0, 2, 1]] * [1, -1, 1])), material=material, name="Falling")
        scene.build()
    falling = scene.get_entity("Falling")
    # Proper rotation from Genesis Z-up to Godot Y-up.
    axes = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    min_height = float("inf")
    max_energy = 0.0
    mass = float(np.asarray(falling.get_mass().cpu()).sum())
    for frame in range(driver.frames):
        if frame:
            for _ in range(driver.substeps):
                scene.step()
        state = scene.rigid_solver.get_state()
        position = axes @ falling.get_pos().cpu().numpy().reshape(3)
        quat = falling.get_quat().cpu().numpy().reshape(4)
        rotation = axes @ Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix() @ axes.T
        velocity = axes @ falling.get_vel().cpu().numpy().reshape(3)
        bottom = float(position[1] - np.abs(rotation[1]) @ (size / 2))
        energy = float(mass * (model["gravity"] * position[1] + .5 * velocity @ velocity))
        min_height = min(min_height, bottom)
        max_energy = max(max_energy, energy)
        driver.sample(frame, [
            box("Floor", [3, .1, 3], [0, -.05, 0], label="floor"),
            box("Falling", size, position, dynamic=True,
                quaternion=Rotation.from_matrix(rotation).as_quat().tolist())],
            {key: getattr(state, key).cpu().numpy() for key in ("qpos", "dofs_vel", "dofs_acc")},
            {"bottom_m": bottom, "translational_energy_J": energy})
    checkpoint = driver.output / "checkpoint.gstraj"
    scene.save_checkpoint(checkpoint)
    driver.finish(checkpoint, {"minimum_bottom_m": min_height,
                              "maximum_translational_energy_J": max_energy, "mass_kg": mass,
                              "contact_dt": driver.dt / contact_substeps})


if __name__ == "__main__":
    main()
