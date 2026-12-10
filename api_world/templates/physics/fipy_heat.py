"""Implicit finite-volume conduction: rho*cp*dT/dt = div(k*grad T), in SI units."""
import os
os.environ["FIPY_SOLVERS"] = "scipy"

import fipy as fp
import numpy as np
from driver_support import Driver, box, positive


def main():
    driver = Driver("fipy", "fipy-heat", fp.__version__, "cpu")
    model = driver.model
    cells = [positive(n, "cells", integer=True) for n in model["cells"]]
    if len(cells) != 3:
        raise ValueError("cells must contain three grid dimensions.")
    dx = positive(model["spacing"], "spacing")
    rho = positive(model["density"], "density")
    cp = positive(model["heat_capacity"], "heat_capacity")
    conductivity = positive(model["conductivity"], "conductivity")
    initial = positive(model["initial_temperature"], "initial_temperature (K)")
    boundary = model["boundary_temperature"]
    if boundary is not None:
        positive(boundary, "boundary_temperature (K)")
    mesh = fp.Grid3D(nx=cells[0], ny=cells[1], nz=cells[2], dx=dx, dy=dx, dz=dx)
    temperature = fp.CellVariable(mesh=mesh, value=initial, hasOld=True)
    if driver.previous:
        with np.load(driver.previous, allow_pickle=False) as saved:
            temperature.setValue(saved["temperature"])
    elif "cosine_amplitude" in model:
        # Analytic insulated-domain diffusion benchmark.
        temperature.setValue(initial + model["cosine_amplitude"] * np.cos(
            np.pi * np.asarray(mesh.cellCenters[0]) / (cells[0] * dx)))
    if boundary is not None:
        temperature.constrain(boundary, mesh.facesLeft)
    equation = fp.TransientTerm(coeff=rho * cp) == fp.DiffusionTerm(coeff=conductivity)
    solver = fp.LinearLUSolver(tolerance=1e-12)
    size = np.array(cells) * dx
    camera = {"position": (size * [1.2, 3, 6]).tolist(), "target": (size / 2).tolist()}
    energy_initial = float(np.sum(temperature.value) * rho * cp * dx ** 3)
    boundary_energy = 0.0
    metrics = {}
    for frame in range(driver.frames):
        if frame:
            for _ in range(driver.substeps):
                temperature.updateOld()
                equation.solve(var=temperature, dt=driver.dt, solver=solver)
                if boundary is not None:
                    left = np.asarray(temperature.value).reshape(cells[2], cells[1], cells[0])[:, :, 0]
                    boundary_energy += float(np.sum(2 * conductivity * dx * (boundary - left)) * driver.dt)
        values = np.asarray(temperature.value).copy()
        energy = float(np.sum(values) * rho * cp * dx ** 3)
        metrics = {"temperature_min_K": float(values.min()), "temperature_max_K": float(values.max()),
                   "temperature_mean_K": float(values.mean()), "energy_J": energy,
                   "boundary_energy_J": boundary_energy,
                   "energy_balance_error_J": energy - energy_initial - boundary_energy}
        appearance = f"Fixed metal solid; mean temperature {values.mean():.3f} K."
        driver.sample(frame, [box("Solid", size, size / 2, appearance=appearance,
                                  appearance_version=str(driver.start_step + frame * driver.substeps))],
                      {"temperature": values}, metrics, camera)
    checkpoint = driver.output / "checkpoint.npz"
    np.savez_compressed(checkpoint, temperature=temperature.value)
    driver.finish(checkpoint, {**metrics, "units": "m, kg, s, K, W",
                              "discretization": "cell-centered finite volume, backward Euler",
                              "scope": "fixed solid; no thermoelasticity, phase change or fluid flow"})


if __name__ == "__main__":
    main()
