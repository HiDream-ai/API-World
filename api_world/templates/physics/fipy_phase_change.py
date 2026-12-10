"""Conservative solid/liquid enthalpy with Darcy damping and buoyant liquid flow."""
import os
os.environ["FIPY_SOLVERS"] = "scipy"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import fipy as fp
import scipy

from driver_support import Driver, density_surface, positive
from thermal_flow import Flow, Transport, camera, geometry, heat_divergence, nonnegative


class Material:
    def __init__(self, model):
        self.rho = positive(model["density"], "density")
        self.cs = positive(model["solid_heat_capacity"], "solid_heat_capacity")
        self.cl = positive(model["liquid_heat_capacity"], "liquid_heat_capacity")
        self.latent = positive(model["latent_heat"], "latent_heat")
        self.width = positive(model["melting_interval"], "melting_interval")
        self.tm = positive(model["melting_temperature"], "melting_temperature")
        self.ts, self.tl = self.tm - self.width / 2, self.tm + self.width / 2
        if self.ts <= 0:
            raise ValueError("Melting interval must stay above absolute zero.")
        self.cm = (self.cs + self.cl) / 2
        self.mushy_capacity = self.cm + self.latent / self.width
        self.hl = self.mushy_capacity * self.width
        self.ks = positive(model["solid_conductivity"], "solid_conductivity")
        self.kl = positive(model["liquid_conductivity"], "liquid_conductivity")

    def fraction(self, temperature):
        return np.clip((temperature - self.ts) / self.width, 0., 1.)

    def enthalpy(self, temperature):
        return np.where(temperature < self.ts, self.cs * (temperature - self.ts),
            np.where(temperature <= self.tl, self.mushy_capacity * (temperature - self.ts),
                     self.hl + self.cl * (temperature - self.tl)))

    def capacity(self, temperature):
        return np.where(temperature < self.ts, self.cs,
                        np.where(temperature <= self.tl, self.mushy_capacity, self.cl))

    def temperature(self, enthalpy):
        return np.where(enthalpy < 0, self.ts + enthalpy / self.cs,
            np.where(enthalpy <= self.hl, self.ts + enthalpy / self.mushy_capacity,
                     self.tl + (enthalpy - self.hl) / self.cl))

    def conductivity(self, temperature):
        fraction = self.fraction(temperature)
        return self.ks * (1 - fraction) + self.kl * fraction


class Heat:
    def __init__(self, transport, material, boundary):
        self.transport, self.material, self.boundary = transport, material, boundary
        # Solve temperature relative to Tm to avoid cancellation of large Kelvin terms.
        self.temperature = fp.CellVariable(mesh=transport.mesh, value=0.)
        self.capacity = fp.CellVariable(mesh=transport.mesh, value=1.)
        self.conductivity = fp.CellVariable(mesh=transport.mesh, value=material.ks)
        self.source = fp.CellVariable(mesh=transport.mesh, value=0.)
        if boundary is not None:
            positive(boundary, "boundary_temperature")
            self.temperature.constrain(boundary - material.tm, transport.mesh.facesLeft)
        self.equation = (fp.ImplicitSourceTerm(coeff=self.capacity)
                         == fp.DiffusionTerm(coeff=self.conductivity.harmonicFaceValue) + self.source)

    def solve(self, enthalpy, dt):
        material = self.material
        current = material.temperature(enthalpy)
        if current.min() <= 0:
            raise ValueError("Heat input produced a nonpositive absolute temperature.")
        scale = max(1., material.rho * material.latent / dt)

        def residual(value):
            return (material.rho * (material.enthalpy(value) - enthalpy) / dt -
                    heat_divergence(value, material.conductivity(value), self.transport.dx, self.boundary))

        for _ in range(100):
            norm = float(np.abs(residual(current)).max())
            if norm <= 1e-10 * scale:
                return current
            capacity = material.capacity(current)
            self.temperature.setValue((current - material.tm).ravel(order="F"))
            self.capacity.setValue((material.rho * capacity / dt).ravel(order="F"))
            self.conductivity.setValue(material.conductivity(current).ravel(order="F"))
            self.source.setValue((material.rho / dt * (
                enthalpy - material.enthalpy(current) + capacity * (current - material.tm))).ravel(order="F"))
            self.equation.solve(var=self.temperature, solver=self.transport.solver)
            proposed = np.asarray(self.temperature.value).reshape(self.transport.shape, order="F") + material.tm
            direction = proposed - current
            for backtrack in range(24):
                candidate = current + 0.5 ** backtrack * direction
                if candidate.min() > 0 and np.abs(residual(candidate)).max() < norm:
                    current = candidate
                    break
            else:
                raise ValueError(f"Enthalpy solve stalled (residual {norm:.6g}, target {1e-10 * scale:.6g}); "
                                 "increase substeps or the resolved melting interval.")
        raise ValueError("Enthalpy solve did not converge.")


def main():
    driver = Driver("fipy", "fipy-phase-change", f"{fp.__version__}/scipy-{scipy.__version__}",
                    "cpu", dependencies=("thermal_flow.py",))
    model = driver.model
    shape, dx = geometry(model)
    size, volume = np.array(shape) * dx, dx ** 3
    material = Material(model)
    initial = positive(model["initial_temperature"], "initial_temperature")
    gravity = nonnegative(model["gravity"], "gravity")
    beta = nonnegative(model["thermal_expansion"], "thermal_expansion")
    mushy = positive(model["mushy_drag"], "mushy_drag")
    regularization = positive(model["porosity_regularization"], "porosity_regularization")
    source = float(model["volumetric_heat"])
    if not np.isfinite(source):
        raise ValueError("volumetric_heat must be finite (W/m³).")
    boundary = model["boundary_temperature"]
    flow = Flow(shape, dx, model["kinematic_viscosity"])
    transport = Transport(shape, dx)
    heat = Heat(transport, material, boundary)
    if driver.previous:
        with np.load(driver.previous, allow_pickle=False) as saved:
            enthalpy, budget = saved["enthalpy"].copy(), saved["budget"].copy()
            flow.restore(saved)
    else:
        enthalpy = material.enthalpy(np.full(shape, initial))
        # Initial total energy, cumulative boundary energy, cumulative body source.
        budget = np.array([enthalpy.sum() * material.rho * volume, 0., 0.])
    fields, metrics = {}, {}
    for frame in range(driver.frames):
        if frame:
            for _ in range(driver.substeps):
                temperature = material.temperature(enthalpy)
                fraction = material.fraction(temperature)
                force = np.zeros((*shape, 3))
                force[..., 1] = gravity * beta * (temperature - material.tm) * fraction
                drag = mushy * (1 - fraction) ** 2 / (fraction ** 3 + regularization)
                flow.step(force, driver.dt, drag=drag)
                transport.set_flow(flow)
                advected = transport.advance("enthalpy", enthalpy, driver.dt) + source * driver.dt / material.rho
                temperature = heat.solve(advected, driver.dt)
                enthalpy = material.enthalpy(temperature)
                if boundary is not None:
                    budget[1] += float(np.sum(2 * material.conductivity(temperature)[0] * dx *
                                             (boundary - temperature[0])) * driver.dt)
                budget[2] += source * np.prod(shape) * volume * driver.dt
        temperature = material.temperature(enthalpy)
        fraction = material.fraction(temperature)
        velocity = flow.cell_velocity()
        mass = material.rho * np.prod(shape) * volume
        liquid_mass = float(fraction.sum() * material.rho * volume)
        metrics = {"liquid_mass_kg": liquid_mass, "solid_mass_kg": mass - liquid_mass,
            "total_mass_kg": mass, "liquid_fraction_mean": float(fraction.mean()),
            "energy_J": float(enthalpy.sum() * material.rho * volume),
            "boundary_energy_J": float(budget[1]), "source_energy_J": float(budget[2]),
            "energy_balance_error_J": float(enthalpy.sum() * material.rho * volume - budget.sum()),
            "temperature_min_K": float(temperature.min()), "temperature_max_K": float(temperature.max()),
            "velocity_max_m_s": float(np.linalg.norm(velocity, axis=-1).max()),
            "solid_velocity_max_m_s": float(np.linalg.norm(velocity[fraction < .01], axis=-1).max(initial=0)),
            "divergence_max_s_inv": float(np.abs(flow.divergence()).max())}
        objects = []
        for identity, value, threshold, label, is_field in [
            ("PhaseSolid", 1 - fraction, .5, "ice", False),
            ("PhaseLiquid", fraction, np.nextafter(.5, 1.), "water", True),
        ]:
            path = driver.output / f"{frame:04d}_{identity}.vertices.bin"
            vertices = density_surface(value, threshold, path, size=size)
            metrics[identity + "_vertices"] = vertices
            objects.append({"id": identity, "shape": "surface", "field": is_field, "size": size.tolist(),
                "vertices": driver.resource(path), "label": label, "dynamic": True,
                "appearance": f"Solid/liquid phase boundary; liquid mass fraction {fraction.mean():.6f}.",
                "appearance_version": str(driver.start_step + frame * driver.substeps)})
        fields = {**flow.fields(), "enthalpy": enthalpy, "temperature": temperature,
                  "liquid_fraction": fraction, "budget": budget}
        driver.sample(frame, objects, fields, metrics, camera(size))
    checkpoint = driver.output / "checkpoint.npz"
    np.savez_compressed(checkpoint, **fields)
    driver.finish(checkpoint, {**metrics, "units": "m, kg, s, K, specific enthalpy J/kg",
        "scope": "closed full cavity, equal phase densities, anchored solid, enthalpy-porosity and Boussinesq flow",
        "representation": "voxel phase boundary; solid collider follows remaining solid"})


if __name__ == "__main__":
    main()
