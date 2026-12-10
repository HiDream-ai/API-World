"""Single-step fuel/oxidizer reaction, heat release and Boussinesq cavity flow."""
import os
os.environ["FIPY_SOLVERS"] = "scipy"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import fipy as fp
import scipy

from driver_support import Driver, density_markers, density_surface, positive
from thermal_flow import Flow, Transport, camera, geometry, nonnegative


def main():
    driver = Driver("fipy", "fipy-combustion", f"{fp.__version__}/scipy-{scipy.__version__}",
                    "cpu", dependencies=("thermal_flow.py",))
    model = driver.model
    shape, dx = geometry(model)
    size, volume = np.array(shape) * dx, dx ** 3
    rho = positive(model["density"], "density")
    cp = positive(model["heat_capacity"], "heat_capacity")
    ambient = positive(model["ambient_temperature"], "ambient_temperature")
    initial_temperature = positive(model["initial_temperature"], "initial_temperature")
    ignition = positive(model["ignition_temperature"], "ignition_temperature")
    rate = positive(model["reaction_rate"], "reaction_rate")
    activation = nonnegative(model["activation_temperature"], "activation_temperature")
    stoich = positive(model["oxygen_per_fuel"], "oxygen_per_fuel")
    heat = positive(model["heat_of_combustion"], "heat_of_combustion")
    cooling = nonnegative(model["cooling_rate"], "cooling_rate")
    beta = nonnegative(model["thermal_expansion"], "thermal_expansion")
    gravity = nonnegative(model["gravity"], "gravity")
    diffusivity = nonnegative(model["species_diffusivity"], "species_diffusivity")
    alpha = positive(model["thermal_conductivity"], "thermal_conductivity") / (rho * cp)
    soot = nonnegative(model["soot_yield"], "soot_yield")
    if soot > 1:
        raise ValueError("soot_yield is a fraction of products and must not exceed one.")
    for name in ("fuel_mass_fraction", "oxygen_mass_fraction"):
        nonnegative(model[name], name)
    if model["fuel_mass_fraction"] + model["oxygen_mass_fraction"] > 1:
        raise ValueError("Initial fuel and oxygen mass fractions must sum to at most one.")
    flow = Flow(shape, dx, model["kinematic_viscosity"])
    transport = Transport(shape, dx)
    if driver.previous:
        with np.load(driver.previous, allow_pickle=False) as saved:
            fuel, oxygen, products, energy, release, budget = [
                saved[name].copy() for name in ("fuel", "oxygen", "products", "thermal_energy", "heat_release", "budget")]
            flow.restore(saved)
    else:
        if model["initialization"] == "kernel":
            center = np.asarray(model["kernel_center"], dtype=float)
            if center.shape != (3,) or not np.isfinite(center).all() or np.any(center < 0) or np.any(center > 1):
                raise ValueError("kernel_center must be a finite 3-vector in [0,1].")
            radius = positive(model["kernel_radius"], "kernel_radius")
            points = (np.indices(shape).astype(float) + .5) * dx
            distance = points - (center * size)[:, None, None, None]
            weight = np.exp(-np.sum(distance ** 2, axis=0) / (2 * radius ** 2))
        elif model["initialization"] == "uniform":
            weight = np.ones(shape)
        else:
            raise ValueError("initialization must be kernel or uniform.")
        fuel = rho * model["fuel_mass_fraction"] * weight
        oxygen = np.full(shape, rho * model["oxygen_mass_fraction"])
        products = np.zeros(shape)
        energy = rho * cp * (initial_temperature - ambient) * weight
        temperature = ambient + energy / (rho * cp)
        kinetics = rate * np.exp(-activation / temperature) * (temperature >= ignition)
        # The initial state already has a reaction rate, even before fuel is consumed.
        release = heat * np.maximum(0., np.minimum(
            fuel * -np.expm1(-kinetics * driver.dt), oxygen / stoich)) / driver.dt
        # Initial inventories followed by cumulative reaction and bath heat transfer.
        budget = np.array([fuel.sum() * volume, oxygen.sum() * volume,
                           energy.sum() * volume, 0., 0.])
    fields, metrics = {}, {}
    for frame in range(driver.frames):
        if frame:
            for _ in range(driver.substeps):
                temperature = ambient + energy / (rho * cp)
                force = np.zeros((*shape, 3))
                force[..., 1] = gravity * beta * (temperature - ambient)
                flow.step(force, driver.dt)
                transport.set_flow(flow)
                fuel = transport.advance("fuel", fuel, driver.dt, diffusivity)
                oxygen = transport.advance("oxygen", oxygen, driver.dt, diffusivity)
                products = transport.advance("products", products, driver.dt, diffusivity)
                energy = transport.advance("energy", energy, driver.dt, alpha)
                temperature = ambient + energy / (rho * cp)
                if min(fuel.min(), oxygen.min(), products.min()) < -1e-10 or temperature.min() <= 0:
                    raise ValueError("Invalid transported species or absolute temperature.")
                kinetics = rate * np.exp(-activation / temperature) * (temperature >= ignition)
                burned = np.maximum(0., np.minimum(fuel * -np.expm1(-kinetics * driver.dt), oxygen / stoich))
                fuel -= burned
                oxygen -= stoich * burned
                products += (1 + stoich) * burned
                energy += heat * burned
                release = heat * burned / driver.dt
                budget[3] += burned.sum() * volume
                loss = energy * -np.expm1(-cooling * driver.dt)
                energy -= loss
                budget[4] += loss.sum() * volume
        temperature = ambient + energy / (rho * cp)
        inert = rho - fuel - oxygen - products
        if inert.min() < -1e-8:
            raise ValueError("Species concentrations exceed mixture density.")
        metrics = {
            "fuel_mass_kg": float(fuel.sum() * volume), "oxygen_mass_kg": float(oxygen.sum() * volume),
            "products_mass_kg": float(products.sum() * volume), "burned_fuel_kg": float(budget[3]),
            "fuel_balance_error_kg": float(fuel.sum() * volume + budget[3] - budget[0]),
            "oxygen_balance_error_kg": float(oxygen.sum() * volume + stoich * budget[3] - budget[1]),
            "products_balance_error_kg": float(products.sum() * volume - (1 + stoich) * budget[3]),
            "energy_balance_error_J": float(energy.sum() * volume - budget[2] - heat * budget[3] + budget[4]),
            "reaction_energy_J": float(heat * budget[3]), "bath_heat_loss_J": float(budget[4]),
            "temperature_max_K": float(temperature.max()), "temperature_min_K": float(temperature.min()),
            "velocity_max_m_s": float(np.linalg.norm(flow.cell_velocity(), axis=-1).max()),
            "divergence_max_s_inv": float(np.abs(flow.divergence()).max()),
        }
        objects = []
        for identity, value, threshold, label in [
            ("Flame", release, model["flame_threshold"], "fire"),
            ("Smoke", soot * products, model["smoke_threshold"], "smoke"),
        ]:
            positive(threshold, identity + " threshold")
            path = driver.output / f"{frame:04d}_{identity}.vertices.bin"
            proxy = density_surface if identity == "Flame" else density_markers
            vertices = proxy(value, threshold, path, size=size)
            metrics[identity.lower() + "_vertices"] = vertices
            objects.append({"id": identity, "shape": "surface", "field": True, "size": size.tolist(),
                "vertices": driver.resource(path), "label": label, "dynamic": True,
                "appearance": ("Reacting gas heat-release envelope." if identity == "Flame"
                               else "Sparse cell-density markers of transported smoke tracer.")})
        fields = {**flow.fields(), "fuel": fuel, "oxygen": oxygen, "products": products,
                  "thermal_energy": energy, "temperature": temperature, "heat_release": release, "budget": budget}
        driver.sample(frame, objects, fields, metrics, camera(size))
    checkpoint = driver.output / "checkpoint.npz"
    np.savez_compressed(checkpoint, **fields)
    driver.finish(checkpoint, {**metrics, "units": "m, kg, s, K, J",
        "scope": "closed free-slip cavity, constant density, one-step kinetics and Boussinesq buoyancy",
        "representation": "heat-release envelope and sparse smoke-density markers; no solid collision response"})


if __name__ == "__main__":
    main()
