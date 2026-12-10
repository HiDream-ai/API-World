"""Solver selection facts and the scope of the bundled scene adapters."""
from pathlib import Path
import copy
import os
import shutil
import sys

from .common import TEMPLATES, read_json, write_json

SIMULATORS = Path(os.environ.get("API_WORLD_SIMULATORS", Path.home() / ".local/share/api-world/simulators")).expanduser().resolve()

# These describe candidate solvers, not guarantees for every material combination.
BACKENDS = {
    "godot": ("godot", "CPU physics", ["rigid"], "Rigid bodies and constraints."),
    "libuipc": ("python310", "CUDA", ["rigid", "solid", "shell", "rod"], "IPC contact; select constitutions explicitly."),
    "splishsplash": ("splishsplash-python", "CUDA neighborhood search / CPU solve", ["liquid"], "SPH and fluid-rigid coupling."),
    "mls-mpm": ("mls-cpic-python", "CPU CPIC / CUDA ordinary MLS-MPM", ["solid", "plastic", "cutting"],
                "CPIC requires a native CPIC build; ordinary GPU MLS-MPM does not supply CPIC."),
    "ck-mpm": ("ck-mpm-colliding-sphere", "CUDA", ["solid", "plastic"], "Native scene driver required."),
    "mpm-lite": ("mpm-lite-python", "CUDA", ["solid", "plastic"], "Explicit or implicit MPM."),
    "hot": ("hot", "CPU", ["solid", "plastic"], "Stiff materials; native scene driver required."),
    "anisompm": ("anisompm", "CPU", ["damage", "sand"], "Anisotropic fracture and Drucker-Prager sand."),
    "cd-mpm": ("cd-mpm", "CPU", ["damage"], "Continuum damage fracture."),
    "silly-rubber": ("silly-rubber", "CPU", ["viscoelastic", "plastic"], "Equilibrium and non-equilibrium material branches."),
    "iq-mpm": ("iq-mpm", "CUDA linear solve / CPU assembly", ["solid", "liquid"], "Coupled deformable solids and fluids."),
    "ppf": ("ppf-python", "CUDA", ["solid", "shell", "rod"], "Contact-rich deformables."),
    "genesis": ("python310", "CUDA", ["rigid", "fem", "mpm", "sph", "pbd", "smoke"], "Choose solver and coupler; smoke uses a separate grid adapter."),
    "fipy": ("fipy-python", "CPU", ["heat_conduction", "combustion", "solid_liquid_phase_change"],
             "FiPy conservative transport with project-owned MAC flow and thermal constitutive models."),
    "custom": (sys.executable, "User-configured", ["custom"],
               "User-authored external physical solver driver (override interpreter with simulation.command)."),
}

COUPLERS = {
    "legacy": [("rigid", "mpm"), ("rigid", "sph"), ("rigid", "pbd"), ("rigid", "fem"),
               ("mpm", "sph"), ("mpm", "pbd"), ("fem", "mpm"), ("fem", "sph")],
    "sap": [("rigid", "fem")],
    "ipc": [("rigid", "fem")],
}

PROFILES = {
    "genesis-rigid": {
        "backend": "genesis", "driver": "genesis_rigid.py", "solvers": ["rigid"],
        "scope": "Free rigid boxes on a fixed floor, SI units; native full-scene checkpoints.",
        "model": {"substeps": 10, "contact_substeps": 16, "gravity": 9.81, "size": [0.3, 0.3, 0.3],
                  "position": [0.0, 1.0, 0.0], "density": 700.0, "friction": 0.5},
    },
    "genesis-smoke": {
        "backend": "genesis", "driver": "genesis_smoke.py", "solvers": ["sf"],
        "scope": "Single jet in a closed unit grid; passive density, no solid coupling or combustion. Godot renders a density isosurface.",
        "model": {"substeps": 4, "resolution": 24, "pressure_iterations": 80,
                  "decay": 0.03, "inlet_strength": 80.0, "jet_center": [0.5, 0.2, 0.5],
                  "jet_radius": 0.09, "jet_direction": [0.0, 1.0, 0.0], "surface_threshold": 0.03},
    },
    "fipy-heat": {
        "backend": "fipy", "driver": "fipy_heat.py",
        "scope": "3D homogeneous fixed solid; constant properties, one prescribed-temperature face, other faces insulated. SI / kelvin.",
        "model": {"substeps": 4, "cells": [24, 4, 4], "spacing": 0.0025,
                  "density": 2700.0, "heat_capacity": 900.0, "conductivity": 205.0,
                  "initial_temperature": 293.15, "boundary_temperature": 373.15},
    },
    "fipy-combustion": {
        "backend": "fipy", "driver": "fipy_combustion.py", "files": ["thermal_flow.py"],
        "labels": {"fire": [255, 90, 0], "smoke": [180, 180, 185]},
        "scope": "Closed-cavity one-step fuel/oxygen reaction, conservative species/energy transport and Boussinesq buoyancy; constant-density approximation.",
        "model": {"substeps": 4, "cells": [12, 12, 12], "spacing": .05,
                  "density": 1.2, "heat_capacity": 1000., "thermal_conductivity": .026,
                  "kinematic_viscosity": 1.5e-5, "species_diffusivity": 2e-5,
                  "ambient_temperature": 300., "initial_temperature": 1100.,
                  "ignition_temperature": 600., "reaction_rate": 30., "activation_temperature": 2500.,
                  "oxygen_per_fuel": 4., "heat_of_combustion": 4.5e7,
                  "fuel_mass_fraction": .03, "oxygen_mass_fraction": .23, "cooling_rate": .5,
                  "gravity": 9.81, "thermal_expansion": .001, "soot_yield": .02,
                  "initialization": "kernel", "kernel_center": [.5, .25, .5], "kernel_radius": .085,
                  "flame_threshold": 1000., "smoke_threshold": 1e-5},
    },
    "fipy-phase-change": {
        "backend": "fipy", "driver": "fipy_phase_change.py", "files": ["thermal_flow.py"],
        "labels": {"ice": [205, 235, 250], "water": [0, 90, 180]},
        "scope": "Solid/liquid melting and freezing in a full closed cavity; latent heat, enthalpy-porosity flow, equal densities and anchored solid.",
        "model": {"substeps": 4, "cells": [16, 8, 8], "spacing": .001,
                  "density": 1000., "solid_heat_capacity": 2100., "liquid_heat_capacity": 4200.,
                  "solid_conductivity": 2.2, "liquid_conductivity": .6, "latent_heat": 334000.,
                  "melting_temperature": 273.15, "melting_interval": 1.,
                  "initial_temperature": 272.15, "boundary_temperature": 323.15,
                  "volumetric_heat": 0., "kinematic_viscosity": 1e-6,
                  "gravity": 9.81, "thermal_expansion": .0002,
                  "mushy_drag": 1e4, "porosity_regularization": .001},
    },
}


def validate_selection(config):
    """Check declared Genesis coupling pairs without inventing cross-solver support."""
    profile = config.get("profile")
    if profile is not None:
        if not isinstance(profile, str) or profile not in PROFILES or PROFILES[profile]["backend"] != config["backend"]:
            raise ValueError("simulation.profile must belong to the selected backend.")
    if not any(key in config for key in ("solvers", "coupler", "interactions")):
        return
    if config["backend"] != "genesis":
        raise ValueError("simulation.solvers/coupler/interactions currently describe Genesis only.")
    solvers = config.get("solvers")
    if (not isinstance(solvers, list) or not solvers or
            any(not isinstance(s, str) or s not in {"rigid", "fem", "mpm", "sph", "pbd", "sf"} for s in solvers) or
            len(set(solvers)) != len(solvers)):
        raise ValueError("Genesis simulation.solvers must list distinct supported solver IDs.")
    if profile and solvers != PROFILES[profile].get("solvers"):
        raise ValueError("simulation.solvers does not match the bundled profile.")
    coupler = config.get("coupler", "legacy")
    if not isinstance(coupler, str) or coupler not in COUPLERS:
        raise ValueError("Genesis coupler must be legacy, sap or ipc.")
    if coupler != "legacy" and not set(solvers) <= {"rigid", "fem"}:
        raise ValueError("SAP/IPC profiles support rigid and FEM solvers; continuum mixtures need legacy.")
    interactions = config.get("interactions", [])
    if not isinstance(interactions, list):
        raise ValueError("simulation.interactions must be a list of solver pairs.")
    allowed = {frozenset(pair) for pair in COUPLERS[coupler]}
    for pair in interactions:
        if (not isinstance(pair, list) or len(pair) != 2 or
                any(not isinstance(s, str) or s not in solvers for s in pair) or
                frozenset(pair) not in allowed):
            raise ValueError(f"Unsupported {coupler} coupling pair: {pair!r}.")


def describe(backend=None):
    names = [backend] if backend else list(BACKENDS)
    result = {}
    for name in names:
        if name not in BACKENDS:
            raise ValueError(f"Unknown simulator: {name}")
        entry, device, regimes, scope = BACKENDS[name]
        if name == "godot":
            path = shutil.which(entry)
        elif name == "custom":
            path = entry
        else:
            path = str(SIMULATORS / "bin" / entry)
        result[name] = {
            "entry": path, "entry_present": name == "custom" or bool(path and Path(path).is_file()),
            "device": device, "regimes": regimes, "scope": scope,
            "profiles": {key: {k: v for k, v in value.items() if k not in ("model", "driver", "files", "labels")}
                         for key, value in PROFILES.items() if value["backend"] == name},
            "validation": "Entry presence is not a physics or continuation acceptance test.",
        }
        if name == "genesis":
            result[name]["coupling_pairs"] = COUPLERS
            result[name]["coupling_requirements"] = {"sap": "64-bit precision and implicit FEM",
                                                    "ipc": "libuipc; explicitly configure two-way coupling"}
    return result


def scaffold(destination, profile):
    """Copy a self-contained editable driver, physical model and Godot scene."""
    from .godot import scaffold as new_project
    if profile not in PROFILES:
        raise ValueError(f"Unknown physics profile: {profile}")
    spec = PROFILES[profile]
    project = Path(new_project(destination)["project"])
    source = TEMPLATES / "physics"
    for name in ("driver_support.py", "scene.gd"):
        shutil.copy2(source / name, project / name)
    shutil.copy2(source / spec["driver"], project / "simulate.py")
    for name in spec.get("files", []):
        shutil.copy2(source / name, project / name)
    if profile == "genesis-smoke":
        shutil.copy2(source / "LICENSE.genesis", project / "LICENSE.genesis")
    palette = read_json(project / "palette.json")
    labels = {"smoke": [180, 180, 185]} if profile == "genesis-smoke" else spec.get("labels", {})
    for label, color in labels.items():
        if not any(v["label"] == label for v in palette.values()):
            palette[str(max(map(int, palette)) + 1)] = {"label": label, "color": color}
    write_json(project / "palette.json", palette)
    write_json(project / "model.json", copy.deepcopy(spec["model"]))
    config = {"backend": spec["backend"], "profile": profile, "contract": 1,
              "driver": "simulate.py", "command": [describe(spec["backend"])[spec["backend"]]["entry"], "simulate.py"],
              "reason": spec["scope"]}
    if "solvers" in spec:
        config["solvers"] = spec["solvers"]
    action = project / "action.json"
    write_json(action, {"simulation": config})
    return {"project": str(project), "action": str(action), "profile": profile, "scope": spec["scope"]}
