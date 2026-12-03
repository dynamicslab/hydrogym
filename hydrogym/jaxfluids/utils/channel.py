"""Case setup and stepping driver of the JAX-Fluids turbulent channel (``TCFJaxFluids_3D_Re180``).

The channel is the one of ``hydrogym.jax.envs.channel_fd``, solved with the compressible
finite-volume solver JAX-Fluids at a low bulk Mach number:

* Axes (JAX-Fluids): ``x`` streamwise ``[0, 2 pi]``, ``y`` wall-normal ``[0, 2]`` (walls ``south`` at ``y = 0`` and
  ``north`` at ``y = 2``), ``z`` spanwise ``[0, pi]``. Note the order differs from ``channel_fd`` (there ``z`` is
  wall-normal and ``y`` spanwise).
* Units of ``channel_fd``: half height ``h = 1``, density 1, kinematic viscosity ``nu = 1.9e-3``, nominal friction
  velocity ``u_tau = nu Re_tau / h = 0.342``, bulk velocity about 5.34. The speed of sound follows from the bulk Mach
  number ``Ma_b`` (default 0.4; 0.2 and 0.3 also validated):
  ``c0 = U_b / Ma_b``; ideal gas with ``gamma = 1.4``, ``R = 1``, constant viscosity,
  Prandtl number 0.72.
* Driving (default ``"auto"``, see below): ``"cpg"`` (as ``channel_fd``, stock JAX-Fluids) is the constant body force
  ``rho g_x`` with
  ``g_x = 8 nu^2 Re_tau^2 / H^3``; ``"cfr"`` (constant flow rate) is the PID mass-flow forcing of JAX-Fluids, a
  uniform force per unit volume ``f(t)`` that holds the mass flow at ``rho = 1`` times ``cfr_u_bulk`` (default
  ``u_bulk_ref``) times the cross-section; see "Constant flow rate" below. ``"cpg_custom"`` applies
  the same body force through a parameterized custom forcing (needs a JAX-Fluids with ``ParametersSetup.forcings``,
  see "JAX-Fluids version" below); it is ~26 % faster per step when the steps run in a compiled loop and allows the
  optional uniform heat sink ``heat_tau`` (relaxes the mean temperature to T0 with that time constant; without it the
  adiabatic walls let the mean temperature rise ~0.2 % per time unit at Ma 0.2).
* Constant flow rate (``driving="cfr"``): the built-in PID gains of JAX-Fluids (K_P 0.5, K_I 5, K_D 0, T_N 5,
  T_V 1) are under-damped in this channel (U_b swings of +-3 % with a period of ~15 time units, std 0.28 % at
  t 40-80); ``cfr_gains=None`` (default) uses K_P 15.8, K_I 12, K_D 0, T_N 1, T_V 1 (no overshoot, std 0.012 %),
  which needs a JAX-Fluids with configurable gains (stock JAX-Fluids silently ignores the gain keys). Without them
  the solver refuses ``driving="cfr"`` unless ``cfr_gains="builtin"`` accepts the built-in gains (with a warning); a
  dict ``{K_P, K_I, K_D, T_N, T_V}`` sets other gains (also needs configurable gains). The PID
  integral starts at the CPG force ``g_x`` (warm start: no force jump at a reset from a developed field). The
  uniform heat sink ``heat_tau`` (default 5 where the parameterized custom forcing exists) is applied through the
  custom forcing as with ``"cpg_custom"``, with zero body force. ``mass_flow_force(buffers)`` returns the force of
  the last step; the x-momentum balance then gives ``tau_w = h (f - dM/dt)`` (:func:`momentum_drag`).
* Walls: ``OPPOSITIONCONTROLWALL_PARAMETERIZED``: no slip, adiabatic (density and pressure mirrored) and a wall-normal
  velocity per wall cell that is passed as a traced parameter, so changing the jets does not recompile.
  JAX-Fluids implements this boundary type but does not list it among the accepted types;
  :func:`register_parameterized_wall` adds it to that list at run time (no JAX-Fluids file is changed).
* Convective scheme (``scheme``): ``"keep_pe"`` (default), the kinetic-energy- and entropy-preserving split form with
  pressure-equilibrium preservation (KEEP-PE, stock JAX-Fluids; stable over 220 time units);
  ``"central"`` is the Kennedy-Gruber split form (same accuracy, but it develops a slow instability after 100-130
  continuous time units); both second order without numerical dissipation, they keep the turbulence at 72^3.
  ``"weno5"`` (WENO5-Z with the
  low-Mach HLLC-LM Riemann solver) is so dissipative at 72^3 and 96^3 that the flow decays (``Re_tau`` 180 -> 137
  within 8 time units). ``"teno6"`` (TENO6-A, HLLC-LM) is ~10 times slower; in float32 it needs the
  precision-dependent smoothness epsilon of TENO6 (stock JAX-Fluids gives NaN within ~50 steps, so the solver
  refuses float32 TENO6 there).
* Defaults (validated together): 72^3 cells, tanh mesh ``tanh=1.6`` (first cell
  ``dy+ = 1.37``), ``Ma_b = 0.4``, ``cfl = 1.0``, fourth-order viscous stencils (``visc_order=4``, ``halo=4``; the
  second-order stencils with 2 halos are 22 % cheaper but develop a slow instability after 30-110 time units),
  float32, ``driving="auto"`` (``"cpg_custom"`` with ``heat_tau = 5`` where JAX-Fluids has the parameterized
  custom forcing, else ``"cpg"``). About 2.9x faster per time unit than Ma 0.2 / CFL 0.75 / tanh 1.8.
* Time step: fixed, ``cfl / max over cells of sum_i (|u_i| + c) / dx_i`` with ``|u| <= 1.6 U_b`` (the speed of sound
  dominates and hardly changes); JAX-Fluids' own adaptive step uses the smallest cell in every direction and is
  about 2.7 times smaller on the stretched mesh.

JAX-Fluids version: stock JAX-Fluids runs the ``"cpg"`` driving. The validated configuration needs the HydroGym
patch set for JAX-Fluids (GPL-3.0, distributed with JAX-Fluids, not with HydroGym): parameterized custom forcing
(``"cpg_custom"`` and the heat sink), affine RK3 stage combination (``rk_affine``), configurable PID gains of the
mass-flow forcing (``driving="cfr"``), precision-dependent smoothness epsilon of TENO6 / WENO6-CU (float32 TENO6), and
the optional central-scheme dissipation (``dissipation``) and prescribed injection density (experimental per-cell
variant). The solver checks for each of them at run time.

JAX-Fluids (GPL-3.0) is an optional dependency; this module only imports it inside :class:`ChannelSolver`.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np

H = 2.0
LX, LY, LZ = 2.0 * math.pi, H, math.pi

SCHEMES = {
    "weno5": {
        "convective_solver": "GODUNOV",
        "godunov": {
            "riemann_solver": "HLLC-LM",
            "signal_speed": "EINFELDT",
            "reconstruction_stencil": "WENO5-Z-ADAP",
            "reconstruction_variable": "CHAR-PRIMITIVE",
        },
    },
    "teno6": {
        "convective_solver": "GODUNOV",
        "godunov": {
            "riemann_solver": "HLLC-LM",
            "signal_speed": "EINFELDT",
            "reconstruction_stencil": "TENO6-A-ADAP",
            "reconstruction_variable": "CHAR-PRIMITIVE",
        },
    },
    "keep": {
        "convective_solver": "CENTRAL",
        "central": {"split_form": "KEEP", "reconstruction_variable": "PRIMITIVE", "reconstruction_stencil": "CENTRAL2"},
    },
    "keep_pe": {
        "convective_solver": "CENTRAL",
        "central": {
            "split_form": "KEEP-PE",
            "reconstruction_variable": "PRIMITIVE",
            "reconstruction_stencil": "CENTRAL2",
        },
    },
    "central": {
        "convective_solver": "CENTRAL",
        "central": {
            "split_form": "KENNEDY",
            "reconstruction_variable": "PRIMITIVE",
            "reconstruction_stencil": "CENTRAL2",
        },
    },
}

SOLVER_DEFAULTS = dict(
    Nx=72,
    Ny=72,
    Nz=72,
    tanh=1.6,
    nu=1.9e-3,
    Re_tau=180.0,
    Ma_b=0.4,
    u_bulk_ref=5.3402,
    gamma=1.4,
    Pr=0.72,
    driving="auto",
    heat_tau=None,
    scheme="keep_pe",
    dtype="float32",
    cfl=1.0,
    halo=4,
    visc_order=4,
    dt=None,  # fixed time step; None: from cfl (see fixed_time_step)
    dissipation=0.0,  # central schemes: Rusanov fraction (needs the central-scheme dissipation option)
    dissipation_speed="RUSANOV",
    # RK3 stages as u^n + c (u^* - u^n) (affine RK3 stage combination): the stock float32 weights 2/3 + 1/3 sum to
    # 1 + 2.98e-8 and make every step multiply mass, momentum and energy by that factor (+2 % mass in 220 time units
    # at Ma 0.4)
    rk_affine=True,
    cfr_u_bulk=None,  # driving="cfr": target bulk velocity at rho = 1 (None: u_bulk_ref)
    cfr_gains=None,  # driving="cfr": None = CFR_GAINS (needs configurable gains), "builtin", or a dict of the gains
)

# PID gains of the mass-flow forcing for driving="cfr" (tuned, damping ratio ~0.9): from 1.7 % above the
# target the bulk velocity undershoots by 0.67 % and stays within 0.2 % after 2.7 time units; std 0.012 % at t 40-80
CFR_GAINS = {"K_P": 15.8, "K_I": 12.0, "K_D": 0.0, "T_N": 1.0, "T_V": 1.0}
# the gains hard-coded in stock JAX-Fluids (under-damped here: +-3 %, period ~15 time units)
CFR_GAINS_BUILTIN = {"K_P": 0.5, "K_I": 5.0, "K_D": 0.0, "T_N": 5.0, "T_V": 1.0}

_PARAM_WALL = "OPPOSITIONCONTROLWALL_PARAMETERIZED"


def register_parameterized_wall() -> None:
    """Add ``OPPOSITIONCONTROLWALL_PARAMETERIZED`` to JAX-Fluids' accepted boundary types (idempotent)."""
    import jaxfluids.halos.outer as ho
    import jaxfluids.input.case_setup.read_boundary_conditions as rbc

    for mod in (ho, rbc):
        if _PARAM_WALL not in mod.PRIMITIVES_TYPES:
            mod.PRIMITIVES_TYPES = tuple(mod.PRIMITIVES_TYPES) + (_PARAM_WALL,)


def has_mass_flow_gains() -> bool:
    """True if JAX-Fluids reads the PID gains of the mass-flow forcing from the case setup (configurable gains)."""
    from jaxfluids.data_types.case_setup.forcings import MassFlowForcingSetup

    return "K_P" in MassFlowForcingSetup._fields


def has_single_precision_smoothness_eps() -> bool:
    """True if JAX-Fluids has the precision-dependent smoothness epsilon of TENO6 / WENO6-CU."""
    from jaxfluids.config import precision

    return hasattr(precision, "set_smoothness_eps_single")


def uses_custom_forcing(c: Dict) -> bool:
    """The custom forcing carries the CPG body force (``"cpg_custom"``) or only the heat sink (``"cfr"``)."""
    return c["driving"] == "cpg_custom" or (c["driving"] == "cfr" and bool(c.get("heat_tau")))


def derived(c: Dict) -> Dict:
    """Friction velocity, body force, speed of sound and reference state of the configuration ``c``."""
    d = dict(c)
    d["u_tau"] = c["nu"] * c["Re_tau"] / (H / 2.0)
    d["gx"] = 8.0 * c["nu"] ** 2 * c["Re_tau"] ** 2 / H**3
    d["c0"] = c["u_bulk_ref"] / c["Ma_b"]
    d["T0"] = d["c0"] ** 2 / c["gamma"]
    d["p0"] = d["T0"]
    return d


def mesh_y(ny: int, tanh_value: float):
    """Cell faces and centres of JAX-Fluids' ``CHANNEL`` tanh mesh on ``[0, 2]``."""
    xi = np.arange(ny + 1) / ny
    faces = np.tanh(tanh_value * (2.0 * xi - 1.0)) / np.tanh(tanh_value) + 1.0
    faces[0], faces[-1] = 0.0, H
    return faces, 0.5 * (faces[1:] + faces[:-1])


def fixed_time_step(c: Dict, umax: float = 1.6) -> float:
    d = derived(c)
    faces, _ = mesh_y(c["Ny"], c["tanh"])
    dy = float(np.diff(faces).min())
    dx, dz = LX / c["Nx"], LZ / c["Nz"]
    a = 1.02 * d["c0"]
    ub = c["u_bulk_ref"]
    rate = (umax * ub + a) / dx + (0.5 * ub + a) / dy + (0.5 * ub + a) / dz
    return float(min(c["cfl"] / rate, 0.2 * dy**2 / c["nu"]))


def case_setup(c: Dict, name: str = "channel", save_path: str = "./results") -> Dict:
    d = derived(c)
    wall = {"type": _PARAM_WALL, "opposition_control": {"amplitude": 1.0, "distance_sensing_plane": 0.1}}
    forcings: Dict = {}
    if c["driving"] == "cpg_custom":
        forcings["custom_forcing"] = {"rho": 0.0, "u": 0.0, "v": 0.0, "w": 0.0, "p": 0.0}
    elif c["driving"] == "cpg":
        forcings["gravity"] = [d["gx"], 0.0, 0.0]
    elif c["driving"] == "cfr":
        u_target = c["u_bulk_ref"] if c.get("cfr_u_bulk") is None else c["cfr_u_bulk"]
        forcings["mass_flow"] = {"target_value": float(u_target) * LY * LZ, "direction": "x"}
        if isinstance(c.get("cfr_gains"), dict):  # resolved by ChannelSolver; only with configurable gains
            forcings["mass_flow"].update({k: float(v) for k, v in c["cfr_gains"].items()})
        if c.get("heat_tau"):  # heat sink through the custom forcing (zero body force)
            forcings["custom_forcing"] = {"rho": 0.0, "u": 0.0, "v": 0.0, "w": 0.0, "p": 0.0}
    else:
        raise ValueError(f"driving must be 'cpg', 'cpg_custom' or 'cfr', got {c['driving']!r}")
    ub = c["u_bulk_ref"]
    return {
        "general": {"case_name": name, "end_time": 1e9, "save_path": save_path, "save_dt": 1e9},
        "restart": {"is_restart": False, "file_path": ""},
        "domain": {
            "x": {"cells": c["Nx"], "range": [0.0, LX]},
            "y": {
                "cells": c["Ny"],
                "range": [0.0, LY],
                "stretching": {"type": "CHANNEL", "parameters": {"tanh_value": c["tanh"]}},
            },
            "z": {"cells": c["Nz"], "range": [0.0, LZ]},
            "decomposition": {"split_x": 1, "split_y": 1, "split_z": 1},
        },
        "boundary_conditions": {
            "east": {"type": "PERIODIC"},
            "west": {"type": "PERIODIC"},
            "top": {"type": "PERIODIC"},
            "bottom": {"type": "PERIODIC"},
            "south": wall,
            "north": wall,
        },
        "initial_condition": {
            "rho": 1.0,
            "u": f"lambda x,y,z: {1.5 * ub} * (1.0 - (y - 1.0)**2)",
            "v": 0.0,
            "w": 0.0,
            "p": d["p0"],
        },
        "material_properties": {
            "equation_of_state": {"model": "IdealGas", "specific_heat_ratio": c["gamma"], "specific_gas_constant": 1.0},
            "transport": {
                "dynamic_viscosity": {"model": "CUSTOM", "value": c["nu"]},
                "bulk_viscosity": 0.0,
                "thermal_conductivity": {"model": "PRANDTL", "prandtl_number": c["Pr"]},
            },
        },
        "forcings": forcings,
        "nondimensionalization_parameters": {
            "density_reference": 1.0,
            "length_reference": 1.0,
            "velocity_reference": 1.0,
            "temperature_reference": 1.0,
        },
        "output": {"primitives": ["density", "velocity", "pressure"]},
    }


def numerical_setup(c: Dict, dt: Optional[float] = None) -> Dict:
    f64 = c["dtype"] == "float64"
    ti = {"integrator": "RK3", "CFL": c["cfl"]}
    conv = dict(SCHEMES[c["scheme"]])
    if c.get("dissipation", 0.0) and conv["convective_solver"] == "CENTRAL":
        conv["central"] = dict(
            conv["central"],
            dissipation=float(c["dissipation"]),
            dissipation_speed=c.get("dissipation_speed", "RUSANOV"),
        )
    if dt is not None:
        ti["fixed_timestep"] = dt
    return {
        "conservatives": {
            "halo_cells": c["halo"],
            "time_integration": ti,
            "convective_fluxes": conv,
            "dissipative_fluxes": {
                "reconstruction_stencil": f"CENTRAL{c['visc_order']}-ADAP",
                "derivative_stencil_center": f"CENTRAL{c['visc_order']}-ADAP",
                "derivative_stencil_face": f"CENTRAL{c['visc_order']}-ADAP",
            },
        },
        "active_physics": {
            "is_convective_flux": True,
            "is_viscous_flux": True,
            "is_heat_flux": True,
            "is_volume_force": c["driving"] == "cpg",
        },
        "active_forcings": {
            "is_mass_flow_forcing": c["driving"] == "cfr",
            "is_custom_forcing": uses_custom_forcing(c),
        },
        "precision": {"is_double_precision_compute": f64, "is_double_precision_output": f64},
        "output": {"is_active": False, "is_xdmf": False, "logging": {"level": "NONE"}},
    }


class ChannelSolver:
    """JAX-Fluids managers of the channel and jitted stepping.

    ``advance(buffers, v_south, v_north, n)`` runs ``n`` steps with the wall-normal velocities ``v_south`` and
    ``v_north`` (arrays ``(Nx, Nz)``, positive in ``+y``) and returns the new buffers (the input buffers are donated).
    """

    def __init__(self, cfg: Optional[Dict] = None, save_path: str = "./results"):
        import jax
        import jax.numpy as jnp
        from jaxfluids import InitializationManager, InputManager, SimulationManager
        from jaxfluids.data_types.ml_buffers import CallablesSetup

        c = dict(SOLVER_DEFAULTS)
        c.update({k: v for k, v in (cfg or {}).items() if k in SOLVER_DEFAULTS})
        if c["dtype"] not in ("float32", "float64"):
            raise ValueError(f"dtype must be 'float32' or 'float64', got {c['dtype']!r}")
        if c["dtype"] == "float64" and not jax.config.jax_enable_x64:
            raise ValueError("dtype='float64' needs jax.config.update('jax_enable_x64', True) first")
        if c["scheme"] not in SCHEMES:
            raise ValueError(f"scheme must be one of {sorted(SCHEMES)}, got {c['scheme']!r}")
        if c["scheme"] == "teno6" and c["dtype"] == "float32" and not has_single_precision_smoothness_eps():
            raise ValueError(
                "scheme='teno6' gives NaN in float32 with this JAX-Fluids (the smoothness epsilon of TENO6 is too "
                "small for the float32 rounding noise); use float64, or a JAX-Fluids with the precision-dependent "
                "smoothness epsilon"
            )
        from jaxfluids.data_types.ml_buffers import ParametersSetup

        patched = "forcings" in ParametersSetup._fields
        if c["driving"] == "auto":  # the custom-forcing CPG with heat sink where JAX-Fluids supports it
            c["driving"] = "cpg_custom" if patched else "cpg"
        if c["heat_tau"] is None:
            c["heat_tau"] = 5.0 if c["driving"] in ("cpg_custom", "cfr") and patched else 0.0
        if c["driving"] == "cfr":
            c["cfr_gains"] = self._resolve_cfr_gains(c.get("cfr_gains"))
        if c["dissipation"]:
            from jaxfluids.data_types.numerical_setup.conservatives import CentralSchemeSetup

            if "dissipation" not in CentralSchemeSetup._fields:
                raise ValueError("dissipation > 0 needs a JAX-Fluids with the central-scheme dissipation option")
        if c["visc_order"] not in (2, 4):
            raise ValueError(f"visc_order must be 2 or 4, got {c['visc_order']!r}")
        self.cfg = c
        self.d = derived(c)
        if c["driving"] == "cpg_custom":
            if not patched:
                raise ValueError(
                    "driving='cpg_custom' needs a JAX-Fluids with the parameterized custom forcing "
                    "(ParametersSetup.forcings); use driving='cpg' with stock JAX-Fluids"
                )
        elif c["heat_tau"]:
            if c["driving"] != "cfr":
                raise ValueError("heat_tau needs driving='cpg_custom' or 'cfr'")
            if not patched:
                raise ValueError("heat_tau needs a JAX-Fluids with the parameterized custom forcing")
        register_parameterized_wall()
        self.dt = float(c.get("dt") or fixed_time_step(c))
        self.input_manager = InputManager(case_setup(c, save_path=save_path), numerical_setup(c, self.dt))
        self.init_manager = InitializationManager(self.input_manager)
        self.sim_manager = SimulationManager(self.input_manager)
        ti = self.sim_manager.time_integrator
        if c.get("rk_affine", True):
            if hasattr(ti, "affine_stages"):
                ti.affine_stages = True  # this solver's own integrator instance only
            else:
                import warnings

                warnings.warn(
                    "rk_affine needs a JAX-Fluids with the affine RK3 stage combination; stock RK3 in float32 gains "
                    "~1e-4 mass per time unit at Ma 0.4",
                    stacklevel=2,
                )
        di = self.sim_manager.domain_information
        self.nh = di.nh_conservatives
        centers = di.get_global_cell_centers()
        self.xc = np.asarray(centers[0]).ravel()
        self.yc = np.asarray(centers[1]).ravel()
        self.zc = np.asarray(centers[2]).ravel()
        self.yf, _ = mesh_y(c["Ny"], c["tanh"])
        self.dtype = jnp.float64 if c["dtype"] == "float64" else jnp.float32
        self._cfp = None
        gamma = c["gamma"]

        def cpg_forcing(q, mesh, t, p):
            # body force rho g_x (+ its work) and a uniform heat sink -rho c_v (<T> - T0) rate
            rho, u = q[0], q[1]
            sink = -rho / (gamma - 1.0) * (jnp.mean(q[4] / rho) - p["T0"]) * p["rate"]
            z = jnp.zeros_like(rho)
            return jnp.stack([z, rho * p["gx"], z, z, rho * u * p["gx"] + sink])

        calls = CallablesSetup(forcings=cpg_forcing) if uses_custom_forcing(c) else CallablesSetup()
        self.calls = calls
        sm = self.sim_manager

        def one(b, mlp):
            return sm._do_integration_step(b, self._cfp, mlp, calls)[0]

        self._one = jax.jit(one)
        # A Python loop of jitted steps: a lax.fori_loop / scan over the JAX-Fluids step is about 100 times slower
        # on the GPU (measured, jax 0.11.1).
        self._one_donate = jax.jit(one, donate_argnums=(0,))

    @staticmethod
    def _resolve_cfr_gains(gains):
        """PID gains of ``driving="cfr"``: a dict passed to JAX-Fluids (needs configurable gains), or ``None`` for the
        gains built into JAX-Fluids. Refuses the default tuned gains on a JAX-Fluids that would ignore them."""
        import warnings

        if gains == "builtin":
            warnings.warn(
                "driving='cfr' with the built-in PID gains of JAX-Fluids (K_P 0.5, K_I 5, T_N 5): under-damped in "
                "this channel, the bulk velocity swings by +-3 % with a period of ~15 time units",
                stacklevel=3,
            )
            return CFR_GAINS_BUILTIN if has_mass_flow_gains() else None
        if gains is None:
            gains = CFR_GAINS
        if not isinstance(gains, dict) or set(gains) != set(CFR_GAINS):
            raise ValueError(f"cfr_gains must be None, 'builtin' or a dict with the keys {sorted(CFR_GAINS)}")
        if not has_mass_flow_gains():
            raise ValueError(
                "driving='cfr' needs a JAX-Fluids with configurable PID gains of the mass-flow forcing: "
                "this JAX-Fluids ignores the gains and uses its built-in ones, which are under-damped "
                "here (bulk velocity +-3 %, period ~15 time units). Pass cfr_gains='builtin' to accept that."
            )
        return {k: float(v) for k, v in gains.items()}

    def mass_flow_force(self, b):
        """Uniform x-force per unit volume of the mass-flow PID in the step that produced ``b`` (``driving="cfr"``)."""
        return b.step_information.forcing_info.mass_flow.force_scalar

    def _warm_start_pid(self, b):
        """Integral error of the mass-flow PID such that its first force is the CPG force ``g_x``."""
        import jax.numpy as jnp

        pid = self.sim_manager.forcings_computer.PID_mass_flow_forcing
        mfp = b.forcing_parameters.mass_flow_controller_params
        e_int = self.d["gx"] / (pid.K_static * pid.K_I)
        mfp = mfp._replace(
            current_error=jnp.zeros_like(jnp.asarray(mfp.current_error)),
            integral_error=jnp.full_like(jnp.asarray(mfp.integral_error), e_int),
        )
        return b._replace(forcing_parameters=b.forcing_parameters._replace(mass_flow_controller_params=mfp))

    def advance(self, b, v_south, v_north, n: int):
        mlp = self.ml_parameters(v_south, v_north)
        for _ in range(int(n)):
            b = self._one_donate(b, mlp)
        return b

    def ml_parameters(self, v_south, v_north):
        from jaxfluids.data_types.ml_buffers import (
            BoundaryConditionSetup,
            BoundaryConditionsFace,
            BoundaryConditionsField,
            ParametersSetup,
        )

        nx, nz = self.cfg["Nx"], self.cfg["Nz"]
        oc_s, oc_n = v_south.reshape(nx, 1, nz), v_north.reshape(nx, 1, nz)
        # (rho_south, rho_north); needs the injection-density option
        if getattr(self, "injection_density", None) is not None:
            oc_s, oc_n = (oc_s, self.injection_density[0]), (oc_n, self.injection_density[1])
        field = BoundaryConditionsField(
            south=(BoundaryConditionsFace(opposition_control=oc_s),),
            north=(BoundaryConditionsFace(opposition_control=oc_n),),
        )
        bc = BoundaryConditionSetup(primitives=field)
        if not uses_custom_forcing(self.cfg):
            return ParametersSetup(boundary_conditions=bc)
        import jax.numpy as jnp

        rate = 1.0 / self.cfg["heat_tau"] if self.cfg["heat_tau"] else 0.0
        gx = self.d["gx"] if self.cfg["driving"] == "cpg_custom" else 0.0  # "cfr": heat sink only
        fp = {k: jnp.asarray(v, self.dtype) for k, v in (("gx", gx), ("T0", self.d["T0"]), ("rate", rate))}
        return ParametersSetup(boundary_conditions=bc, forcings=fp)

    def zero_wall(self):
        import jax.numpy as jnp

        z = jnp.zeros((self.cfg["Nx"], self.cfg["Nz"]), self.dtype)
        return z, z

    def initialize(self, primitives=None):
        """Buffers for the primitives ``(5, Nx, Ny, Nz)`` = ``(rho, u, v, w, p)`` (``None``: laminar profile)."""
        vs, vn = self.zero_wall()
        mlp = self.ml_parameters(vs, vn)
        b = self.init_manager.initialization(user_prime_init=primitives, ml_parameters=mlp)
        if self.cfg["driving"] == "cfr":
            b = self._warm_start_pid(b)
        if self._cfp is None:
            self._cfp = self.sim_manager.compute_control_flow_params(b.time_control_variables, b.step_information)
        # one step fixes the pytree structure of the buffers (step information), as needed by fori_loop
        return self._one(b, mlp)

    def primitives(self, b):
        nh = self.nh
        return b.simulation_buffers.material_fields.primitives[:, nh:-nh, nh:-nh, nh:-nh]


def interpolate_fd_field(fd_dir: str, solver: ChannelSolver):
    """Primitives on the JAX-Fluids grid from the ``channel_fd`` initial field (``U.npy``, ``V.npy``, ``W.npy``,
    ``grid.npz`` on the ``channel_fd`` grid, axes x, spanwise, wall-normal): u = U, v = W, w = V, density 1,
    pressure ``p0`` (trilinear interpolation, periodic in x and z, zero velocity at the walls)."""
    from scipy.interpolate import RegularGridInterpolator

    g = np.load(f"{fd_dir}/grid.npz")
    xs, ys, zs = g["x"], g["y"], g["z"]
    X, Y, Z = np.meshgrid(solver.xc, solver.yc, solver.zc, indexing="ij")
    pts = np.stack([X.ravel(), Z.ravel(), Y.ravel()], axis=-1)
    xp = np.concatenate([[xs[-1] - LX], xs, [xs[0] + LX]])
    yp = np.concatenate([[ys[-1] - LZ], ys, [ys[0] + LZ]])
    zp = np.concatenate([[0.0], zs, [H]])
    out = []
    for name in ("U", "W", "V"):
        f = np.load(f"{fd_dir}/{name}.npy")
        f = np.concatenate([f[-1:], f, f[:1]], axis=0)
        f = np.concatenate([f[:, -1:], f, f[:, :1]], axis=1)
        f = np.concatenate([np.zeros_like(f[:, :, :1]), f, np.zeros_like(f[:, :, :1])], axis=2)
        out.append(RegularGridInterpolator((xp, yp, zp), f)(pts).reshape(X.shape))
    u, v, w = out
    q = np.stack([np.ones_like(u), u, v, w, np.full_like(u, solver.d["p0"])])
    return q.astype(np.float64 if solver.cfg["dtype"] == "float64" else np.float32)


def has_injection_density() -> bool:
    """True if JAX-Fluids accepts a prescribed injection density on the transpiration wall."""
    import inspect

    import jaxfluids.halos.outer.material as mat

    return "injection_density" in inspect.getsource(mat)


def momentum_drag(m_prev: float, m_steps, dt: float, rho_b: float, gx: float, h: float = H / 2.0, force_steps=None):
    """Wall shear and skin friction from the x-momentum balance of the channel, per solver step.

    With the constant body force ``rho g_x`` (CPG; gravity or the custom forcing) and no momentum flux through the
    walls (``u = 0`` there), the bulk momentum ``M = <rho u>`` (volume mean) obeys
    ``dM/dt = rho_b g_x - tau_w / h`` with ``tau_w`` the mean of the two walls, so
    ``tau_w,i = h (rho_b g_x - (M_i - M_{i-1}) / dt)`` and ``C_f,i = 2 tau_w,i / (rho_b U_b,i^2)``,
    ``U_b,i = M_i / rho_b`` (``rho_b`` = mean density, conserved). ``m_prev`` is M before the first step.
    Under constant flow rate the force is the uniform PID force per unit volume of each step, ``force_steps``
    (``f_i`` replaces ``rho_b g_x``; ``dM/dt`` is then close to 0 and ``tau_w ~ h f``).
    Returns ``(tau_w, C_f, U_b)`` arrays of the steps.
    """
    m = np.asarray(m_steps, dtype=np.float64)
    dm = np.diff(np.concatenate([[float(m_prev)], m])) / dt
    src = rho_b * gx if force_steps is None else np.asarray(force_steps, dtype=np.float64)
    tau = h * (src - dm)
    ub = m / rho_b
    return tau, 2.0 * tau / (rho_b * ub**2), ub
