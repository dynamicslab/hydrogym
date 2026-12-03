"""Two-dimensional Kolmogorov flow on JAX-Fluids (compressible finite-volume solver at low Mach number).

The counterpart of the pseudo-spectral ``hydrogym.jax.envs.kolmogorov.KolmogorovFlow`` with the same problem,
action, observation and reward:

* periodic box ``[0, 2π)²``, density 1, kinematic viscosity ``1 / Re``, background force ``f_x = sin(k y)``;
* action ``a`` (4 amplitudes in ``[min_action, max_action]``): control force ``f_x = Σ a_i sin(k_i y)``,
  ``k_i = 4, 5, 6, 7``, held for ``action_time`` time units;
* observation: time mean over the snapshots of one action window (one per ``save_time``) of the velocity magnitude
  at an ``obs_size × obs_size`` sub-grid of the spectral env's ``grid_size`` grid;
* reward ``-(reward_alpha · objective + action_penalty_weight · penalty)`` with objective the window-mean TKE
  (``reward_objective`` 0) or energy dissipation (1), penalty ``Σ|a_i|`` (power 1) or ``Σ a_i²`` (power 2);
* reset: the initial state ``u = -sin y, v = cos x`` (``initial_condition="analytic"``, default, as the spectral env)
  or a developed state (``initial_condition="developed"``), advanced for one action window without control.
  Developed states come from ``initial_field`` (an ``.npz`` with the primitives ``q`` ``(5, N, N, 1)``) or from the
  ``KolmogorovJaxFluids_2D`` environment data of the Hugging Face hub: ``initial_fields/Re<Re>_N<cells>/*.npz``,
  selected with ``initial_field_index`` (an index into the name-sorted files, default 0, or ``"random"``: drawn at
  every reset with the environment's seeded generator). A state stored at another ``sound_speed`` is rebuilt from its
  velocity.

The flow is solved with JAX-Fluids as a compressible flow at a sound speed ``sound_speed`` (in units of the forcing
velocity scale, i.e. Mach number ``|u| / sound_speed``) with a temperature forcing that removes the viscous heating
(isothermal flow). Observation, TKE and dissipation are evaluated on the velocity projected onto the spectral env's
grid (Fourier interpolation of the cell-centre values), so they are the same functions as in the spectral env.

The action enters JAX-Fluids as a run-time parameter of the custom forcing, which needs the parameterized custom
forcing (``ParametersSetup.forcings``) of the HydroGym patch set for JAX-Fluids; the action can then change between
windows without recompilation and the rollout is differentiable with respect to it. Long runs also need the affine RK3
stage combination of that patch set (solver option ``rk_affine``, default on): the stock RK3 in float32 gains mass
every step and the large scales drift.

Validated against the spectral env (Re 200, 128 cells, 2450 time units): TKE +0.6 %, dissipation -1.2 %; constant
actions within -1.4 % to +1.9 % (TKE); see the docs page for the full table.

JAX-Fluids (GPL-3.0) is an optional dependency and is imported only when this module is used.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np

from hydrogym.jax.utils.utils import compute_energy_dissipation, compute_tke, compute_velocity_fft
from hydrogym.power import PowerConfig, power_forms, power_info

GAMMA = 1.4
TWO_PI = 2.0 * math.pi
ENVIRONMENT_NAME = "KolmogorovJaxFluids_2D"

# Defaults of the spectral env's KolmogorovFlowParams (non-legacy).
DEFAULT_PARAMS = {
    "min_action": -0.5,
    "max_action": 0.5,
    "action_time": 10.0,
    "save_time": 1.0,
    "k1": 4,
    "k2": 5,
    "k3": 6,
    "k4": 7,
    "max_episode_steps": 1000,
    "reward_alpha": 0.0,
    "reward_objective": 0,
    "action_penalty_weight": 1.0,
    "action_penalty_power": 1,
}

DEFAULT_SOLVER = {
    "cells": 128,
    "sound_speed": 25.0,
    "scheme": "KEEP-PE",
    "double_precision": False,
    "cfl": 0.5,
    "velocity_bound": 8.0,
    "steps_per_time_unit": None,
    "rk_affine": True,
}


def _numerical_setup(scheme: str, double: bool, cfl: float) -> Dict[str, Any]:
    if scheme in ("KEEP-PE", "KEEP", "KENNEDY"):
        # JAX-Fluids split forms: two-point, second order (the reconstruction stencil is not used)
        conv = {
            "convective_solver": "CENTRAL",
            "central": {
                "split_form": scheme,
                "reconstruction_variable": "PRIMITIVE",
                "reconstruction_stencil": "CENTRAL2",
            },
        }
    elif scheme.startswith("CENTRAL"):
        # non-split central flux reconstruction of the given order, e.g. "CENTRAL6"
        conv = {
            "convective_solver": "CENTRAL",
            "central": {"reconstruction_variable": "FLUX", "reconstruction_stencil": scheme},
        }
    else:
        conv = {
            "convective_solver": "GODUNOV",
            "godunov": {
                "riemann_solver": "HLLC",
                "signal_speed": "EINFELDT",
                "reconstruction_stencil": scheme,
                "reconstruction_variable": "PRIMITIVE",
            },
        }
    return {
        "conservatives": {
            "halo_cells": 5,
            "time_integration": {"integrator": "RK3", "CFL": cfl},
            "convective_fluxes": conv,
            "dissipative_fluxes": {
                "reconstruction_stencil": "CENTRAL4",
                "derivative_stencil_center": "CENTRAL4",
                "derivative_stencil_face": "CENTRAL4",
            },
        },
        "active_physics": {
            "is_convective_flux": True,
            "is_viscous_flux": True,
            "is_heat_flux": False,
            "is_volume_force": False,
            "is_viscous_heat_production": True,
        },
        "active_forcings": {"is_custom_forcing": True, "is_temperature_forcing": True},
        "precision": {"is_double_precision_compute": double, "is_double_precision_output": double},
        "output": {"derivative_stencil": "CENTRAL4", "is_xdmf": False},
    }


def _case_setup(cells: int, Re: float, sound_speed: float) -> Dict[str, Any]:
    R = sound_speed**2 / GAMMA
    periodic = {"type": "PERIODIC"}
    return {
        "general": {"case_name": "kolmogorov2d", "end_time": 1.0, "save_path": "./results_jxf", "save_dt": 1.0},
        "domain": {
            "x": {"cells": cells, "range": [0.0, TWO_PI]},
            "y": {"cells": cells, "range": [0.0, TWO_PI]},
            "z": {"cells": 1, "range": [0.0, 1.0]},
            "decomposition": {"split_x": 1, "split_y": 1, "split_z": 1},
        },
        "boundary_conditions": {
            "east": periodic,
            "west": periodic,
            "north": periodic,
            "south": periodic,
            "top": {"type": "INACTIVE"},
            "bottom": {"type": "INACTIVE"},
        },
        "initial_condition": {"rho": 1.0, "u": 0.0, "v": 0.0, "w": 0.0, "p": R},
        "material_properties": {
            "equation_of_state": {"model": "IdealGas", "specific_heat_ratio": GAMMA, "specific_gas_constant": R},
            "transport": {
                "dynamic_viscosity": {"model": "CUSTOM", "value": 1.0 / Re},
                "bulk_viscosity": 0.0,
                "thermal_conductivity": {"model": "CUSTOM", "value": 0.0},
            },
        },
        "forcings": {
            "custom_forcing": {"rho": 0.0, "u": 0.0, "v": 0.0, "w": 0.0, "p": 0.0},
            "temperature": {"target_value": 1.0},
        },
        "output": {"primitives": ["density", "velocity", "pressure"]},
    }


class Kolmogorov2D(gym.Env):
    """Kolmogorov flow (2D, periodic) on JAX-Fluids with four sinusoidal body-force actuators.

    Args:
        env_config: optional dict with

            * ``Re`` (default 200), ``k`` (background forcing wavenumber, 4),
            * ``grid_size`` (side of the spectral env's grid on which observation, TKE and dissipation are
              evaluated, 64) and ``obs_size`` (8),
            * ``params``: overrides of the spectral env's ``KolmogorovFlowParams`` fields (``min_action``,
              ``max_action``, ``action_time``, ``save_time``, ``k1``–``k4``, ``max_episode_steps``,
              ``reward_alpha``, ``reward_objective``, ``action_penalty_weight``, ``action_penalty_power``),
            * ``solver``: ``cells`` (finite-volume cells per direction, 128), ``sound_speed`` (25, i.e. a maximum
              Mach number of about 0.2 at Re 200), ``scheme`` (``"KEEP-PE"``: the kinetic-energy and
              pressure-equilibrium preserving split form of Kuya et al., second order, differentiable; ``"KEEP"``,
              ``"KENNEDY"`` (Kennedy-Gruber); ``"CENTRAL6"`` etc. for non-split central schemes; ``"WENO5-Z"`` etc.
              with HLLC, whose gradients are NaN),
              ``double_precision`` (False), ``cfl`` (0.5),
              ``velocity_bound`` (8, the speed assumed for the fixed time step), ``steps_per_time_unit``
              (default from the CFL number), ``rk_affine`` (True: mass-conserving RK3 stage combination of the
              HydroGym patch set for JAX-Fluids; without it float32 runs gain mass every step),
            * power options as in the other HydroGym envs (``power_weight``, ``power_cost``),
            * ``initial_condition`` (``"analytic"`` or ``"developed"``), ``initial_field``, ``initial_field_index``
              and the hub options ``hf_repo_id``, ``local_fallback_dir``, ``use_clean_cache``, ``hf_token``,
              ``hf_revision`` (see the module docstring).

    ``step`` returns ``terminated = False`` and ``truncated = True`` after ``max_episode_steps`` actions.
    """

    metadata = {"render_modes": []}

    def __init__(self, env_config: Optional[Dict[str, Any]] = None):
        from jaxfluids import InputManager, SimulationManager
        from jaxfluids.data_types.ml_buffers import CallablesSetup, ParametersSetup
        from jaxfluids.feed_forward.data_types import FeedForwardSetup

        if "forcings" not in ParametersSetup._fields:
            raise ImportError(
                "Kolmogorov2D needs JAX-Fluids with the parameterized custom forcing (ParametersSetup.forcings, "
                "HydroGym patch set for JAX-Fluids); the installed JAX-Fluids does not have it."
            )

        cfg = dict(env_config or {})
        self.Re = float(cfg.get("Re", 200.0))
        self.k = int(cfg.get("k", 4))
        self.grid_size = int(cfg.get("grid_size", 64))
        self.obs_size = int(cfg.get("obs_size", 8))
        params = dict(DEFAULT_PARAMS)
        unknown = set(cfg.get("params", {}) or {}) - set(DEFAULT_PARAMS)
        if unknown:
            raise ValueError(f"Kolmogorov2D: unknown env_config['params'] keys {sorted(unknown)}")
        params.update(cfg.get("params", {}) or {})
        self.params = params
        solver = dict(DEFAULT_SOLVER)
        unknown = set(cfg.get("solver", {}) or {}) - set(DEFAULT_SOLVER)
        if unknown:
            raise ValueError(f"Kolmogorov2D: unknown env_config['solver'] keys {sorted(unknown)}")
        solver.update(cfg.get("solver", {}) or {})
        self.solver_config = solver

        self.power_config = PowerConfig.from_config(cfg)
        # "mean": the power forms are averaged over the saved snapshots of the window (one per save_time), not
        # over every solver step as in the spectral env.
        self.power_sampling = "mean"

        N = int(solver["cells"])
        c = float(solver["sound_speed"])
        self.N, self.c = N, c
        self.R = c**2 / GAMMA
        self.dx = TWO_PI / N
        double = bool(solver["double_precision"])
        if double and not jax.config.jax_enable_x64:
            raise ValueError("double_precision needs jax_enable_x64 (jax.config.update('jax_enable_x64', True))")
        self.dtype = jnp.float64 if double else jnp.float32

        cfl = float(solver["cfl"])
        dt_conv = cfl * self.dx / (2.0 * (float(solver["velocity_bound"]) + c))
        dt_visc = 0.125 * self.dx**2 * self.Re
        save_time = float(params["save_time"])
        action_time = float(params["action_time"])
        self.n_snapshots = int(round(action_time / save_time))
        if abs(self.n_snapshots * save_time - action_time) > 1e-9 * action_time:
            raise ValueError("save_time must divide action_time")
        if solver["steps_per_time_unit"]:
            self.inner_steps = int(round(save_time * float(solver["steps_per_time_unit"])))
            if abs(self.inner_steps - save_time * float(solver["steps_per_time_unit"])) > 1e-9:
                raise ValueError("save_time * steps_per_time_unit must be an integer")
        else:
            self.inner_steps = int(math.ceil(save_time / min(dt_conv, dt_visc)))
        # fixed time step: an integer number of steps per snapshot interval
        self.dt = save_time / self.inner_steps
        self.steps_per_time_unit = 1.0 / self.dt
        self.ks = tuple(int(params[f"k{i}"]) for i in range(1, 5))

        sim = SimulationManager(
            InputManager(_case_setup(N, self.Re, c), _numerical_setup(solver["scheme"], double, cfl))
        )
        self._sim = sim
        # Stock JAX-Fluids RK3 combines the last stage as float32(2/3) u* + float32(1/3) u^n, weights that sum to
        # 1 + 2.98e-8: every step multiplies mass, momentum and energy by that factor. At a few thousand steps per time
        # unit the mean density grows by ~1e-4 per time unit, the kinematic viscosity mu/rho falls and the large scales
        # drift (mean density 1.9 and TKE +60 % after 3500 time units at 256 cells). The patched RK3 has an opt-in
        # affine stage combination u^n + c (u* - u^n) that conserves exactly.
        if solver["rk_affine"]:
            ti = sim.time_integrator
            if hasattr(ti, "affine_stages"):
                ti.affine_stages = True  # this simulation's own integrator instance only
            else:
                import warnings

                warnings.warn(
                    "Kolmogorov2D: this JAX-Fluids has no RK3 affine_stages; in float32 the stock RK3 "
                    "gains mass every step and the flow drifts over long runs",
                    stacklevel=2,
                )
        callables = CallablesSetup(forcings=self._forcing)
        ffs = FeedForwardSetup(
            outer_steps=self.n_snapshots,
            inner_steps=self.inner_steps,
            is_scan=True,
            is_checkpoint_inner_step=False,
            is_checkpoint_integration_step=False,
            is_include_t0=False,
            is_include_halos=False,
        )

        def rollout(primes, t0, action):
            out, _ = sim._feed_forward(
                primes,
                self.dt,
                t0,
                ffs,
                ml_parameters=ParametersSetup(forcings=action.astype(self.dtype)),
                ml_callables=callables,
            )
            return out["primitives"]

        self.rollout = rollout  # differentiable in ``action``
        self._rollout = jax.jit(rollout)
        self._diagnostics = jax.jit(self._window_diagnostics)

        xc = (np.arange(N) + 0.5) * self.dx
        self._X, self._Y = np.meshgrid(xc, xc, indexing="ij")
        M = self.grid_size
        kx = jnp.fft.fftfreq(M, TWO_PI / M)
        ky = jnp.fft.rfftfreq(M, TWO_PI / M)
        self._KX, self._KY = jnp.meshgrid(kx, ky, indexing="ij")
        self._sin_modes = jnp.asarray(np.stack([np.sin(k * self._Y) for k in self.ks]), self.dtype)
        self._sin_base = jnp.asarray(np.sin(self.k * self._Y), self.dtype)

        self.action_space = gym.spaces.Box(
            low=float(params["min_action"]), high=float(params["max_action"]), shape=(4,), dtype=np.float32
        )
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.obs_size**2,), dtype=np.float32)
        self._primes = None
        self._t = 0.0
        self._steps = 0
        self.initial_condition = str(cfg.get("initial_condition", "analytic"))
        if self.initial_condition not in ("analytic", "developed"):
            raise ValueError(f"initial_condition must be 'analytic' or 'developed', got {self.initial_condition!r}")
        self._library = self._load_developed(cfg) if self.initial_condition == "developed" else []

    # ------------------------------------------------------------------ initial states
    def _load_developed(self, cfg):
        """Developed initial states (list of primitive arrays ``(5, N, N, 1)``) from ``initial_field`` or the hub."""
        import glob
        import os

        idx = cfg.get("initial_field_index", 0)
        if not (idx == "random" or (isinstance(idx, (int, np.integer)) and not isinstance(idx, bool) and idx >= 0)):
            raise ValueError(f"initial_field_index must be an integer >= 0 or 'random', got {idx!r}")
        if "initial_field" in cfg:
            if idx != 0:
                raise ValueError("initial_field_index selects from the hub data (not with initial_field)")
            paths = [cfg["initial_field"]]
        else:
            from hydrogym.data_manager import HFDataManager

            dm = HFDataManager(
                repo_id=cfg.get("hf_repo_id", "dynamicslab/HydroGym-environments"),
                local_fallback_dir=cfg.get("local_fallback_dir"),
                use_clean_cache=cfg.get("use_clean_cache", True),
                fallback_profile="JAXFLUIDS",
                token=cfg.get("hf_token"),
                revision=cfg.get("hf_revision"),
            )
            root = dm.get_environment_path(ENVIRONMENT_NAME)
            sub = f"Re{self.Re:g}_N{self.N}"
            paths = sorted(glob.glob(os.path.join(root, "initial_fields", sub, "*.npz")))
            if not paths:
                have = sorted(os.path.basename(d) for d in glob.glob(os.path.join(root, "initial_fields", "*")))
                raise ValueError(
                    f"Kolmogorov2D: no developed states for {sub} in {ENVIRONMENT_NAME} (available: {have})"
                )
            if idx != "random":
                if idx >= len(paths):
                    raise ValueError(f"initial_field_index {idx}: {sub} holds {len(paths)} states")
                paths = [paths[idx]]
        states = []
        for p in paths:
            d = np.load(p)
            q = np.asarray(d["q"])
            if q.shape != (5, self.N, self.N, 1):
                raise ValueError(f"Kolmogorov2D: state {p} has shape {q.shape}, expected {(5, self.N, self.N, 1)}")
            if "sound_speed" in d and abs(float(d["sound_speed"]) - self.c) > 1e-9 * self.c:
                states.append(self._primitives_from_velocity(q[1, :, :, 0], q[2, :, :, 0]))
            else:
                states.append(jnp.asarray(q, self.dtype))
        return states

    # ------------------------------------------------------------------ physics
    def _forcing(self, primitives, meshgrid, t, action):
        """Momentum source ``rho f_x`` minus its domain mean, a relaxation of the net momentum to 0 (time scale 1;
        the spectral env has no mean flow) and the work of both (energy)."""
        rho, u, v = primitives[0], primitives[1], primitives[2]
        Y = meshgrid[1].reshape(rho.shape)
        fx = jnp.sin(self.k * Y)
        for i, ki in enumerate(self.ks):
            fx = fx + action[i] * jnp.sin(ki * Y)
        mom = rho * fx
        mom = mom - jnp.mean(mom) - jnp.mean(rho * u)
        mom_y = -jnp.mean(rho * v) * jnp.ones_like(rho)
        z = jnp.zeros_like(rho)
        return jnp.stack([z, mom, mom_y, z, u * mom + v * mom_y])

    def _primitives_from_velocity(self, u: np.ndarray, v: np.ndarray):
        """Primitive state from a divergence-free velocity: incompressible pressure, ``rho = p / (R T0)``."""
        N = self.N
        kk = np.fft.fftfreq(N, 1.0 / N)
        KX, KY = np.meshgrid(kk, kk, indexing="ij")

        def d(f, K):
            return np.real(np.fft.ifft2(1j * K * np.fft.fft2(f)))

        ux, uy, vx, vy = d(u, KX), d(u, KY), d(v, KX), d(v, KY)
        rhs = -(ux * ux + 2 * uy * vx + vy * vy)
        K2 = KX**2 + KY**2
        K2[0, 0] = 1.0
        ph = -np.fft.fft2(rhs) / K2
        ph[0, 0] = 0.0
        p = self.R + np.real(np.fft.ifft2(ph))
        prim = np.stack([p / self.R, u, v, np.zeros_like(u), p])[..., None]
        return jnp.asarray(prim, self.dtype)

    def _to_grid(self, f):
        """Cell-centre field (N, N) -> point values on the spectral env's grid ``x_i = 2π i / grid_size``."""
        N, M = self.N, self.grid_size
        F = jnp.fft.fft2(f) / N**2
        kk = jnp.fft.fftfreq(N, 1.0 / N)
        shift = jnp.exp(-1j * kk * self.dx / 2)
        F = F * shift[:, None] * shift[None, :]
        keep = np.concatenate([np.arange(0, M // 2), np.arange(N - M // 2 + 1, N)])
        km = np.concatenate([np.arange(0, M // 2), np.arange(M - M // 2 + 1, M)])
        G = jnp.zeros((M, M), F.dtype).at[km[:, None], km[None, :]].set(F[keep[:, None], keep[None, :]])
        return jnp.real(jnp.fft.ifft2(G)) * M**2

    def omega_hat(self, primes):
        """The spectral env's state variable (``rfftn`` of the vorticity on its grid) of a primitive state."""
        u = self._to_grid(primes[1, :, :, 0])
        v = self._to_grid(primes[2, :, :, 0])
        uh, vh = jnp.fft.rfftn(u), jnp.fft.rfftn(v)
        return 2j * jnp.pi * (self._KX * vh - self._KY * uh)

    def _window_diagnostics(self, traj, action):
        M = self.grid_size
        stride = max(1, M // self.obs_size)
        nu = 1.0 / self.Re

        def one(pr):
            w = self.omega_hat(pr)
            uh, vh = compute_velocity_fft(w, self._KX, self._KY)
            ur, vr = jnp.fft.irfftn(uh), jnp.fft.irfftn(vh)
            obs = jnp.sqrt(ur[::stride, ::stride] ** 2 + vr[::stride, ::stride] ** 2).flatten()
            tke = compute_tke(w, self._KX, self._KY, M)
            eps = compute_energy_dissipation(w, self._KX, self._KY, nu, M)
            u = pr[1, :, :, 0]
            per_mode = action * jnp.mean(self._sin_modes * u[None], axis=(1, 2))
            base = jnp.mean(self._sin_base * u)
            return obs, tke, eps, per_mode, base

        obs, tke, eps, per_mode, base = jax.vmap(one)(traj)
        return obs.mean(0), tke.mean(), eps.mean(), per_mode, base.mean(), jnp.all(jnp.isfinite(traj))

    # ------------------------------------------------------------------ gym API
    def _advance(self, action: np.ndarray):
        traj = self._rollout(self._primes, jnp.asarray(self._t, self.dtype), jnp.asarray(action, self.dtype))
        diag = self._diagnostics(traj, jnp.asarray(action, self.dtype))
        self._primes = traj[-1]
        self._t += self.n_snapshots * self.inner_steps * self.dt
        return diag

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if not self._library:
            self._primes = self._primitives_from_velocity(-np.sin(self._Y), np.cos(self._X))
        elif len(self._library) == 1:
            self._primes = self._library[0]
        else:  # initial_field_index="random"
            self._primes = self._library[int(self.np_random.integers(len(self._library)))]
        self._t = 0.0
        self._steps = 0
        obs, tke, eps, _, _, finite = self._advance(np.zeros(4))
        if not bool(finite):
            raise FloatingPointError("Kolmogorov2D: non-finite state during reset")
        return np.asarray(obs, np.float32), {"mean_tke": float(tke), "mean_dissipation": float(eps)}

    def _penalty(self, action):
        if int(self.params["action_penalty_power"]) == 2:
            return float(np.sum(action**2))
        return float(np.sum(np.abs(action)))

    def step(self, action):
        if self._primes is None:
            raise RuntimeError("call reset() before step()")
        action = np.clip(np.asarray(action, np.float64), self.params["min_action"], self.params["max_action"])
        obs, tke, eps, per_mode, base, finite = self._advance(action)
        if not bool(finite):
            raise FloatingPointError("Kolmogorov2D: non-finite state (time step too large for the flow speed?)")
        self._steps += 1
        objective = float(eps) if int(self.params["reward_objective"]) == 1 else float(tke)
        penalty = self._penalty(action)
        reward = -(
            float(self.params["reward_alpha"]) * objective + float(self.params["action_penalty_weight"]) * penalty
        )
        snapshots = np.asarray(per_mode, np.float64)  # (n_snapshots, 4)
        per_mode = snapshots.mean(0)
        snapshot_forms = [power_forms(row) for row in snapshots]
        forms = {key: float(np.mean([f[key] for f in snapshot_forms])) for key in ("signed", "positive", "abs")}
        reward = float(self.power_config.apply(reward, forms))
        truncated = self._steps >= int(self.params["max_episode_steps"])
        info = {
            "mean_tke": float(tke),
            "mean_dissipation": float(eps),
            "control_cost": penalty,
            **power_info(
                per_mode,
                sampling="mean",
                forms=forms,
                objective={
                    "mean_tke": float(tke),
                    "action_penalty": float(np.sum(np.abs(action))),
                    "forcing_power": float(base),
                },
            ),
        }
        return np.asarray(obs, np.float32), reward, False, truncated, info

    @property
    def state(self):
        """Current primitive state ``(rho, u, v, w, p)`` on the finite-volume cells, shape ``(5, N, N, 1)``."""
        return self._primes

    @property
    def time(self) -> float:
        return self._t
