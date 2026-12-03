"""Turbulent channel at ``Re_tau = 180`` with wall jets, solved with JAX-Fluids (``TCFJaxFluids_3D_Re180``).

The JAX-Fluids counterpart of ``hydrogym.jax.envs.channel_fd.ChannelFlowFDEnv`` (``TCFFinDiffJets_3D_Re180``): same
box, units, jets, observation and reward, but compressible (bulk Mach number 0.4 by default) and finite-volume. Solver
details and the axis convention (``y`` wall-normal, ``z`` spanwise) are in :mod:`hydrogym.jaxfluids.utils.channel`.

* Jets: ``nx_jets x nz_jets`` (default ``6 x 4``) zero-mass-flux jets on each wall (``jet_walls="both"``, default:
  the top wall has its own, independent jets; ``"bottom"``: bottom wall only), at the positions of ``channel_fd``
  (cell centres ``linspace(3, 44, 6)`` streamwise and ``linspace(4, 67, 4)`` spanwise of its 72^3 grid). Each jet is
  a wall-normal velocity ``v = gain * a * (1 - r^2 / R^2)`` on a circular footprint of radius ``R = jet_radius``
  (0.25). The action is ``[bottom jets, top jets]`` in ``[-1, 1]``; positive action is suction; the area-weighted
  mean action of each wall is removed (zero net mass flux). ``jet_amplitude`` (1.0) is the peak velocity per unit
  action in nominal friction velocities (``jet_gain`` sets it in absolute units). ``jet_profile="smooth"`` uses
  ``(1 - r^2 / R^2)^2`` (zero slope at the edge) instead of the parabola; ``ramp_steps`` (0) ramps the wall velocity
  from the previous action to the new one over that many solver steps, with a tanh profile (``ramp_shape="tanh"``,
  as the m-AIA lattice Boltzmann environments) or linearly (``"linear"``).
* Action interval: ``action_interval`` time units (default 0.6686, the mean duration of the 100 solver steps of an
  action of ``channel_fd``), i.e. ``nsteps = round(action_interval / dt)`` solver steps (``nsteps`` overrides).
* Observation: streamwise velocity ``u`` at the jet centres on the cell-centre plane closest to ``y+ = obs_yplus``
  (15, nominal friction velocity) of each wall: ``(n_jets,)``.
* Reward: ``1 - <C_f> / C_f,ref`` (``reward="cf"``, default, as ``channel_fd``): ``<C_f>`` the mean over the
  solver steps of the action of ``C_f = 2 tau_w / (rho_b U_b^2)``; with ``drag_estimate="momentum"`` (default)
  ``tau_w = h (rho_b g_x - dM/dt)`` from the x-momentum balance (``M = <rho u>``, see
  :func:`hydrogym.jaxfluids.utils.channel.momentum_drag`) and ``C_f,ref = 2 g_x h / u_bulk_ref^2`` (``u_bulk_ref``
  5.42, the bulk velocity of the uncontrolled flow: a zero action scores 0 on average; it does not change the
  solver's reference velocity of the speed of sound); under
  constant flow rate (``driving="cfr"``) the force of each step is the mass-flow PID force ``f`` instead of
  ``rho_b g_x`` (``tau_w = h (f - dM/dt)``, ``dM/dt`` close to 0), with the same ``C_f,ref``; with
  ``"first_cell"`` the first-cell wall shear (biased low under transpiration) and ``C_f,ref = 2 tau_ref /
  u_bulk_ref^2``. Options ``"ratio"`` (``tau_ref / tau_w``) and ``"neg_tau"`` (``-tau_w``) use the first-cell
  ``tau_w = mu <u>(y_1) / y_1``, the
  plane mean of the first-cell wall shear at the end of the interval, averaged over the walls with jets.
* Actuation power: ``P = sum v_n (p - <p> + rho v_n^2 / 2) dA`` per jet (``v_n > 0`` blowing, the wall velocity
  actually applied in the step, i.e. after the mass-flux ZNMF; wall pressure and density from the first cell; ``<p>``
  the mean over the wall, the zero-net-mass-flux group); the cost forms ``signed``/``positive``/``abs`` are formed
  per wall cell with the pressure and kinetic terms separate (``hydrogym.power`` rule), for every solver step.
  Normalised with ``0.5 U_b^3 L_x L_z n_walls`` (as ``channel_fd``), mean over the steps of the interval
  (``power_sampling``).
* Driving: constant pressure gradient by default (``driving="auto"``, see the solver module); ``driving="cfr"``
  holds the flow rate at ``cfr_u_bulk`` (default ``u_bulk_ref``) with the mass-flow PID of JAX-Fluids (tuned
  gains; needs configurable PID gains, see :mod:`hydrogym.jaxfluids.utils.channel`); ``info["driving_force"]`` is
  the mean force per unit volume of the interval (CPG: ``rho_b g_x``).
* Initial state: ``initial_field`` = path of an ``.npz`` with the primitives ``q`` ``(5, Nx, Ny, Nz)`` on this grid
  (default: ``initial_field.npz`` of the ``TCFJaxFluids_3D_Re180`` hub data; with ``initial_field_index`` = k or
  ``"random"`` (drawn at every reset with the environment's random generator) one field of the library
  ``[initial_field.npz] + sorted(initial_fields/*.npz)`` of that folder, index 0 = ``initial_field.npz``),
  ``fd_initial_field_dir`` = a
  ``channel_fd`` field (``U.npy``, ``V.npy``, ``W.npy``, ``grid.npz``) interpolated at construction, or
  ``initial_condition="laminar"``.
* Episode: ``max_episode_steps`` actions (50); ``terminated`` is set if the state is no longer finite.
  With the Kennedy-Gruber scheme (``scheme="central"``) long continuous runs (100-130 time units without reset)
  develop a slow instability; the default KEEP-PE scheme ran 220 units without it.
* ``actuation="tcflarge"`` returns the EXPERIMENTAL
  :class:`hydrogym.jaxfluids.envs.channel_tcflarge.ChannelFlowJXFTCFlargeEnv` (one actuator per wall cell, TCFlarge
  sensors, reward and interval; not like-for-like with the incompressible per-cell channel, warns on construction).
  The 48-jet environment is the JAX-Fluids channel benchmark.
"""

from __future__ import annotations

import glob
import math
import os
from typing import Any, Dict, Optional

import gymnasium as gym
import numpy as np

from hydrogym.jaxfluids.utils.channel import LX, LZ, ChannelSolver, H, interpolate_fd_field, momentum_drag
from hydrogym.power import PowerConfig, power_info

ENVIRONMENT_NAME = "TCFJaxFluids_3D_Re180"
# Uncontrolled flow with the default settings (KEEP-PE, Ma 0.4, affine RK3 stages, constant pressure gradient):
# first-cell plane-mean wall shear of both walls and bulk velocity, time means over t = 10-270 (after a 10-unit
# transient). With U_BULK_REF_DEFAULT the mean zero-action reward of the default C_f reward is 0 within its scatter.
TAU_REF_DEFAULT = 0.1166
U_BULK_REF_DEFAULT = 5.42
ACTION_INTERVAL_DEFAULT = 0.6686


def jet_centres(nx_jets: int = 6, nz_jets: int = 4):
    """Physical jet centres of ``channel_fd`` (its 72^3 grid), streamwise and spanwise."""
    n = 72
    xi = np.linspace(3.0, float(int(2 * n / 3) - 4), nx_jets)
    zi = np.linspace(4.0, float(n - 5), nz_jets)
    return (xi + 0.5) * LX / n, (zi + 0.5) * LZ / n


class ChannelFlowJXFEnv(gym.Env):
    """Gymnasium environment of the JAX-Fluids channel (see the module docstring for the configuration keys)."""

    metadata = {"render_modes": []}

    def __new__(cls, env_config: Optional[Dict[str, Any]] = None):
        if cls is ChannelFlowJXFEnv and str((env_config or {}).get("actuation", "jets")) == "tcflarge":
            from hydrogym.jaxfluids.envs.channel_tcflarge import ChannelFlowJXFTCFlargeEnv

            return ChannelFlowJXFTCFlargeEnv(env_config)
        return super().__new__(cls)

    def __init__(self, env_config: Optional[Dict[str, Any]] = None):
        import jax
        import jax.numpy as jnp

        c = dict(env_config or {})
        self.config = c
        # u_bulk_ref of the env is the reward reference; the solver keeps its own (speed of sound u_bulk_ref / Ma_b)
        cs = {k: v for k, v in c.items() if k != "u_bulk_ref"}
        # constant flow rate: hold the bulk velocity of the reward reference unless cfr_u_bulk is given
        cs["cfr_u_bulk"] = c.get("cfr_u_bulk", float(c.get("u_bulk_ref", U_BULK_REF_DEFAULT)))
        self.solver = ChannelSolver(cs, save_path=c.get("save_path", "./results_jxf_channel"))
        s = self.solver
        self.dtype = s.dtype
        self.Nx, self.Ny, self.Nz = s.cfg["Nx"], s.cfg["Ny"], s.cfg["Nz"]
        self.nu = s.cfg["nu"]
        self.u_tau_nominal = s.d["u_tau"]
        self.dt = s.dt
        if "nsteps" in c:
            self.nsteps = int(c["nsteps"])
        else:
            self.nsteps = max(1, int(round(float(c.get("action_interval", ACTION_INTERVAL_DEFAULT)) / self.dt)))
        self.max_episode_steps = int(c.get("max_episode_steps", 50))
        self.nx_jets = int(c.get("nx_jets", 6))
        self.nz_jets = int(c.get("nz_jets", 4))
        self.jet_walls = str(c.get("jet_walls", "both"))
        if self.jet_walls not in ("both", "bottom"):
            raise ValueError(f"jet_walls must be 'both' or 'bottom', got {self.jet_walls!r}")
        self.n_walls = 2 if self.jet_walls == "both" else 1
        self.n_jets_wall = self.nx_jets * self.nz_jets
        self.n_jets = self.n_walls * self.n_jets_wall
        self.jet_radius = float(c.get("jet_radius", 0.25))
        self.jet_profile = str(c.get("jet_profile", "parabolic"))
        if self.jet_profile not in ("parabolic", "smooth"):
            raise ValueError(f"jet_profile must be 'parabolic' or 'smooth', got {self.jet_profile!r}")
        self.ramp_steps = int(c.get("ramp_steps", 0))
        self.ramp_shape = str(c.get("ramp_shape", "tanh"))
        if self.ramp_shape not in ("tanh", "linear"):
            raise ValueError(f"ramp_shape must be 'tanh' or 'linear', got {self.ramp_shape!r}")
        self.jet_amplitude = float(c.get("jet_amplitude", 1.0))
        self.jet_gain = float(c["jet_gain"]) if "jet_gain" in c else self.jet_amplitude * self.u_tau_nominal
        self.obs_yplus = float(c.get("obs_yplus", 15.0))
        self.reward_type = str(c.get("reward", "cf"))
        if self.reward_type not in ("cf", "ratio", "neg_tau"):
            raise ValueError(f"reward must be 'cf', 'ratio' or 'neg_tau', got {self.reward_type!r}")
        self.tau_ref = float(c.get("tau_ref", TAU_REF_DEFAULT))
        # exact zero net mass flux per wall and solver step (default; False = zero net velocity flux only)
        self.mass_znmf = bool(c.get("mass_znmf", True))
        self.drag_estimate = str(c.get("drag_estimate", "momentum"))
        if self.drag_estimate not in ("momentum", "first_cell"):
            raise ValueError(f"drag_estimate must be 'momentum' or 'first_cell', got {self.drag_estimate!r}")
        self.u_bulk_ref = float(c.get("u_bulk_ref", U_BULK_REF_DEFAULT))
        # reference C_f: momentum estimate -> 2 g_x h / U_b,ref^2 (as channel_fd); first cell -> 2 tau_ref / U^2
        tw_ref = self.solver.d["gx"] * (H / 2.0) if self.drag_estimate == "momentum" else self.tau_ref
        self.cf_ref = 2.0 * tw_ref / self.u_bulk_ref**2
        self.power_config = PowerConfig.from_config(c)
        self.power_sampling = self.power_config.resolve_sampling("mean")
        self._power_ref = 0.5 * self.u_bulk_ref**3 * LX * LZ * self.n_walls  # as channel_fd
        self.cfr = s.cfg["driving"] == "cfr"
        self._setup_jets()
        self._setup_observation()
        self.initial_field_index = c.get("initial_field_index", 0)
        self._q_library = self._initial_primitives(c)
        self._q0 = self._q_library[0] if self._q_library else None

        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(self.n_jets,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(self.n_jets,), dtype=np.float32)

        sm = s.sim_manager
        calls = s.calls  # carries the custom-forcing body force for driving="cpg_custom"
        nh = s.nh
        dy_s = float(s.yc[0])
        dy_n = float(H - s.yc[-1])
        mu = self.nu
        labels = self._labels  # (n_jets_wall, nx, nz)
        area = (LX / self.Nx) * (LZ / self.Nz)
        power_ref = self._power_ref

        def wall_terms(vn, p_wall, rho_wall):
            """Point terms of one wall (``vn`` into the fluid): ``pi_p = v_n (p - <p>)``, ``pi_k = rho v_n^3 / 2``."""
            return vn * (p_wall - jnp.mean(p_wall)), 0.5 * rho_wall * vn**3

        dyc_ = jnp.asarray(np.diff(s.yf), self.dtype)

        cfr = self.cfr

        def step_diag(b, mlp, v_s, v_n):
            b = sm._do_integration_step(b, s._cfp, mlp, calls)[0]
            q = b.simulation_buffers.material_fields.primitives[:, nh:-nh, nh:-nh, nh:-nh]
            u = q[1]
            tau_s = mu * jnp.mean(u[:, 0, :]) / dy_s
            tau_n = mu * jnp.mean(u[:, -1, :]) / dy_n
            terms = (
                wall_terms(v_s, q[4, :, 0, :], q[0, :, 0, :]),  # blowing at the bottom: +y
                wall_terms(-v_n, q[4, :, -1, :], q[0, :, -1, :]),
            )
            # signed power per jet footprint; the cost forms per wall cell, pressure and kinetic terms separate
            per_jet = jnp.concatenate([jnp.einsum("xz,jxz->j", pp + pk, labels) for pp, pk in terms])
            per_jet = per_jet * (area / power_ref)
            pi_p = jnp.concatenate([pp.ravel() for pp, _ in terms])
            pi_k = jnp.concatenate([pk.ravel() for _, pk in terms])
            forms = jnp.stack(
                [
                    jnp.sum(pi_p + pi_k),
                    jnp.sum(jnp.clip(pi_p, 0.0, None) + jnp.clip(pi_k, 0.0, None)),
                    jnp.sum(jnp.abs(pi_p) + jnp.abs(pi_k)),
                ]
            ) * (area / power_ref)
            m = jnp.sum(jnp.mean(q[0] * u, axis=(0, 2)) * dyc_) / H  # bulk x-momentum
            # momentum source per unit volume of this step: the mass-flow PID force (CFR), else unused (CPG)
            fx = jnp.asarray(s.mass_flow_force(b), q.dtype) if cfr else jnp.zeros((), q.dtype)
            return b, jnp.stack([tau_s, tau_n]), per_jet, forms, jnp.stack([m, fx])

        self._step_diag = jax.jit(step_diag, donate_argnums=(0,))

        mass_znmf = self.mass_znmf
        jet_mask = jnp.asarray(np.asarray(self._profiles).sum(axis=0) > 0.0, self.dtype)  # union of jet footprints

        def znmf_mass(bb, ws, wn):
            """Exact zero net MASS flux per wall at the start of each solver step: the face mass flux of the wall is
            rho_1 v (rho_1 = first-cell density, mirrored ghost), so a uniform correction over the jet footprints,
            c = sum(rho_1 v) / sum(rho_1 mask), makes sum(rho_1 (v - c mask)) = 0. Velocity ZNMF alone lets the
            compressible domain gain mass when blowing cells are denser than sucking ones."""
            rho = bb.simulation_buffers.material_fields.primitives[0, nh:-nh, nh:-nh, nh:-nh]
            out = []
            for v, r1 in ((ws, rho[:, 0, :]), (wn, rho[:, -1, :])):
                out.append(v - jet_mask * jnp.sum(r1 * v) / jnp.sum(r1 * jet_mask))
            return out

        def rollout(b, vp_s, vp_n, v_s, v_n, frac):
            """All solver steps of one action interval in one compiled scan; the wall velocity of step i is
            v_prev + frac[i] (v - v_prev) (frac = 1 everywhere without a ramp)."""

            def body(bb, f):
                ws, wn = vp_s + f * (v_s - vp_s), vp_n + f * (v_n - vp_n)
                if mass_znmf:
                    ws, wn = znmf_mass(bb, ws, wn)
                bb, tau, pj, fm, m = step_diag(bb, s.ml_parameters(ws, wn), ws, wn)
                return bb, (tau, pj, fm, m)

            return jax.lax.scan(body, b, frac)

        self._rollout = jax.jit(rollout, donate_argnums=(0,))
        frac = np.ones(self.nsteps)
        for i in range(min(self.ramp_steps, self.nsteps)):
            frac[i] = self._ramp_fraction((i + 1) / self.ramp_steps)
        self._frac = jnp.asarray(frac, dtype=self.dtype)

        def observe(b):
            q = b.simulation_buffers.material_fields.primitives[:, nh:-nh, nh:-nh, nh:-nh]
            u = q[1]
            obs = u[self._obs_ix, self._j_obs_s, self._obs_iz]
            if self.n_walls == 2:
                obs = jnp.concatenate([obs, u[self._obs_ix, self._j_obs_n, self._obs_iz]])
            rho = q[0]
            dyc = jnp.asarray(np.diff(s.yf), q.dtype)
            ub = jnp.sum(jnp.mean(rho * u, axis=(0, 2)) * dyc) / H
            c = jnp.sqrt(s.cfg["gamma"] * q[4] / rho)
            ma = jnp.max(jnp.sqrt(q[1] ** 2 + q[2] ** 2 + q[3] ** 2) / c)
            rho_b = jnp.sum(jnp.mean(rho, axis=(0, 2)) * dyc) / H
            return obs, ub, ma, jnp.all(jnp.isfinite(q)), rho_b

        self._observe = jax.jit(observe)
        self._jnp = jnp
        self.buffers = None
        self.t = 0.0
        self.n_actions = 0

    # ------------------------------------------------------------------
    def _setup_jets(self):
        s = self.solver
        xc, zc = jet_centres(self.nx_jets, self.nz_jets)
        X, Z = np.meshgrid(s.xc, s.zc, indexing="ij")
        prof = np.zeros((self.n_jets_wall, self.Nx, self.Nz))
        for i in range(self.nx_jets):
            for k in range(self.nz_jets):
                dx = np.abs(X - xc[i])
                dz = np.abs(Z - zc[k])
                dx = np.minimum(dx, LX - dx)
                dz = np.minimum(dz, LZ - dz)
                f = np.clip(1.0 - (dx**2 + dz**2) / self.jet_radius**2, 0.0, None)
                prof[i * self.nz_jets + k] = f**2 if self.jet_profile == "smooth" else f
        integral = prof.sum(axis=(1, 2))
        if np.any(integral <= 0):
            raise ValueError("a jet footprint contains no cell centre: increase jet_radius or the resolution")
        self._profiles_np = prof
        self._profiles = self._as(prof)
        self._integral = self._as(integral)
        self._labels = self._as((prof > 0).astype(float))
        self._xc_idx = np.clip(np.floor(xc / (LX / self.Nx)).astype(int), 0, self.Nx - 1)
        self._zc_idx = np.clip(np.floor(zc / (LZ / self.Nz)).astype(int), 0, self.Nz - 1)

    def _setup_observation(self):
        s = self.solver
        y_obs = self.obs_yplus * self.nu / self.u_tau_nominal
        self._j_obs_s = int(np.argmin(np.abs(s.yc - y_obs)))
        self._j_obs_n = int(np.argmin(np.abs((H - s.yc) - y_obs)))
        self.y_obs = float(s.yc[self._j_obs_s])
        ix, iz = np.meshgrid(self._xc_idx, self._zc_idx, indexing="ij")
        self._obs_ix = ix.ravel()
        self._obs_iz = iz.ravel()

    def _as(self, a):
        import jax.numpy as jnp

        return jnp.asarray(a, dtype=self.solver.dtype)

    def _initial_primitives(self, c):
        """The initial fields: ``[]`` (laminar) or a list of primitive arrays (one unless the hub library is used)."""
        s = self.solver
        idx = self.initial_field_index
        if not (idx == "random" or (isinstance(idx, (int, np.integer)) and not isinstance(idx, bool) and idx >= 0)):
            raise ValueError(f"initial_field_index must be an integer >= 0 or 'random', got {idx!r}")
        if c.get("initial_condition", "turbulent") == "laminar":
            return []
        if idx != 0 and ("initial_field" in c or "fd_initial_field_dir" in c):
            raise ValueError(
                "initial_field_index selects from the hub data (not with initial_field / fd_initial_field_dir)"
            )
        if "initial_field" in c:
            fields = [np.load(c["initial_field"])["q"]]
        elif "fd_initial_field_dir" in c:
            fields = [interpolate_fd_field(c["fd_initial_field_dir"], s)]
        else:
            from hydrogym.data_manager import HFDataManager

            dm = HFDataManager(
                repo_id=c.get("hf_repo_id", "dynamicslab/HydroGym-environments"),
                local_fallback_dir=c.get("local_fallback_dir"),
                use_clean_cache=c.get("use_clean_cache", True),
                fallback_profile="JAXFLUIDS",
                token=c.get("hf_token"),
                revision=c.get("hf_revision"),
            )
            root = dm.get_environment_path(ENVIRONMENT_NAME)
            paths = [os.path.join(root, "initial_field.npz")]
            if idx != 0:  # the library: initial_field.npz, then initial_fields/*.npz in name order
                paths += sorted(glob.glob(os.path.join(root, "initial_fields", "*.npz")))
                if idx != "random":
                    if idx >= len(paths):
                        raise ValueError(f"initial_field_index {idx}: the hub data hold {len(paths)} fields")
                    paths = [paths[idx]]
            fields = [np.load(p)["q"] for p in paths]
        expect = (5, self.Nx, self.Ny, self.Nz)
        for q in fields:
            if q.shape != expect:
                raise ValueError(f"initial field has shape {q.shape}, the environment expects {expect}")
        dt = np.float64 if s.cfg["dtype"] == "float64" else np.float32
        return [q.astype(dt) for q in fields]

    # ------------------------------------------------------------------
    def _ramp_fraction(self, s: float) -> float:
        """Fraction 0 -> 1 of the change of wall velocity at ramp progress ``s`` in (0, 1]."""
        if self.ramp_shape == "linear":
            return s
        k = 3.0  # tanh(3) = 0.995: normalised so that the ramp starts at 0 and ends at 1 exactly
        return 0.5 * (math.tanh(k * (2.0 * s - 1.0)) / math.tanh(k) + 1.0)

    def jet_wall_velocities(self, action):
        """Wall-normal velocities ``(v_south, v_north)``, each ``(Nx, Nz)``, in ``+y``, for ``action``."""
        jnp = self._jnp
        a = jnp.asarray(action, dtype=self.dtype).reshape(self.n_walls, self.n_jets_wall)
        a = a - (jnp.sum(a * self._integral, axis=1, keepdims=True) / jnp.sum(self._integral))
        w = self.jet_gain * jnp.einsum("wj,jxz->wxz", a, self._profiles)
        v_s = -w[0]  # suction at the bottom wall: fluid leaves through y = 0
        v_n = w[1] if self.n_walls == 2 else jnp.zeros_like(w[0])
        return v_s, v_n

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if len(self._q_library) > 1:  # initial_field_index="random"
            self._q0 = self._q_library[int(self.np_random.integers(len(self._q_library)))]
        q0 = None if self._q0 is None else self._jnp.asarray(self._q0)
        self.buffers = self.solver.initialize(q0)
        self.t = 0.0
        self.n_actions = 0
        self._v_prev = self.solver.zero_wall()
        obs, ub, ma, ok, rho_b = self._observe(self.buffers)
        self._m_last, self._rho_b = float(ub), float(rho_b)
        return np.asarray(obs, dtype=np.float32), {"bulk_velocity": float(ub), "mach_max": float(ma)}

    def step(self, action):
        if self.buffers is None:
            raise RuntimeError("call reset() before step()")
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        v_s, v_n = self.jet_wall_velocities(action)
        vp_s, vp_n = self._v_prev
        b, (taus, pjs, fms, ms) = self._rollout(self.buffers, vp_s, vp_n, v_s, v_n, self._frac)
        self.buffers = b
        self._v_prev = (v_s, v_n)
        self.t += self.nsteps * self.dt
        self.n_actions += 1
        taus = np.asarray(taus, dtype=np.float64)  # (nsteps, 2)
        pjs = np.asarray(pjs, dtype=np.float64)  # (nsteps, 2 * n_jets_wall)
        if self.n_walls == 1:
            pjs = pjs[:, : self.n_jets_wall]
        obs, ub, ma, ok, _ = self._observe(b)
        ok = bool(ok)
        tau_end = taus[-1, :2].mean() if self.n_walls == 2 else taus[-1, 0]
        tau_mean = taus.mean(axis=0).mean() if self.n_walls == 2 else taus[:, 0].mean()
        ms = np.asarray(ms, dtype=np.float64)  # (nsteps, 2): bulk momentum, mass-flow force (CFR)
        force = ms[:, 1] if self.cfr else None
        tau_m, cf_m, ub_m = momentum_drag(
            self._m_last, ms[:, 0], self.dt, self._rho_b, self.solver.d["gx"], force_steps=force
        )
        self._m_last = float(ms[-1, 0])
        if self.drag_estimate == "momentum":
            cf_steps = cf_m
        else:  # first-cell estimate of the walls with jets
            t_fc = taus.mean(axis=1) if self.n_walls == 2 else taus[:, 0]
            cf_steps = 2.0 * t_fc / ub_m**2
        cf_mean = float(np.mean(cf_steps))
        if self.reward_type == "cf":
            reward = 1.0 - cf_mean / self.cf_ref
        elif self.reward_type == "ratio":
            reward = self.tau_ref / tau_end
        else:
            reward = -tau_end
        fms = np.asarray(fms, dtype=np.float64)  # (nsteps, 3): signed, positive, abs of every solver step
        per_jet = pjs.mean(axis=0) if self.power_sampling == "mean" else pjs[-1]
        f = fms.mean(axis=0) if self.power_sampling == "mean" else fms[-1]
        forms = {"signed": float(f[0]), "positive": float(f[1]), "abs": float(f[2])}
        reward = float(self.power_config.apply(float(reward), forms))
        cf = cf_mean
        info = {
            "wall_shear_stress_momentum": float(np.mean(tau_m)),
            "driving_force": float(np.mean(force)) if self.cfr else self._rho_b * self.solver.d["gx"],
            "skin_friction": cf_mean,
            "wall_shear_stress": float(tau_end),
            "wall_shear_stress_mean": float(tau_mean),
            "wall_shear_stress_bottom": float(taus[-1, 0]),
            "wall_shear_stress_top": float(taus[-1, 1]),
            "obs_yplus": float(math.sqrt(max(tau_end, 0.0)) * self.y_obs / self.nu),
            "bulk_velocity": float(ub),
            "mach_max": float(ma),
            "time": self.t,
            **power_info(
                per_jet,
                sampling=self.power_sampling,
                forms=forms,
                drag_coefficient=cf,
                objective={"wss": float(tau_end)},
            ),
        }
        terminated = not ok
        if terminated:
            reward = 0.0
        truncated = self.n_actions >= self.max_episode_steps
        return np.asarray(obs, dtype=np.float32), reward, terminated, truncated, info

    def initial_primitives(self):
        return self._q0
