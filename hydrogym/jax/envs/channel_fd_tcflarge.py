"""Finite-difference channel with the actuation of HydroGym's ``TCFlarge_3D_Re207`` (one actuator per wall cell).

Environment name (data folder on the environment hub): ``TCFFinDiff_3D_Re180``.

``ChannelFlowFDTCFlargeEnv`` is the channel of :class:`hydrogym.jax.envs.channel_fd.ChannelFlowFDEnv` (same
geometry ``2 pi x pi x 2``, ``Re_tau = 180``, constant pressure gradient, numerics and initial field) with the
actuators, sensors, reward, action interval and agent structure of the Nek5000 channel ``TCFlarge_3D_Re207``, on both
walls (the top wall is the mirror image of the bottom wall, so that one shared policy sees the same physics on both
walls).

Setup
-----
* Actuators: one per wall cell of each wall (``2 Nx Ny`` agents, bottom wall first, cells in row-major ``(x, y)``
  order). The action ``a`` of an agent is clipped to ``[-1, 1]`` and gives the wall-normal velocity
  ``v_n = A a`` into the fluid (positive = blowing, as ``uy = a`` at the bottom wall of TCFlarge), ``A =
  actuator_amplitude`` (default 1) times the nominal friction velocity ``sqrt(g_x H / 2)``. The mean of each wall is
  subtracted (zero net mass flux per wall). The wall velocity is held over the action interval. ``action_smoothing = k``
  (odd, default 1 = per cell as in TCFlarge) replaces the clipped actions of each wall by their periodic ``k x k`` box
  average before the scaling, as the option of the same name of the JAX-Fluids channel.
* Action interval: ``action_dt_plus`` (default 0.67, as TCFlarge's 13 steps of ``dt = 4e-3``) in viscous units of the
  nominal friction velocity, advanced in ``substeps`` (default 3: Courant number about 0.5 without and up to about 1
  with actuation) solver steps of fixed size.
* Observation: per agent ``[u', v_n'] / u_tau`` at the wall distance ``obs_yplus`` (default 15) above its cell (the
  cell-centre plane closest to it), where ``'`` removes the mean of that plane; ``v_n'`` points into the fluid (its sign
  is flipped at the top wall). Shape ``(n_agents, 2)``.
* Reward (the same for every agent): ``1 - R / R_ref``, where ``R`` is the mean over the solver steps of the interval
  (``reward_average="mean"``, default; ``"legacy"``: the running mean of TCFlarge's ``drl_reward.f``, ``R_1 = r_1``,
  ``R_i = (i R_{i-1} + r_i) / (i + 1)``, which puts half the weight on the first of three steps) of ``r_i`` = the
  skin-friction coefficient ``2 tau_w / U_b^2`` of the step (``reward_quantity="cf"``, default; ``R_ref = 2
  tau_ref_drag / u_bulk_ref^2``) or the plane-mean wall shear stress ``tau_w`` (``"tau"``; ``R_ref = tau_ref_drag``;
  ``tau_ref_drag`` is ``g_x h`` for the momentum estimate and ``tau_ref`` for the first-cell one), ``tau_w`` averaged
  over the two walls. TCFlarge runs at constant flow rate, where both are the same; this channel is driven by a
  constant pressure gradient, which fixes the long-time mean wall shear, so a drag reduction shows as a rise of
  ``U_b`` and only ``"cf"`` measures it. ``tau_w`` of a step is taken from the mean momentum balance
  ``tau_w = h (g_x - dU_b/dt)`` (``drag_estimate="momentum"``, default; exact for the discrete scheme, so it includes
  the momentum carried through the wall by the transpiration) or from the first cell, ``nu <u>(z_1) / z_1``
  (``"first_cell"``), which underestimates the drag under strong per-cell actuation (by 4 % for opposition control
  and 15 % for ``sign(u')`` at one friction velocity).
* Episode: ``max_actions`` (default 2500) actions; the episode ends early if the Courant number exceeds
  ``max_courant`` (default 1.5) or the velocity is not finite.
* Initial state (default): one of the six developed fields of the environment data, picked uniformly at random at
  every reset with the reset key (deterministic for a given key/seed); ``initial_field_library`` may name another
  ``.npz`` file with arrays ``U``, ``V``, ``W`` of shape ``(N, Nx, Ny, Nz)``, or select the single stored field
  (``initial_field_library=None``). Without ``initial_field_dir`` both come from the data of
  ``TCFFinDiff_3D_Re180`` on the environment hub (or ``local_fallback_dir``): ``initial_field/`` and
  the library of six developed fields ``lib_fields.npz``.
* Actuation power (``hydrogym.power``): per wall cell ``pi_p = v_n (p_w - <p_w>)``, ``pi_k = v_n^3 / 2`` with the
  pressure ``p_w`` of the first cell (mean taken over each wall, the zero-net-mass-flux group), weighted by the cell
  face area; the forms follow ``transpiration_forms`` and are normalised like the drag (``U_b^3 Lx Ly / 2`` per wall);
  ``power_sampling`` ``"mean"`` over the solver steps of the interval.

:class:`ChannelFDTCFlargeGymEnv` wraps the environment as a ``gymnasium.Env`` with flat observations
``(2 n_agents,)`` and actions ``(n_agents,)``.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import chex
import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
from gymnax.environments import spaces

from hydrogym.jax.envs.channel_fd import (
    TAU_REF_BOTH_DEFAULT,
    ChannelFDEnvParams,
    ChannelFDEnvState,
    ChannelFlowFDEnv,
)
from hydrogym.jax.solvers.channel_fd import ChannelFDState
from hydrogym.jax.utils.power import power_info_jax
from hydrogym.power import transpiration_forms

ENVIRONMENT_NAME = "TCFFinDiff_3D_Re180"
LIBRARY_FILE = "lib_fields.npz"  # library of developed initial fields in the environment data


def legacy_running_mean(r: jnp.ndarray) -> jnp.ndarray:
    """Running mean of TCFlarge's ``drl_reward.f``: ``R_1 = r_1``, ``R_i = (i R_{i-1} + r_i) / (i + 1)``.

    For ``n`` samples this is ``(2 r_1 + r_2 + ... + r_n) / (n + 1)``.
    """
    n = r.shape[0]
    return (r[0] + jnp.sum(r)) / (n + 1)


class ChannelFlowFDTCFlargeEnv(ChannelFlowFDEnv):
    """Finite-difference channel with TCFlarge actuation (see the module docstring).

    ``env_config`` keys in addition to those of :class:`ChannelFlowFDEnv` (geometry, numerics, ``obs_yplus``,
    ``tau_ref``, ``u_bulk_ref``, ``initial_condition``, power options): ``actuator_amplitude`` (1.0, in nominal
    friction velocities), ``action_dt_plus`` (0.67), ``substeps`` (3), ``max_actions`` (2500), ``max_courant`` (1.5),
    ``action_smoothing`` (1), ``reward_average`` (``"mean"`` or ``"legacy"``), ``reward_quantity`` (``"cf"`` or
    ``"tau"``), ``drag_estimate`` (``"momentum"`` or ``"first_cell"``), ``initial_field_library`` (``"package"``,
    default: the library of six fields of the environment data, one drawn per reset with the reset key; ``None``: the
    single stored field; or the path of an ``.npz`` file), and the data options
    ``hf_repo_id``, ``hf_revision``, ``hf_token``, ``cache_dir``, ``local_fallback_dir``, ``use_clean_cache``. The jet
    options of the parent are ignored.
    """

    def __init__(self, env_config: Optional[Dict] = None):
        c = dict(env_config or {})
        self.actuator_amplitude = float(c.get("actuator_amplitude", 1.0))
        self.action_dt_plus = float(c.get("action_dt_plus", 0.67))
        self.substeps = int(c.get("substeps", 3))
        self.max_actions = int(c.get("max_actions", 2500))
        self.max_courant = float(c.get("max_courant", 1.5))
        # deviation from TCFlarge (off by default; as in the JAX-Fluids channel): k x k periodic box average of each
        # wall's clipped cell actions before the scaling and the zero-net-mass-flux correction (k odd; 1 = per cell)
        self.action_smoothing = int(c.get("action_smoothing", 1))
        if self.action_smoothing < 1 or self.action_smoothing % 2 == 0:
            raise ValueError(f"action_smoothing must be an odd integer >= 1, got {self.action_smoothing!r}")
        self.reward_average = str(c.get("reward_average", "mean"))
        if self.reward_average not in ("legacy", "mean"):
            raise ValueError(f"reward_average must be 'legacy' or 'mean', got {self.reward_average!r}")
        self.reward_quantity = str(c.get("reward_quantity", "cf"))
        if self.reward_quantity not in ("tau", "cf"):
            raise ValueError(f"reward_quantity must be 'tau' or 'cf', got {self.reward_quantity!r}")
        self.drag_estimate = str(c.get("drag_estimate", "momentum"))
        if self.drag_estimate not in ("momentum", "first_cell"):
            raise ValueError(f"drag_estimate must be 'momentum' or 'first_cell', got {self.drag_estimate!r}")
        if c.get("jet_walls", "both") != "both":
            raise ValueError("the TCFlarge actuation uses both walls (jet_walls='both')")
        c["jet_walls"] = "both"
        c["nsteps"] = self.substeps
        c["max_steps_in_episode"] = self.max_actions * self.substeps
        c.setdefault("tau_ref", TAU_REF_BOTH_DEFAULT)
        # Initial fields from the environment hub: the data folder of this environment holds the stored field
        # (initial_field/) and the library of developed fields (lib_fields.npz). Default ("package"): one field of
        # that library per reset, unless initial_field_dir is given; initial_field_library=None keeps the single
        # stored field; a path selects another library.
        lib = c.get("initial_field_library", "package")
        if c.get("initial_condition", "turbulent") == "turbulent" and "initial_field_dir" not in c:
            pkg = Path(self._environment_path(c))
            c["initial_field_dir"] = str(pkg / "initial_field")
            if lib == "package":
                if (pkg / LIBRARY_FILE).exists():
                    lib = str(pkg / LIBRARY_FILE)
                else:
                    warnings.warn(f"{pkg} has no {LIBRARY_FILE}: every reset starts from the single stored field")
                    lib = None
        if lib == "package":
            lib = None
        super().__init__(c)
        self.U_lib = self.V_lib = self.W_lib = None
        if lib is not None:
            d = np.load(str(lib))
            self.U_lib = jnp.asarray(d["U"], dtype=self.dtype)
            self.V_lib = jnp.asarray(d["V"], dtype=self.dtype)
            self.W_lib = jnp.asarray(d["W"], dtype=self.dtype)
            if self.U_lib.ndim != 4 or self.U_lib.shape[1:] != self.solver.shape:
                raise ValueError(
                    f"initial_field_library holds fields of shape {self.U_lib.shape}, "
                    f"expected (N, *{self.solver.shape})"
                )
            self.initial_condition = "turbulent"
        self.n_initial_fields = 1 if self.U_lib is None else int(self.U_lib.shape[0])

    @staticmethod
    def _environment_path(c: Dict) -> str:
        """Local folder of the environment data (``environment_name``, default ``ENVIRONMENT_NAME``) from the
        environment hub or ``local_fallback_dir``."""
        from hydrogym.data_manager import HFDataManager

        dm = HFDataManager(
            repo_id=c.get("hf_repo_id", "dynamicslab/HydroGym-environments"),
            cache_dir=c.get("cache_dir"),
            local_fallback_dir=c.get("local_fallback_dir"),
            use_clean_cache=c.get("use_clean_cache", True),
            fallback_profile="JAX",
            token=c.get("hf_token"),
            revision=c.get("hf_revision"),
        )
        return dm.get_environment_path(c.get("environment_name", ENVIRONMENT_NAME))

    # ------------------------------------------------------------------
    # setup (replaces the jets of the parent)
    # ------------------------------------------------------------------
    def _setup_jets(self):
        s = self.solver
        self.u_tau_nominal = math.sqrt(s.gx * self.cfg.lz / 2.0)
        self.actuator_gain = self.actuator_amplitude * self.u_tau_nominal
        self.n_agents_wall = self.Nx * self.Ny
        self.n_agents = 2 * self.n_agents_wall
        self.n_jets = self.n_agents  # the parent's spaces and parameters use n_jets
        self.action_dt = self.action_dt_plus * self.cfg.nu / self.u_tau_nominal**2
        self.dt_fixed = self.action_dt / self.substeps

    def _setup_observation(self):
        s = self.solver
        y_obs = self.obs_yplus * self.cfg.nu / self.u_tau_nominal
        self.k_obs = int(np.argmin(np.abs(s.zc - y_obs)))
        self.z_obs = float(s.zc[self.k_obs])
        self.k_obs_top = int(np.argmin(np.abs((self.cfg.lz - s.zc) - y_obs)))

    # ------------------------------------------------------------------
    # actuators and sensors
    # ------------------------------------------------------------------
    def wall_normal_velocity(self, action):
        """Velocity into the fluid ``v_n`` of every wall cell, shape ``(2, Nx, Ny)`` (bottom, top): clipped action
        (optionally box-averaged over ``action_smoothing`` x ``action_smoothing`` cells) times the amplitude, minus the
        mean of each wall."""
        a = jnp.clip(jnp.asarray(action, dtype=self.dtype).reshape(2, self.Nx, self.Ny), -1.0, 1.0)
        k = self.action_smoothing
        if k > 1:
            acc = jnp.zeros_like(a)
            for di in range(-(k // 2), k // 2 + 1):
                for dj in range(-(k // 2), k // 2 + 1):
                    acc = acc + jnp.roll(a, (di, dj), axis=(1, 2))
            a = acc / k**2
        v = self.actuator_gain * a
        return v - jnp.mean(v, axis=(1, 2), keepdims=True)

    def jet_wall_velocities(self, action):
        """Wall-normal velocities ``(w_bottom, w_top)`` in the solver's ``z`` direction."""
        vn = self.wall_normal_velocity(action)
        return vn[0], -vn[1]

    def get_obs(self, state: ChannelFDEnvState, params: ChannelFDEnvParams, key=None) -> chex.Array:
        """``[u', v_n'] / u_tau`` at the sensing plane above every wall cell, shape ``(n_agents, 2)``."""

        def fluct(f):
            return f - jnp.mean(f)

        ub = fluct(state.U[:, :, self.k_obs]).ravel()
        vb = fluct(state.W[:, :, self.k_obs]).ravel()
        ut = fluct(state.U[:, :, self.k_obs_top]).ravel()
        vt = -fluct(state.W[:, :, self.k_obs_top]).ravel()
        obs = jnp.stack([jnp.concatenate([ub, ut]), jnp.concatenate([vb, vt])], axis=1)
        return obs / self.u_tau_nominal

    # ------------------------------------------------------------------
    # gymnax interface
    # ------------------------------------------------------------------
    @property
    def name(self) -> str:
        return "ChannelFlowFDTCFlargeEnv"

    def observation_space(self, params: Optional[ChannelFDEnvParams] = None) -> spaces.Box:
        return spaces.Box(low=-jnp.inf, high=jnp.inf, shape=(self.n_agents, 2))

    def _initial_fields(self, key):
        if self.U_lib is None:
            return super()._initial_fields(key)
        i = jax.random.randint(key, (), 0, self.n_initial_fields)
        return self.U_lib[i], self.V_lib[i], self.W_lib[i]

    def cell_power(self, vn, p_bottom, p_top):
        """Actuation power of every wall cell and its three cost forms (``hydrogym.power``), in drag units.

        Args:
            vn: Velocity into the fluid, shape ``(2, Nx, Ny)`` (bottom, top).
            p_bottom, p_top: Wall pressure (first cell), shape ``(Nx, Ny)``; the mean of each wall is the reference.

        Returns:
            ``(per_cell, forms)``: the signed power of every cell, shape ``(n_agents,)``, and the totals
            ``{"signed", "positive", "abs"}`` formed per cell with the pressure and kinetic terms separate.
        """
        dA = jnp.full((self.n_agents,), self._wall_dA, dtype=self.dtype)
        v = jnp.asarray(vn, dtype=self.dtype).reshape(-1)
        pw = jnp.stack([p_bottom - jnp.mean(p_bottom), p_top - jnp.mean(p_top)]).reshape(-1)
        pi_p = v * pw
        pi_k = 0.5 * v**3
        per_cell = dA * (pi_p + pi_k) / self._power_ref
        forms = {k: f / self._power_ref for k, f in transpiration_forms(pi_p, pi_k, dA, xp=jnp).items()}
        return per_cell, forms

    def _rollout(self, state: ChannelFDEnvState, action: jnp.ndarray):
        """``substeps`` solver steps of fixed size under the constant wall velocity; per-step diagnostics."""
        s = self.solver
        vn = self.wall_normal_velocity(action)
        w_bot, w_top = vn[0], -vn[1]
        st0 = ChannelFDState(state.U, state.V, state.W, state.P, state.dt, state.t)

        def body(st, _):
            ub0 = s.bulk_velocity(st.u)
            st, aux = s.step(st, w_bot=w_bot, w_top=w_top, dt=self.dt_fixed)
            per_cell, forms = self.cell_power(vn, st.p[..., 0] / st.dt, st.p[..., -1] / st.dt)
            tau = s.wall_shear(st.u, "mean")
            ub = s.bulk_velocity(st.u)
            # momentum balance of the channel: dU_b/dt = g_x - tau_eff / h (h = Lz / 2), exact for the discrete scheme
            tau_eff = 0.5 * self.cfg.lz * (s.gx - (ub - ub0) / st.dt)
            finite = jnp.all(jnp.isfinite(st.u))
            return st, (per_cell, forms, tau, tau_eff, ub, aux["courant"], finite)

        body = jax.checkpoint(body)
        return jax.lax.scan(body, st0, None, length=self.substeps)

    def reward_from_steps(self, tau_steps, ub_steps):
        """Reward ``1 - R / R_ref`` and ``R`` from the wall shear and bulk velocity of the steps of an interval."""
        if self.reward_quantity == "tau":
            r_steps, r_ref = tau_steps, self.tau_ref_drag
        else:
            r_steps, r_ref = 2.0 * tau_steps / ub_steps**2, self.cf_ref
        R = legacy_running_mean(r_steps) if self.reward_average == "legacy" else jnp.mean(r_steps)
        return 1.0 - R / r_ref, R

    def step_env(
        self, key: chex.PRNGKey, state: ChannelFDEnvState, action: jnp.ndarray, params: ChannelFDEnvParams
    ) -> Tuple[chex.Array, ChannelFDEnvState, jnp.ndarray, jnp.ndarray, Dict[Any, Any]]:
        """Hold the wall velocity for one action interval; return ``(obs, state, reward, done, info)``."""
        st, steps = self._rollout(state, action)
        per_cell_steps, forms_steps, tau_fc_steps, tau_eff_steps, ub_steps, co, finite = steps
        tau_steps = tau_eff_steps if self.drag_estimate == "momentum" else tau_fc_steps
        reward, R = self.reward_from_steps(tau_steps, ub_steps)
        if self.power_sampling == "mean":
            pick = lambda a: jnp.mean(a, axis=0)  # noqa: E731
        else:
            pick = lambda a: a[-1]  # noqa: E731
        per_cell = pick(per_cell_steps)
        forms = {k: pick(v) for k, v in forms_steps.items()}
        reward = self.power_config.apply(reward, forms)
        failed = jnp.logical_or(jnp.max(co) > self.max_courant, jnp.logical_not(jnp.all(finite)))
        time = state.time + self.substeps
        next_state = ChannelFDEnvState(
            time=time,
            U=st.u,
            V=st.v,
            W=st.w,
            P=st.p,
            dt=st.dt,
            t=st.t,
            terminal=jnp.logical_or(failed, time >= params.max_steps_in_episode),
        )
        obs = self.get_obs(next_state, params, key)
        done = self.is_terminal(next_state, params)
        tau_w = tau_fc_steps[-1]
        u_b = ub_steps[-1]
        info = {
            "discount": self.discount(next_state, params),
            "wall_shear_stress": tau_w,
            "wall_shear_stress_mean": jnp.mean(tau_fc_steps),
            "wall_shear_stress_momentum": jnp.mean(tau_eff_steps),
            "wall_shear_stress_bottom": self.solver.wall_shear(st.u, "bottom"),
            "wall_shear_stress_top": self.solver.wall_shear(st.u, "top"),
            "bulk_velocity": u_b,
            "bulk_velocity_mean": jnp.mean(ub_steps),
            "reward_quantity_mean": R,
            "obs_yplus": jnp.sqrt(tau_w) * self.z_obs / self.cfg.nu,
            "courant": jnp.max(co),
            "failed": failed,
            **power_info_jax(
                per_cell,
                sampling=self.power_sampling,
                forms=forms,
                drag_coefficient=pick(2.0 * tau_steps / ub_steps**2),
                objective={"wss": tau_w},
            ),
        }
        return obs, next_state, reward, done, info


class ChannelFDTCFlargeGymEnv(gym.Env):
    """``gymnasium.Env`` wrapper of :class:`ChannelFlowFDTCFlargeEnv` (environment ``TCFFinDiff_3D_Re180``) with flat
    observations and actions.

    Observation ``(2 n_agents,)`` (the ``(n_agents, 2)`` array flattened row by row: ``[u'_0, v'_0, u'_1, ...]``),
    action ``(n_agents,)``. ``terminated`` is set when the run fails (Courant number above ``max_courant`` or a
    non-finite field), ``truncated`` at the end of the episode. ``info`` holds NumPy copies of the environment info.
    """

    metadata = {"render_modes": []}

    def __init__(self, env_config: Optional[Dict] = None, seed: int = 0):
        self.env = ChannelFlowFDTCFlargeEnv(env_config)
        self.params = self.env.default_params
        n = self.env.n_agents
        self.n_agents = n
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(2 * n,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(n,), dtype=np.float32)
        self._key = jax.random.PRNGKey(seed)
        self._reset = jax.jit(self.env.reset_env)
        self._step = jax.jit(self.env.step_env)
        self._state = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._key = jax.random.PRNGKey(seed)
        self._key, k = jax.random.split(self._key)
        obs, self._state = self._reset(k, self.params)
        return np.asarray(obs, dtype=np.float32).reshape(-1), {}

    def step(self, action):
        self._key, k = jax.random.split(self._key)
        obs, self._state, reward, done, info = self._step(
            k, self._state, jnp.asarray(action, dtype=self.env.dtype), self.params
        )
        failed = bool(info["failed"])
        truncated = bool(done) and not failed
        info = {key: (np.asarray(v) if hasattr(v, "shape") else v) for key, v in info.items()}
        return np.asarray(obs, dtype=np.float32).reshape(-1), float(reward), failed, truncated, info
