"""EXPERIMENTAL: JAX-Fluids channel with the actuation of HydroGym's ``TCFlarge_3D_Re207`` (``actuation="tcflarge"``).

The benchmark channel of JAX-Fluids is the 48-jet environment
(:class:`hydrogym.jaxfluids.envs.channel.ChannelFlowJXFEnv`). This per-cell variant is an experimental option: it has
no registered gym id and warns on construction. In the compressible solver the dense wall-plane feedback drives
acoustic waves (the sensors at y+ 15 see their own actuation as a pressure wave within one interval), so feedback laws
such as opposition control, sign(u') or tanh(-60) do not act as in the incompressible per-cell channel
(:mod:`hydrogym.jax.envs.channel_fd_tcflarge`), with or without smoothing of the actions.

Only the actuators, sensors, reward, action interval and agent structure are taken from TCFlarge; the channel
(2 pi x 2 x pi, both walls, Re_tau 180, CPG driving, numerics, initial field) is the one of
:mod:`hydrogym.jaxfluids.envs.channel`.

* Actuators: one agent per wall cell of both walls (``2 Nx Nz`` agents; bottom wall cells row-major in (x, z), then
  the top wall), wall-normal velocity only, uniform over the cell face. Action ``a`` clipped to ``[-1, 1]``;
  optionally (``action_smoothing=k``, odd, default 1 = per cell) each wall's clipped
  actions are replaced by their k x k-cell box average, periodic in x and z (uniform weights 1/k^2);
  ``v_n = A a_smoothed`` with ``A = actuator_amplitude`` nominal friction
  velocities (1); positive = blowing (into the fluid) on both walls; zero net mass flux by subtracting the mean of
  each wall. Then, at the start of every solver step, exact zero net MASS flux per wall (``mass_znmf=True``):
  ``v_n -> (rho_f v_n - <rho_f v_n>) / rho_f`` with the face density ``rho_f`` (first-cell density, or the injection
  density where fluid enters); velocity-ZNMF alone lets the compressible domain gain mass. The periodic box average
  preserves the wall mean, so the velocity-ZNMF correction is the same as without
  smoothing and exact, and ``|A a_smoothed| <= A`` before the ZNMF shift (after it ``|v_n| <= A + |mean|``, as in
  ``channel_fd_tcflarge``). Held over the interval; optional ramp (``ramp_steps``,
  tanh profile) off by default.
* Sensors: ``[u', v_n'] / u_tau`` at the wall distance ``n_s = obs_yplus nu / u_tau`` (y+ 15) above each actuator,
  linear interpolation between the two cell-centre planes around ``n_s``; ``'`` = minus the mean over the sensing
  plane of each wall; ``v_n`` points into the fluid (top wall: ``-v``). Flat observation of ``2 n_agents`` values,
  agent-major (``obs.reshape(n_agents, 2)`` is the shared-policy form).
* Reward: per solver step ``r_i`` = ``C_f = 2 tau_w / (rho_b U_b^2)`` of the same step (``reward_quantity="cf"``,
  default; under CPG the wall shear alone only sees transients) or ``tau_w`` (``"tau"``); ``tau_w`` from the
  x-momentum balance ``h (rho_b g_x - dM/dt)`` (``drag_estimate="momentum"``, default, as ``channel_fd``; reference
  ``g_x h``) or the plane-mean first-cell wall shear of the two walls (``"first_cell"``, biased low under per-cell
  transpiration; reference ``tau_ref``); ``R = (2 r_1 + r_2 + ... + r_n) / (n + 1)`` (TCFlarge's running mean,
  ``reward_average="legacy"``) or the plain mean (``"mean"``); reward ``1 - R / ref`` with ref the uncontrolled
  ``C_f = 2 tau_ref,w / u_bulk_ref^2`` (or ``tau_ref,w``), the same for every agent.
* Interval: ``action_interval`` = 0.67 nu / u_tau^2 = 0.01088 time units (dt+ 0.67); the fixed time step is
  shortened so that an integer number of steps fills the interval exactly.
* Episode: ``max_episode_steps`` actions (2500); ``terminated`` if the Courant number exceeds ``max_courant`` (1.5)
  or a field is not finite.
* Power (on the applied, smoothed wall velocity): per wall cell ``pi_p = v_n (p_w - p_ref)``,
  ``pi_k = v_n^3 / 2`` (incompressible form without the density, as ``channel_fd_tcflarge``), ``p_w`` the first-cell
  pressure, ``p_ref`` the mean wall pressure of that wall; per-actuator ``P_i = dA (pi_p + pi_k) / P_ref``; forms by
  ``transpiration_forms``; ``P_ref = 0.5 U_b^3 L_x L_z n_walls``; mean over the solver steps
  (``power_sampling="mean"``).
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, Optional

import gymnasium as gym
import numpy as np

from hydrogym.jaxfluids.envs.channel import TAU_REF_DEFAULT, U_BULK_REF_DEFAULT, ChannelFlowJXFEnv
from hydrogym.jaxfluids.utils.channel import (
    LX,
    LZ,
    SOLVER_DEFAULTS,
    ChannelSolver,
    H,
    derived,
    fixed_time_step,
    momentum_drag,
)
from hydrogym.power import PowerConfig, power_info


class ChannelFlowJXFTCFlargeEnv(gym.Env):
    """JAX-Fluids channel with TCFlarge-style per-cell actuation (see the module docstring)."""

    metadata = {"render_modes": []}

    def __init__(self, env_config: Optional[Dict[str, Any]] = None):
        warnings.warn(
            "ChannelFlowJXFTCFlargeEnv is EXPERIMENTAL: per-cell (or smoothed) wall transpiration drives acoustic "
            "waves in the compressible solver and does not act as in the incompressible per-cell channel; the "
            "JAX-Fluids channel benchmark is the 48-jet ChannelFlowJXFEnv",
            UserWarning,
            stacklevel=2,
        )
        import jax
        import jax.numpy as jnp

        c = dict(env_config or {})
        self.config = c
        scfg = dict(SOLVER_DEFAULTS)
        # u_bulk_ref of the env is the reward reference; the solver keeps its own (speed of sound u_bulk_ref / Ma_b)
        c_in = {k: v for k, v in c.items() if k != "u_bulk_ref"}
        scfg.update({k: v for k, v in c_in.items() if k in SOLVER_DEFAULTS})
        if scfg["dt"] is None:
            scfg["dt"] = fixed_time_step(scfg)
        nu, u_tau = scfg["nu"], derived(scfg)["u_tau"]
        self.action_interval = float(c.get("action_interval", 0.67 * nu / u_tau**2))
        self.nsteps = max(1, math.ceil(self.action_interval / scfg["dt"] - 1e-9))
        if c.get("driving") == "cfr":  # its momentum-balance reward assumes the constant body force
            raise ValueError("the experimental TCFlarge variant supports only constant-pressure-gradient driving")
        c_solver = dict(c_in, dt=self.action_interval / self.nsteps)
        self.solver = s = ChannelSolver(c_solver, save_path=c.get("save_path", "./results_jxf_channel"))
        self.dt = s.dt
        self.dtype = s.dtype
        self.Nx, self.Ny, self.Nz = s.cfg["Nx"], s.cfg["Ny"], s.cfg["Nz"]
        self.nu, self.u_tau_nominal = nu, u_tau
        self.n_walls = 2
        self.n_cells_wall = self.Nx * self.Nz
        self.n_agents = self.n_walls * self.n_cells_wall
        self.amplitude = float(c.get("actuator_amplitude", 1.0)) * u_tau
        self.obs_yplus = float(c.get("obs_yplus", 15.0))
        self.reward_quantity = str(c.get("reward_quantity", "cf"))
        if self.reward_quantity not in ("tau", "cf"):
            raise ValueError(f"reward_quantity must be 'tau' or 'cf', got {self.reward_quantity!r}")
        self.reward_average = str(c.get("reward_average", "legacy"))
        if self.reward_average not in ("legacy", "mean"):
            raise ValueError(f"reward_average must be 'legacy' or 'mean', got {self.reward_average!r}")
        self.tau_ref = float(c.get("tau_ref", TAU_REF_DEFAULT))
        self.drag_estimate = str(c.get("drag_estimate", "momentum"))
        if self.drag_estimate not in ("momentum", "first_cell"):
            raise ValueError(f"drag_estimate must be 'momentum' or 'first_cell', got {self.drag_estimate!r}")
        self.u_bulk_ref = float(c.get("u_bulk_ref", U_BULK_REF_DEFAULT))
        self.max_episode_steps = int(c.get("max_episode_steps", 2500))
        self.max_courant = float(c.get("max_courant", 1.5))
        self.ramp_steps = int(c.get("ramp_steps", 0))
        # experimental option: k x k periodic box average of each wall's clipped cell actions before scaling and ZNMF
        # (k odd; default "none" = 1 = per-cell actuation as specified)
        sm = c.get("action_smoothing", 1)
        self.action_smoothing = 1 if sm in (None, "none") else int(sm)
        if self.action_smoothing < 1 or self.action_smoothing % 2 == 0:
            raise ValueError(f"action_smoothing must be an odd integer >= 1, got {self.action_smoothing!r}")
        self.power_config = PowerConfig.from_config(c)
        self.power_sampling = self.power_config.resolve_sampling("mean")
        self._power_ref = 0.5 * self.u_bulk_ref**3 * LX * LZ * self.n_walls

        # sensing planes: linear interpolation between the cell centres around n_s (bottom) and H - n_s (top)
        n_s = self.obs_yplus * nu / u_tau
        yc = s.yc
        j0 = int(np.searchsorted(yc, n_s) - 1)
        w1 = float((n_s - yc[j0]) / (yc[j0 + 1] - yc[j0]))
        jt = int(np.searchsorted(yc, H - n_s) - 1)
        wt = float((H - n_s - yc[jt]) / (yc[jt + 1] - yc[jt]))
        self.n_s = n_s

        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(self.n_agents,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(2 * self.n_agents,), dtype=np.float32)

        # reuse the initial-field loader of the jets env (same data, same checks; one field: initial_field.npz)
        self.initial_field_index = 0
        fields = ChannelFlowJXFEnv._initial_primitives(self, c)
        self._q0 = fields[0] if fields else None
        # exact zero net mass flux per wall and solver step (default; False = zero net velocity flux only)
        self.mass_znmf = bool(c.get("mass_znmf", True))
        # optional (needs a JAX-Fluids with a prescribed injection density on the transpiration wall): injected fluid
        # gets the first-cell density of the initial (uncontrolled) field instead of the mirrored current value
        self.injection_density = str(c.get("injection_density", "mirror"))
        if self.injection_density not in ("mirror", "initial"):
            raise ValueError(f"injection_density must be 'mirror' or 'initial', got {self.injection_density!r}")
        if self.injection_density == "initial":
            from hydrogym.jaxfluids.utils.channel import has_injection_density

            if not has_injection_density():
                raise ValueError(
                    "injection_density='initial' needs a JAX-Fluids with a prescribed injection density on "
                    "the transpiration wall (HydroGym patch set for JAX-Fluids)"
                )
            q0 = self._q0 if self._q0 is not None else None
            rs = float(np.mean(q0[0][:, 0, :])) if q0 is not None else 1.0
            rn = float(np.mean(q0[0][:, -1, :])) if q0 is not None else 1.0
            s.injection_density = (jnp.asarray(rs, self.dtype), jnp.asarray(rn, self.dtype))

        sm, calls, nh = s.sim_manager, s.calls, s.nh
        dy_s, dy_n = float(yc[0]), float(H - yc[-1])
        dyc = jnp.asarray(np.diff(s.yf), self.dtype)
        dA = (LX / self.Nx) * (LZ / self.Nz)
        power_ref = self._power_ref
        gamma = s.cfg["gamma"]
        inv_dx, inv_dz = self.Nx / LX, self.Nz / LZ
        inv_dy = jnp.asarray(1.0 / np.diff(s.yf), self.dtype)[None, :, None]
        dt = self.dt

        def interior(b):
            return b.simulation_buffers.material_fields.primitives[:, nh:-nh, nh:-nh, nh:-nh]

        mass_znmf = self.mass_znmf
        rho_inj = s.injection_density if self.injection_density == "initial" else None

        def znmf_mass(bb, vn_s, vn_n):
            # exact zero net MASS flux per wall at the start of each solver step: the face mass flux of the
            # transpiring wall is rho_f v_n (rho_f = first-cell density, or the injection density where fluid enters),
            # so v_n -> (rho_f v_n - <rho_f v_n>) / rho_f. Velocity-ZNMF alone lets the domain gain mass, because
            # blowing cells become denser than sucking ones (compressible near field).
            rho = interior(bb)[0]
            out = []
            for i, (vn, r1) in enumerate(((vn_s, rho[:, 0, :]), (vn_n, rho[:, -1, :]))):
                rf = r1 if rho_inj is None else jnp.where(vn > 0.0, rho_inj[i], r1)
                m = rf * vn
                out.append((m - jnp.mean(m)) / rf)
            return out

        def step_diag(b, ws, wn, vn_s, vn_n):
            if mass_znmf:
                vn_s, vn_n = znmf_mass(b, vn_s, vn_n)
                ws, wn = vn_s, -vn_n
            b = sm._do_integration_step(b, s._cfp, s.ml_parameters(ws, wn), calls)[0]
            q = interior(b)
            rho, u, p = q[0], q[1], q[4]
            tau2 = jnp.stack([nu * jnp.mean(u[:, 0, :]) / dy_s, nu * jnp.mean(u[:, -1, :]) / dy_n])
            ub = jnp.sum(jnp.mean(rho * u, axis=(0, 2)) * dyc) / H
            pis, pks = [], []
            for vn, pw in ((vn_s, p[:, 0, :]), (vn_n, p[:, -1, :])):  # v_n into the fluid on each wall
                pis.append(vn * (pw - jnp.mean(pw)))
                pks.append(0.5 * vn**3)
            pi_p = jnp.concatenate([x.ravel() for x in pis])
            pi_k = jnp.concatenate([x.ravel() for x in pks])
            forms = jnp.stack(
                [
                    jnp.sum(pi_p + pi_k),
                    jnp.sum(jnp.clip(pi_p, 0.0, None) + jnp.clip(pi_k, 0.0, None)),
                    jnp.sum(jnp.abs(pi_p) + jnp.abs(pi_k)),
                ]
            ) * (dA / power_ref)
            return b, (tau2, ub, forms, (pi_p + pi_k) * (dA / power_ref))

        def rollout(b, vp_s, vp_n, vs, vnn, frac):
            # vs, vnn: wall-normal velocity into the fluid (bottom, top); JAX-Fluids wall parameter is +y
            def body(bb, f):
                a_s = vp_s + f * (vs - vp_s)
                a_n = vp_n + f * (vnn - vp_n)
                bb, out = step_diag(bb, a_s, -a_n, a_s, a_n)
                return bb, out

            return jax.lax.scan(body, b, frac)

        self._rollout = jax.jit(rollout, donate_argnums=(0,))
        frac = np.ones(self.nsteps)
        for i in range(min(self.ramp_steps, self.nsteps)):
            x = (i + 1) / self.ramp_steps
            frac[i] = 0.5 * (math.tanh(3.0 * (2.0 * x - 1.0)) / math.tanh(3.0) + 1.0)
        self._frac = jnp.asarray(frac, dtype=self.dtype)

        def observe(b):
            q = interior(b)
            u, v = q[1], q[2]

            def plane(f, j, w):
                return (1.0 - w) * f[:, j, :] + w * f[:, j + 1, :]

            u_b, v_b = plane(u, j0, w1), plane(v, j0, w1)
            u_t, v_t = plane(u, jt, wt), -plane(v, jt, wt)  # v_n into the fluid at the top wall
            o = []
            for uu, vv in ((u_b, v_b), (u_t, v_t)):
                o.append(jnp.stack([(uu - jnp.mean(uu)).ravel(), (vv - jnp.mean(vv)).ravel()], axis=-1))
            obs = jnp.concatenate(o, axis=0) / u_tau  # (n_agents, 2)
            rho = q[0]
            c_s = jnp.sqrt(gamma * q[4] / rho)
            co = dt * jnp.max(
                (jnp.abs(q[1]) + c_s) * inv_dx + (jnp.abs(q[2]) + c_s) * inv_dy + (jnp.abs(q[3]) + c_s) * inv_dz
            )
            ub = jnp.sum(jnp.mean(rho * u, axis=(0, 2)) * dyc) / H
            rho_b = jnp.sum(jnp.mean(rho, axis=(0, 2)) * dyc) / H
            return obs, co, ub, jnp.all(jnp.isfinite(q)), rho_b

        self._observe = jax.jit(observe)
        self._jnp = jnp
        self.buffers = None

    # ------------------------------------------------------------------
    def wall_velocities(self, action):
        """Wall-normal velocities into the fluid ``(v_n bottom, v_n top)``, each ``(Nx, Nz)``: clip, scale, ZNMF."""
        jnp = self._jnp
        a = jnp.clip(jnp.asarray(action, dtype=self.dtype).reshape(2, self.Nx, self.Nz), -1.0, 1.0)
        k = self.action_smoothing
        if k > 1:
            acc = jnp.zeros_like(a)
            for di in range(-(k // 2), k // 2 + 1):
                for dk in range(-(k // 2), k // 2 + 1):
                    acc = acc + jnp.roll(a, (di, dk), axis=(1, 2))
            a = acc / k**2
        v = self.amplitude * a
        v = v - jnp.mean(v, axis=(1, 2), keepdims=True)
        return v[0], v[1]

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        q0 = None if self._q0 is None else self._jnp.asarray(self._q0)
        self.buffers = self.solver.initialize(q0)
        self.t = 0.0
        self.n_actions = 0
        z = self._jnp.zeros((self.Nx, self.Nz), self.dtype)
        self._v_prev = (z, z)
        obs, co, ub, ok, rho_b = self._observe(self.buffers)
        self._m_last, self._rho_b = float(ub), float(rho_b)
        return np.asarray(obs, dtype=np.float32).ravel(), {"bulk_velocity": float(ub), "courant": float(co)}

    def step(self, action):
        if self.buffers is None:
            raise RuntimeError("call reset() before step()")
        vs, vn = self.wall_velocities(np.asarray(action, dtype=np.float64))
        b, (taus2, ubs, forms, per) = self._rollout(self.buffers, *self._v_prev, vs, vn, self._frac)
        taus2 = np.asarray(taus2, dtype=np.float64)  # (nsteps, 2): bottom, top
        taus = taus2.mean(axis=1)
        self.buffers = b
        self._v_prev = (vs, vn)
        self.t += self.nsteps * self.dt
        self.n_actions += 1
        ms = np.asarray(ubs, dtype=np.float64)  # bulk x-momentum <rho u> per step
        gx = self.solver.d["gx"]
        tau_m, cf_m, ub_m = momentum_drag(self._m_last, ms, self.dt, self._rho_b, gx)
        self._m_last = float(ms[-1])
        ubs = ub_m
        if self.drag_estimate == "momentum":
            tau_est, tw_ref = tau_m, gx * (H / 2.0)
        else:
            tau_est, tw_ref = taus, self.tau_ref
        if self.reward_quantity == "tau":
            r, ref = tau_est, tw_ref
        else:
            r, ref = 2.0 * tau_est / (self._rho_b * ubs**2), 2.0 * tw_ref / self.u_bulk_ref**2
        if self.reward_average == "legacy":
            R = (2.0 * r[0] + r[1:].sum()) / (len(r) + 1)
        else:
            R = r.mean()
        reward = 1.0 - R / ref
        forms = np.asarray(forms, dtype=np.float64)
        per = np.asarray(per, dtype=np.float64)
        if self.power_sampling == "mean":
            f, per_act = forms.mean(axis=0), per.mean(axis=0)
        else:
            f, per_act = forms[-1], per[-1]
        fd = {"signed": float(f[0]), "positive": float(f[1]), "abs": float(f[2])}
        reward = float(self.power_config.apply(float(reward), fd))
        obs, co, ub, ok, _ = self._observe(b)
        co, ok = float(co), bool(ok)
        terminated = (not ok) or co > self.max_courant
        truncated = self.n_actions >= self.max_episode_steps
        info = {
            "wall_shear_stress": float(taus[-1]),
            "wall_shear_stress_mean": float(taus.mean()),
            "wall_shear_stress_bottom": float(taus2[:, 0].mean()),
            "wall_shear_stress_top": float(taus2[:, 1].mean()),
            "bulk_velocity": float(ub),
            "bulk_velocity_mean": float(ubs.mean()),
            "wall_shear_stress_momentum": float(tau_m.mean()),
            "skin_friction": float(np.mean(2.0 * tau_est / (self._rho_b * ubs**2))),
            "courant": co,
            "time": self.t,
            **power_info(
                per_act,
                sampling=self.power_sampling,
                forms=fd,
                drag_coefficient=float(np.mean(2.0 * tau_est / (self._rho_b * ubs**2))),
                objective={"wss": float(taus.mean())},
            ),
        }
        return np.asarray(obs, dtype=np.float32).ravel(), reward, terminated, truncated, info

    def agent_obs(self, obs):
        """Shared-policy form ``(n_agents, 2)`` of a flat observation."""
        return np.asarray(obs).reshape(self.n_agents, 2)
