"""Unit tests for the TCFlarge-style per-cell actuation of the JAX-Fluids channel (``actuation="tcflarge"``).

Hermetic: 16 x 16 x 16 grid on the CPU, laminar start. Needs ``jaxfluids``.
"""

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("jaxfluids")

from hydrogym.jaxfluids.envs.channel import ChannelFlowJXFEnv  # noqa: E402
from hydrogym.jaxfluids.envs.channel_tcflarge import ChannelFlowJXFTCFlargeEnv  # noqa: E402

CFG = dict(
    Nx=16,
    Ny=16,
    Nz=16,
    tanh=1.5,
    initial_condition="laminar",
    actuation="tcflarge",
    max_episode_steps=2,
    save_path="/tmp/hg_jxf_tcfl_test",
)


@pytest.fixture(scope="module")
def env():
    return ChannelFlowJXFEnv(dict(CFG))


def test_dispatch_spaces_interval(env):
    assert isinstance(env, ChannelFlowJXFTCFlargeEnv)
    assert env.n_agents == 2 * 16 * 16
    assert env.action_space.shape == (512,) and env.observation_space.shape == (1024,)
    assert env.nsteps * env.dt == pytest.approx(env.action_interval, rel=1e-12)
    assert env.action_interval == pytest.approx(0.67 * 1.9e-3 / 0.342**2, rel=1e-3)


def test_znmf_sign_clip(env):
    rng = np.random.default_rng(0)
    a = rng.uniform(-2, 2, env.n_agents)
    vs, vn = (np.asarray(v) for v in env.wall_velocities(a))
    assert abs(vs.mean()) < 1e-6 and abs(vn.mean()) < 1e-6
    assert np.abs(vs).max() <= 2 * env.amplitude * (1 + 1e-6)
    one = np.zeros(env.n_agents)
    one[0] = 1.0  # blowing at the first bottom cell
    vs, vn = (np.asarray(v) for v in env.wall_velocities(one))
    assert vs[0, 0] > 0 and np.all(vn == 0)


def test_reset_step_reward_power(env):
    obs, info = env.reset(seed=0)
    assert obs.shape == (1024,) and np.all(np.isfinite(obs))
    assert env.agent_obs(obs).shape == (512, 2)
    # laminar start: the plane mean is subtracted, so the fluctuations vanish
    assert np.abs(obs).max() < 1e-3
    obs, r, term, trunc, info = env.step(np.zeros(env.n_agents))
    assert np.isfinite(r) and not term
    assert info["actuation_power"] == pytest.approx(0.0, abs=1e-12)
    obs, r, term, trunc, info = env.step(np.random.default_rng(1).uniform(-1, 1, env.n_agents))
    assert trunc and np.isfinite(r)
    s, p, a = info["actuation_power"], info["actuation_power_positive"], info["actuation_power_abs"]
    assert a >= p - 1e-12 and p >= max(s, 0.0) - 1e-12 and a >= abs(s) - 1e-12
    assert len(info["actuation_power_per_actuator"]) == env.n_agents
    assert info["actuation_power"] == pytest.approx(np.sum(info["actuation_power_per_actuator"]), rel=1e-4, abs=1e-12)


def test_reward_cf_option():
    e = ChannelFlowJXFEnv(dict(CFG, reward_quantity="cf", reward_average="mean", drag_estimate="first_cell"))
    e.reset(seed=0)
    _, r, _, _, info = e.step(np.zeros(e.n_agents))
    cf_ref = 2 * e.tau_ref / e.u_bulk_ref**2
    assert r == pytest.approx(1 - info["drag_coefficient"] / cf_ref, rel=1e-5)


def test_cf_default_matches_tau_at_constant_ub(env):
    """Default reward is the C_f form; with U_b = u_bulk_ref it equals the tau form, and zero action gives ~0."""
    assert env.reward_quantity == "cf"
    taus = np.full(5, env.tau_ref * 0.9)
    r_tau = 1 - ((2 * taus[0] + taus[1:].sum()) / 6) / env.tau_ref
    cf = 2 * taus / env.u_bulk_ref**2
    r_cf = 1 - ((2 * cf[0] + cf[1:].sum()) / 6) / (2 * env.tau_ref / env.u_bulk_ref**2)
    assert r_cf == pytest.approx(r_tau, rel=1e-12)


def test_zero_action_reward_zero_at_reference():
    """With the reference C_f equal to the flow's own C_f the zero-action reward is 0 (first-cell, plain mean)."""
    kw = dict(CFG, drag_estimate="first_cell", reward_average="mean")
    e = ChannelFlowJXFEnv(kw)
    e.reset(seed=0)
    _, _, _, _, info = e.step(np.zeros(e.n_agents))
    tau_ref = info["skin_friction"] * e.u_bulk_ref**2 / 2.0
    e2 = ChannelFlowJXFEnv(dict(kw, tau_ref=tau_ref))
    e2.reset(seed=0)
    _, r, _, _, _ = e2.step(np.zeros(e2.n_agents))
    assert abs(r) < 1e-6


def test_momentum_drag_estimate_balances(env):
    """Momentum estimate: tau_w = h (rho_b g - dM/dt); for the accelerating laminar start dM/dt > 0, tau_w < g h."""
    env.reset(seed=0)
    _, r, _, _, info = env.step(np.zeros(env.n_agents))
    g = env.solver.d["gx"]
    assert info["wall_shear_stress_momentum"] < g
    assert r == pytest.approx(1 - (info["skin_friction"]) / (2 * g / env.u_bulk_ref**2), abs=0.2)


def test_action_smoothing_option(env):
    e = ChannelFlowJXFEnv(dict(CFG, action_smoothing=3))
    one = np.zeros(e.n_agents)
    one[0] = 1.0
    vs, vn = (np.asarray(v) for v in e.wall_velocities(one))
    assert np.count_nonzero(np.abs(vs - vs.min()) > 1e-9) == 9  # spread over a 3 x 3 patch (periodic)
    assert abs(vs.mean()) < 1e-7 and np.all(vn == 0)
    with pytest.raises(ValueError):
        ChannelFlowJXFEnv(dict(CFG, action_smoothing=2))


def test_experimental_warning_and_per_cell_default(env):
    assert env.action_smoothing == 1  # per cell by default; smoothing is an experimental option only
    with pytest.warns(UserWarning, match="EXPERIMENTAL"):
        ChannelFlowJXFEnv(dict(CFG))


def test_smoothing_9_keeps_znmf_and_bound():
    e = ChannelFlowJXFEnv(dict(CFG, action_smoothing=9))
    assert e.action_smoothing == 9
    rng = np.random.default_rng(3)
    a = rng.uniform(-3, 3, e.n_agents)  # clipped first
    vs, vn = (np.asarray(v) for v in e.wall_velocities(a))
    for v, part in ((vs, a[: e.n_cells_wall]), (vn, a[e.n_cells_wall :])):
        assert abs(v.mean()) < 1e-6
        m = e.amplitude * np.clip(part, -1, 1).mean()
        assert np.abs(v + m).max() <= e.amplitude * (1 + 1e-6)  # |A a_smoothed| <= A before the ZNMF shift
    assert ChannelFlowJXFEnv(dict(CFG, action_smoothing="none")).action_smoothing == 1


def test_mass_znmf_conserves_mass(env):
    # exact at the start of each solver step; the RK stages see the same v_w with an updated first-cell density, so
    # per-cell +-1 actuation on this coarse grid leaves a small residual, far below velocity-only ZNMF
    assert env.mass_znmf
    drift = {}
    for mz, e in ((True, env), (False, ChannelFlowJXFEnv(dict(CFG, mass_znmf=False)))):
        e.reset(seed=0)
        rho_b0 = float(e._observe(e.buffers)[4])
        rng = np.random.default_rng(5)
        for _ in range(2):
            e.step(rng.choice([-1.0, 1.0], e.n_agents))
        drift[mz] = abs(float(e._observe(e.buffers)[4]) / rho_b0 - 1.0)
    print("mass drift with / without mass_znmf:", drift)
    assert drift[True] < 0.2 * drift[False]
