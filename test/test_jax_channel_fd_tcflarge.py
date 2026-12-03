"""Unit tests for hydrogym.jax.envs.channel_fd_tcflarge (finite-difference channel with TCFlarge actuation).

Hermetic: small grids, laminar start or synthetic field files; no Hugging Face Hub access.
"""

import math

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("gymnax")  # the environments are gymnax environments
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from hydrogym.jax.envs.channel_fd import ChannelFlowEnv  # noqa: E402
from hydrogym.jax.envs.channel_fd_tcflarge import (  # noqa: E402
    ChannelFDTCFlargeGymEnv,
    ChannelFlowFDTCFlargeEnv,
    legacy_running_mean,
)

CFG = dict(
    Nx=8,
    Ny=6,
    Nz=16,
    ctanh=0.3,
    initial_condition="laminar",
    dtype="float64",
    max_actions=3,
    perturbation=0.1,
)


@pytest.fixture(scope="module")
def env():
    return ChannelFlowFDTCFlargeEnv(dict(CFG))


def test_layout_interval_and_defaults(env):
    assert env.n_agents == 2 * 8 * 6 and env.n_agents_wall == 48
    p = env.default_params
    assert p.action_dim == 96 and p.nsteps == 3 and p.max_steps_in_episode == 9
    assert env.observation_space(p).shape == (96, 2)
    u_tau = math.sqrt(env.solver.gx * env.cfg.lz / 2.0)
    assert env.action_dt == pytest.approx(0.67 * env.cfg.nu / u_tau**2)
    assert env.dt_fixed == pytest.approx(env.action_dt / 3)
    full = ChannelFlowFDTCFlargeEnv({"initial_condition": "laminar"})
    assert full.n_agents == 2 * 72 * 72 and full.max_actions == 2500
    assert full.action_dt == pytest.approx(0.01088, rel=2e-3)  # dt+ 0.67 with u_tau = 0.342, nu = 1.9e-3
    assert full.actuator_gain == pytest.approx(0.342, rel=1e-3) and full.tau_ref == pytest.approx(0.1161)
    assert full.z_obs * 0.342 / 1.9e-3 == pytest.approx(15.0, abs=0.5)
    assert isinstance(
        ChannelFlowEnv({"initial_condition": "laminar", "actuation": "tcflarge"}), ChannelFlowFDTCFlargeEnv
    )
    with pytest.raises(ValueError):
        ChannelFlowFDTCFlargeEnv(dict(CFG, jet_walls="bottom"))
    with pytest.raises(ValueError):
        ChannelFlowEnv({"initial_condition": "laminar", "actuation": "x"})


def test_wall_velocity_sign_clip_and_zero_net_flux(env):
    a = np.zeros((2, 8, 6))
    a[0, 2, 3] = 1.0
    a[1, 5, 1] = 3.0  # clipped to 1
    vn = np.asarray(env.wall_normal_velocity(a))
    g = env.actuator_gain
    assert vn[0, 2, 3] == pytest.approx(g * (1 - 1 / 48))
    assert vn[1, 5, 1] == pytest.approx(g * (1 - 1 / 48))
    assert vn[0, 0, 0] == pytest.approx(-g / 48)
    assert abs(vn[0].sum()) < 1e-12 and abs(vn[1].sum()) < 1e-12
    w_bot, w_top = env.jet_wall_velocities(a)
    assert float(w_bot[2, 3]) > 0 and float(w_top[5, 1]) < 0  # blowing into the fluid at both walls


def test_action_smoothing_option():
    e = ChannelFlowFDTCFlargeEnv(dict(CFG, action_smoothing=3))
    assert ChannelFlowFDTCFlargeEnv(dict(CFG)).action_smoothing == 1
    one = np.zeros(e.n_agents)
    one[0] = 1.0  # bottom wall, cell (0, 0)
    vn = np.asarray(e.wall_normal_velocity(one))
    assert np.count_nonzero(np.abs(vn[0] - vn[0].min()) > 1e-12) == 9  # spread over a periodic 3 x 3 patch
    g = e.actuator_gain
    assert vn[0, 0, 0] == pytest.approx(g / 9 - g / 48) and vn[0, -1, -1] == pytest.approx(vn[0, 0, 0])
    assert abs(vn[0].sum()) < 1e-12 and np.all(vn[1] == 0)
    with pytest.raises(ValueError):
        ChannelFlowFDTCFlargeEnv(dict(CFG, action_smoothing=2))


def test_observation_fluctuations_and_mirror(env):
    _, st = env.reset_env(jax.random.PRNGKey(0), env.default_params)
    rng = np.random.default_rng(1)
    U = rng.normal(size=env.solver.shape)
    W = rng.normal(size=env.solver.shape)
    st = st.replace(U=jnp.asarray(U), W=jnp.asarray(W))
    obs = np.asarray(env.get_obs(st, env.default_params))
    u_tau = env.u_tau_nominal
    kb, kt = env.k_obs, env.k_obs_top
    assert kt == env.Nz - 1 - kb
    ub = (U[:, :, kb] - U[:, :, kb].mean()).ravel() / u_tau
    vb = (W[:, :, kb] - W[:, :, kb].mean()).ravel() / u_tau
    vt = -(W[:, :, kt] - W[:, :, kt].mean()).ravel() / u_tau
    np.testing.assert_allclose(obs[:48, 0], ub, rtol=1e-12)
    np.testing.assert_allclose(obs[:48, 1], vb, rtol=1e-12)
    np.testing.assert_allclose(obs[48:, 1], vt, rtol=1e-12)
    assert abs(obs[48:, 0].mean()) < 1e-12


def test_legacy_running_mean():
    r = jnp.asarray([3.0, 1.0, 4.0, 1.0, 5.0])
    # Nek5000 drl_reward.f: R_1 = r_1, R_i = (i R_{i-1} + r_i) / (i + 1)
    R = float(r[0])
    for i in range(2, 6):
        R = (i * R + float(r[i - 1])) / (i + 1)
    assert float(legacy_running_mean(r)) == pytest.approx(R)
    assert float(legacy_running_mean(r)) == pytest.approx((2 * 3 + 1 + 4 + 1 + 5) / 6)


def test_cell_power_hand_computed(env):
    vn = np.zeros((2, 8, 6))
    vn[0, 1, 1] = 0.2
    vn[0, 2, 2] = -0.2  # zero net flux on the bottom wall
    pb = np.zeros((8, 6))
    pb[1, 1] = 1.0  # mean 1/48
    pt = np.full((8, 6), 7.0)  # uniform: no pressure term
    per_cell, forms = env.cell_power(jnp.asarray(vn), jnp.asarray(pb), jnp.asarray(pt))
    dA, Pref = env._wall_dA, env._power_ref
    pi_p1, pi_k1 = 0.2 * (1 - 1 / 48), 0.5 * 0.2**3
    pi_p2, pi_k2 = -0.2 * (0 - 1 / 48), 0.5 * (-0.2) ** 3
    per = np.asarray(per_cell)
    assert per[1 * 6 + 1] == pytest.approx(dA * (pi_p1 + pi_k1) / Pref)
    assert per[2 * 6 + 2] == pytest.approx(dA * (pi_p2 + pi_k2) / Pref)
    assert float(forms["signed"]) == pytest.approx(per.sum())
    pos = dA * (pi_p1 + pi_k1 + pi_p2 + 0.0) / Pref  # max(pi_k2, 0) = 0
    ab = dA * (abs(pi_p1) + pi_k1 + abs(pi_p2) + abs(pi_k2)) / Pref
    assert float(forms["positive"]) == pytest.approx(pos)
    assert float(forms["abs"]) == pytest.approx(ab)
    # the reference pressure drops out of the signed total for zero net flux
    _, f2 = env.cell_power(jnp.asarray(vn), jnp.asarray(pb + 5.0), jnp.asarray(pt))
    assert float(f2["signed"]) == pytest.approx(float(forms["signed"]))


@pytest.mark.parametrize("quantity", ["tau", "cf"])
def test_step_reward_power_and_info(quantity):
    e = ChannelFlowFDTCFlargeEnv(dict(CFG, reward_quantity=quantity))
    p = e.default_params
    obs, st = e.reset_env(jax.random.PRNGKey(0), p)
    step = jax.jit(e.step_env)
    o0, s0, r0, d0, i0 = step(jax.random.PRNGKey(1), st, jnp.zeros(e.n_agents), p)
    for k in ("actuation_power", "actuation_power_positive", "actuation_power_abs"):
        assert float(i0[k]) == 0.0
    assert o0.shape == (e.n_agents, 2) and np.isfinite(float(r0)) and not bool(d0)
    a = jax.random.uniform(jax.random.PRNGKey(2), (e.n_agents,), minval=-1, maxval=1)
    o1, s1, r1, d1, i1 = step(jax.random.PRNGKey(3), s0, a, p)
    sg, po, ab = float(i1["actuation_power"]), float(i1["actuation_power_positive"]), float(i1["actuation_power_abs"])
    assert ab >= po - 1e-15 and po >= max(sg, 0.0) - 1e-15 and ab >= abs(sg) - 1e-15 and ab > 0
    assert i1["actuation_power_per_actuator"].shape == (e.n_agents,)
    assert float(i1["actuation_power"]) == pytest.approx(float(np.sum(i1["actuation_power_per_actuator"])))
    assert int(s1.time) == 6 and float(s1.t) == pytest.approx(2 * e.action_dt)
    assert "bulk_velocity" in i1 and "wall_shear_stress" in i1 and not bool(i1["failed"])
    ref = e.tau_ref_drag if quantity == "tau" else e.cf_ref
    assert float(r1) == pytest.approx(1.0 - float(i1["reward_quantity_mean"]) / ref)
    o2, s2, r2, d2, i2 = step(jax.random.PRNGKey(4), s1, a, p)
    assert bool(d2)  # max_actions = 3


def test_reward_defaults_and_quantities(env):
    assert env.reward_quantity == "cf" and env.reward_average == "mean" and env.drag_estimate == "momentum"
    assert env.tau_ref_drag == pytest.approx(env.solver.gx * 1.0)  # g_x h: mean of the momentum estimate
    assert env.cf_ref == pytest.approx(2 * env.solver.gx / 5.34**2)
    fc = ChannelFlowFDTCFlargeEnv(dict(CFG, drag_estimate="first_cell"))
    assert fc.cf_ref == pytest.approx(2 * 0.1161 / 5.34**2)
    tau = jnp.asarray([0.10, 0.12, 0.11])
    ub = jnp.full((3,), env.u_bulk_ref)
    e_tau = ChannelFlowFDTCFlargeEnv(dict(CFG, reward_quantity="tau"))
    r_cf, _ = env.reward_from_steps(tau, ub)
    r_tau, _ = e_tau.reward_from_steps(tau, ub)
    assert float(r_cf) == pytest.approx(float(r_tau))  # constant U_b = U_b,ref: C_f reward = tau reward
    assert float(r_cf) == pytest.approx(1 - 0.11 / env.solver.gx)
    r0, _ = env.reward_from_steps(jnp.full((3,), env.tau_ref_drag), ub)
    assert abs(float(r0)) < 1e-12  # the uncontrolled reference state gives zero reward
    # a higher bulk velocity at the same wall shear (drag reduction under the constant pressure gradient)
    r_up, _ = env.reward_from_steps(tau, ub * 1.05)
    assert float(r_up) > float(r_cf)
    assert float(e_tau.reward_from_steps(tau, ub * 1.05)[0]) == pytest.approx(float(r_tau))
    e_leg = ChannelFlowFDTCFlargeEnv(dict(CFG, reward_quantity="tau", reward_average="legacy"))
    _, R = e_leg.reward_from_steps(tau, ub)
    assert float(R) == pytest.approx((2 * 0.10 + 0.12 + 0.11) / 4)  # half the weight on the first of three steps


@pytest.mark.parametrize("estimate", ["momentum", "first_cell"])
def test_drag_estimate(estimate):
    e = ChannelFlowFDTCFlargeEnv(dict(CFG, substeps=1, drag_estimate=estimate))
    p = e.default_params
    _, st = e.reset_env(jax.random.PRNGKey(0), p)
    a = jax.random.uniform(jax.random.PRNGKey(5), (e.n_agents,), minval=-1, maxval=1)
    _, st1, r, _, info = e.step_env(jax.random.PRNGKey(1), st, a, p)
    ub0, ub1 = float(e.solver.bulk_velocity(st.U)), float(e.solver.bulk_velocity(st1.U))
    tau_mom = 1.0 * (e.solver.gx - (ub1 - ub0) / e.dt_fixed)  # h = 1
    assert float(info["wall_shear_stress_momentum"]) == pytest.approx(tau_mom, rel=1e-9)
    tau = tau_mom if estimate == "momentum" else float(info["wall_shear_stress"])
    assert float(r) == pytest.approx(1.0 - (2 * tau / ub1**2) / e.cf_ref, rel=1e-9)
    with pytest.raises(ValueError):
        ChannelFlowFDTCFlargeEnv(dict(CFG, drag_estimate="x"))


def test_power_weight_charges_reward():
    e = ChannelFlowFDTCFlargeEnv(dict(CFG, power_weight=1.0, power_cost="abs"))
    e0 = ChannelFlowFDTCFlargeEnv(dict(CFG))
    p = e.default_params
    a = jax.random.uniform(jax.random.PRNGKey(2), (e.n_agents,), minval=-1, maxval=1)
    _, st = e.reset_env(jax.random.PRNGKey(0), p)
    _, _, r, _, info = e.step_env(jax.random.PRNGKey(1), st, a, p)
    _, _, r0, _, _ = e0.step_env(jax.random.PRNGKey(1), st, a, p)
    assert float(r) < float(r0)


def test_initial_field_library_and_gym_wrapper(tmp_path):
    shape = (8, 6, 16)
    rng = np.random.default_rng(0)
    U = np.stack([np.full(shape, 1.0), np.full(shape, 2.0)]) + 0.01 * rng.normal(size=(2,) + shape)
    V = np.zeros_like(U)
    W = np.zeros_like(U)
    f = tmp_path / "lib.npz"
    np.savez(f, U=U, V=V, W=W)
    e = ChannelFlowFDTCFlargeEnv(dict(CFG, initial_field_library=str(f)))
    assert e.n_initial_fields == 2
    picked = set()
    for s in range(8):
        _, st = e.reset_env(jax.random.PRNGKey(s), e.default_params)
        picked.add(int(round(float(jnp.mean(st.U)))))
    assert picked == {1, 2}
    g = ChannelFDTCFlargeGymEnv(dict(CFG))
    obs, _ = g.reset(seed=0)
    assert obs.shape == (2 * g.n_agents,)
    obs, r, term, trunc, info = g.step(np.zeros(g.n_agents, dtype=np.float32))
    assert obs.shape == (2 * g.n_agents,) and isinstance(r, float) and not term and not trunc


@pytest.mark.parametrize("library", ["package", None])
def test_environment_data_from_local_folder(tmp_path, monkeypatch, library):
    """Without initial_field_dir the stored field and the library come from the environment data (local fallback)."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    shape = (8, 6, 16)
    pkg = tmp_path / "envs" / "TCFFinDiff_3D_Re180"
    (pkg / "initial_field").mkdir(parents=True)
    for name in (".JAX", "environment_config.yaml", "properties_run.toml"):
        (pkg / name).write_text("")
    for k in "UVW":
        np.save(pkg / "initial_field" / f"{k}.npy", np.full(shape, 3.0 if k == "U" else 0.0))
    lib = np.stack([np.full(shape, 1.0), np.full(shape, 2.0)])
    np.savez(pkg / "lib_fields.npz", U=lib, V=0 * lib, W=0 * lib)
    cfg = {k: v for k, v in CFG.items() if k not in ("initial_condition", "perturbation")}
    cfg.update(local_fallback_dir=str(tmp_path / "envs"), cache_dir=str(tmp_path / "cache"))
    if library is None:
        cfg["initial_field_library"] = None
    e = ChannelFlowFDTCFlargeEnv(cfg)
    means = set()
    for s in range(8):
        _, st = e.reset_env(jax.random.PRNGKey(s), e.default_params)
        _, st2 = e.reset_env(jax.random.PRNGKey(s), e.default_params)
        assert jnp.array_equal(st.U, st2.U)  # the same key draws the same field
        means.add(int(round(float(jnp.mean(st.U)))))
    assert means == ({1, 2} if library == "package" else {3})
    if library == "package":
        g = ChannelFDTCFlargeGymEnv(cfg)
        assert g.env.n_initial_fields == 2
        assert np.array_equal(g.reset(seed=5)[0], g.reset(seed=5)[0])  # gymnasium seed: deterministic draw
