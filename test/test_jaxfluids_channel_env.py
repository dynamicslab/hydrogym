"""Unit tests for hydrogym.jaxfluids.envs.channel (JAX-Fluids channel environment).

Hermetic: a 16 x 16 x 16 grid on the CPU, laminar start, no Hugging Face Hub access. Needs ``jaxfluids``.
"""

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("jaxfluids")

from hydrogym.jaxfluids.envs.channel import ChannelFlowJXFEnv  # noqa: E402

CFG = dict(
    Nx=16,
    Ny=16,
    Nz=16,
    tanh=1.5,
    initial_condition="laminar",
    nsteps=3,
    nx_jets=3,
    nz_jets=2,
    jet_radius=0.8,
    max_episode_steps=2,
    save_path="/tmp/hg_jxf_channel_test",
)


@pytest.fixture(scope="module")
def env():
    return ChannelFlowJXFEnv(dict(CFG))


def test_spaces(env):
    assert env.n_jets_wall == 6 and env.n_walls == 2
    assert env.action_space.shape == (12,)
    assert env.observation_space.shape == (12,)
    assert env.nsteps == 3


def test_jets_zero_net_flux_and_signs(env):
    rng = np.random.default_rng(0)
    a = rng.uniform(-1, 1, env.n_jets)
    v_s, v_n = (np.asarray(v) for v in env.jet_wall_velocities(a))
    assert abs(v_s.sum()) < 1e-4 * np.abs(v_s).sum()
    assert abs(v_n.sum()) < 1e-4 * np.abs(v_n).sum()
    # one jet sucking on each wall (others compensate): flow leaves the domain at the jet centre
    a = -np.ones(env.n_jets) / (env.n_jets_wall - 1)
    a[0] = a[env.n_jets_wall] = 1.0
    v_s, v_n = (np.asarray(v) for v in env.jet_wall_velocities(a))
    i, k = env._xc_idx[0], env._zc_idx[0]
    assert v_s[i, k] < 0 < v_n[i, k]
    peak = env.jet_gain * env._profiles_np[0][i, k]
    assert v_n[i, k] <= peak * (1 + 1e-5)


def test_reset_step_episode(env):
    obs, info = env.reset(seed=0)
    assert obs.shape == (12,) and np.all(np.isfinite(obs))
    obs, r, term, trunc, info = env.step(np.zeros(env.n_jets))
    assert np.all(np.isfinite(obs)) and np.isfinite(r) and not term and not trunc
    for k in (
        "wall_shear_stress",
        "wall_shear_stress_bottom",
        "wall_shear_stress_top",
        "bulk_velocity",
        "actuation_power",
        "actuation_power_per_actuator",
        "drag_coefficient",
    ):
        assert k in info
    assert info["actuation_power"] == pytest.approx(0.0, abs=1e-12)
    assert info["wall_shear_stress"] > 0
    rng = np.random.default_rng(1)
    obs, r, term, trunc, info = env.step(rng.uniform(-1, 1, env.n_jets))
    assert np.isfinite(r) and not term and trunc
    assert len(info["actuation_power_per_actuator"]) == env.n_jets


def test_power_forms_pointwise(env):
    """Cost forms per wall cell, pressure and kinetic terms separate (hydrogym.power rule); signed = sum per jet."""
    env.reset(seed=0)
    _, _, _, _, i0 = env.step(np.zeros(env.n_jets))
    for k in ("actuation_power", "actuation_power_positive", "actuation_power_abs"):
        assert i0[k] == pytest.approx(0.0, abs=1e-12)
    _, _, _, _, info = env.step(np.linspace(-1.0, 1.0, env.n_jets))
    per = np.asarray(info["actuation_power_per_actuator"], dtype=float)
    s, p, a = info["actuation_power"], info["actuation_power_positive"], info["actuation_power_abs"]
    assert a >= p >= max(s, 0.0) and a >= abs(s) and a > 0
    if np.asarray(env._labels).sum(axis=0).max() <= 1:  # footprints without overlap: every cell in one jet
        assert s == pytest.approx(per.sum(), rel=1e-4, abs=1e-12)
        assert a >= np.abs(per).sum() * (1 - 1e-5) and p >= np.clip(per, 0, None).sum() * (1 - 1e-5)


def test_wall_velocity_reaches_the_flow(env):
    """The parameterized wall velocity enters the halo: wall-normal velocity at the first cell follows the jets."""
    env.reset(seed=0)
    a = np.zeros(env.n_jets)
    a[0], a[1] = 1.0, -1.0
    env.step(a)
    q = np.asarray(env.solver.primitives(env.buffers))
    i, k = env._xc_idx[0], env._zc_idx[0]
    assert q[2, i, 0, k] < 0  # suction at the bottom wall: v < 0 next to the wall


def test_bottom_only_and_reward_option():
    e = ChannelFlowJXFEnv(dict(CFG, jet_walls="bottom", reward="neg_tau"))
    assert e.action_space.shape == (6,)
    e.reset(seed=0)
    _, r, _, _, info = e.step(np.zeros(6))
    assert r == pytest.approx(-info["wall_shear_stress"])


def test_bad_options():
    with pytest.raises(ValueError):
        ChannelFlowJXFEnv(dict(CFG, jet_walls="top"))
    with pytest.raises(ValueError):
        ChannelFlowJXFEnv(dict(CFG, initial_field_index=-1))


def test_teno6_float32_needs_smoothness_eps(monkeypatch):
    """float32 TENO6 runs with the precision-dependent smoothness epsilon, else it is refused."""
    import hydrogym.jaxfluids.utils.channel as ch

    if ch.has_single_precision_smoothness_eps():
        e = ChannelFlowJXFEnv(dict(CFG, scheme="teno6", max_episode_steps=5))
        e.reset(seed=0)
        rng = np.random.default_rng(3)
        for a in (np.zeros(e.n_jets), rng.uniform(-1, 1, e.n_jets)):
            obs, r, term, _, _ = e.step(a)
            assert np.all(np.isfinite(obs)) and np.isfinite(r) and not term
    monkeypatch.setattr(ch, "has_single_precision_smoothness_eps", lambda: False)
    with pytest.raises(ValueError, match="smoothness epsilon"):
        ChannelFlowJXFEnv(dict(CFG, scheme="teno6"))


def test_new_actions_do_not_recompile(env):
    env.reset(seed=0)
    rng = np.random.default_rng(2)
    env.step(rng.uniform(-1, 1, env.n_jets))
    n = env._rollout._cache_size()
    env.step(rng.uniform(-1, 1, env.n_jets))
    env.reset(seed=0)
    env.step(rng.uniform(-1, 1, env.n_jets))
    assert env._rollout._cache_size() == n == 1


def test_smooth_profile_and_ramp():
    e = ChannelFlowJXFEnv(dict(CFG, jet_profile="smooth", ramp_steps=2))
    p = e._profiles_np
    assert p.max() <= 1.0 and np.all(p >= 0)
    e.reset(seed=0)
    a = np.zeros(e.n_jets)
    a[0], a[1] = 1.0, -1.0
    obs, r, term, trunc, info = e.step(a)
    assert np.isfinite(r) and not term
    v_s, _ = e._v_prev
    assert float(np.abs(np.asarray(v_s)).max()) > 0
    with pytest.raises(ValueError):
        ChannelFlowJXFEnv(dict(CFG, jet_profile="square"))


def test_custom_forcing_driving_and_heat_sink():
    from jaxfluids.data_types.ml_buffers import ParametersSetup

    if "forcings" not in ParametersSetup._fields:
        pytest.skip("JAX-Fluids without the parameterized custom forcing")
    e = ChannelFlowJXFEnv(dict(CFG, driving="cpg_custom", heat_tau=1.0))
    e.reset(seed=0)
    _, r, term, _, info = e.step(np.zeros(e.n_jets))
    assert np.isfinite(r) and not term and info["wall_shear_stress"] > 0


def test_heat_sink_needs_custom_driving():
    with pytest.raises(ValueError):
        ChannelFlowJXFEnv(dict(CFG, driving="cpg", heat_tau=1.0))


def test_custom_forcing_drives_like_gravity():
    """The custom-forcing CPG must accelerate the flow exactly like the gravity CPG (the env steps with the
    solver's forcing callable)."""
    from jaxfluids.data_types.ml_buffers import ParametersSetup

    if "forcings" not in ParametersSetup._fields:
        pytest.skip("JAX-Fluids without the parameterized custom forcing")
    ub = {}
    for drv in ("cpg", "cpg_custom"):
        e = ChannelFlowJXFEnv(dict(CFG, driving=drv, heat_tau=0.0, nsteps=6))
        _, info0 = e.reset(seed=0)
        _, _, _, _, info = e.step(np.zeros(e.n_jets))
        ub[drv] = info["bulk_velocity"] - info0["bulk_velocity"]
    assert ub["cpg"] > 0
    assert ub["cpg_custom"] == pytest.approx(ub["cpg"], rel=1e-3)


def test_power_normalisation_matches_channel_fd(env):
    """C_P is normalised as in channel_fd: 0.5 U_b^3 L_x L_span n_walls (L_span = pi in both envs)."""
    import math

    assert env._power_ref == pytest.approx(0.5 * env.u_bulk_ref**3 * 2 * math.pi * math.pi * env.n_walls)
    e = ChannelFlowJXFEnv(dict(CFG, jet_walls="bottom"))
    assert e._power_ref == pytest.approx(env._power_ref / 2)


def test_u_bulk_ref_is_the_reward_reference_only():
    """The env's u_bulk_ref sets C_f,ref (and the CFR target), not the solver's reference velocity (speed of sound)."""
    e = ChannelFlowJXFEnv(dict(CFG, u_bulk_ref=5.0))
    d = ChannelFlowJXFEnv(dict(CFG))
    assert e.u_bulk_ref == 5.0 and d.u_bulk_ref == pytest.approx(5.42)
    assert e.solver.cfg["u_bulk_ref"] == d.solver.cfg["u_bulk_ref"] == pytest.approx(5.3402)
    assert e.solver.d["c0"] == d.solver.d["c0"] and e.dt == d.dt
    assert e.cf_ref == pytest.approx(2 * e.solver.d["gx"] / 5.0**2)


def test_cf_reward_default(env):
    """Default reward 1 - <C_f> / C_f,ref with the momentum-balance drag (as channel_fd)."""
    assert env.reward_type == "cf" and env.drag_estimate == "momentum"
    env.reset(seed=0)
    _, r, _, _, info = env.step(np.zeros(env.n_jets))
    assert r == pytest.approx(1 - info["skin_friction"] / env.cf_ref, rel=1e-9)
    g = env.solver.d["gx"]
    assert env.cf_ref == pytest.approx(2 * g / env.u_bulk_ref**2)
    assert info["wall_shear_stress_momentum"] < g  # the laminar start accelerates


def test_mass_znmf_conserves_mass(env):
    assert env.mass_znmf
    env.reset(seed=0)
    rho_b0 = float(env._observe(env.buffers)[4])
    rng = np.random.default_rng(5)
    for _ in range(2):
        env.step(rng.uniform(-1.0, 1.0, env.n_jets))
    rho_b1 = float(env._observe(env.buffers)[4])
    assert abs(rho_b1 / rho_b0 - 1.0) < 2e-6


def test_rk_affine_stage_weights_sum_to_one(env):
    import jax.numpy as jnp

    ti = env.solver.sim_manager.time_integrator
    if not hasattr(ti, "affine_stages"):
        pytest.skip("needs a JAX-Fluids with the affine RK3 stage combination")
    assert ti.affine_stages
    u = jnp.full((4,), 1.0044755, dtype=jnp.float32)
    # identical stage and initial buffers must give back the buffer exactly (stock float32: x (1 + 2.98e-8))
    assert bool(jnp.all(ti.prepare_buffer_for_integration(u, u, 2) == u))


def test_momentum_drag_with_mass_flow_force():
    """Constant flow rate: tau_w = h (f_i - dM/dt); a steady bulk momentum gives tau_w = h f."""
    from hydrogym.jaxfluids.utils.channel import momentum_drag

    f = np.array([0.11, 0.12, 0.13])
    tau, cf, ub = momentum_drag(5.0, [5.0, 5.0, 5.0], 0.01, 1.0, 0.117, force_steps=f)
    assert np.allclose(tau, f) and np.allclose(ub, 5.0) and np.allclose(cf, 2 * f / 25.0)
    tau, _, _ = momentum_drag(5.0, [5.001, 5.002, 5.003], 0.01, 1.0, 0.117, force_steps=f)
    assert np.allclose(tau, f - 0.1)
    tau_cpg, _, _ = momentum_drag(5.0, [5.0], 0.01, 1.002, 0.117)
    assert tau_cpg[0] == pytest.approx(1.002 * 0.117)


def test_cfr_driving():
    """Constant flow rate with the tuned PID gains: gains reach JAX-Fluids, the PID starts at the CPG
    force, the reward uses the PID force in the momentum balance and the flow rate moves to the target."""
    import hydrogym.jaxfluids.utils.channel as ch

    if not ch.has_mass_flow_gains():
        pytest.skip("needs a JAX-Fluids with configurable PID gains of the mass-flow forcing")
    e = ChannelFlowJXFEnv(dict(CFG, driving="cfr", nsteps=4, max_episode_steps=3))
    s = e.solver
    assert e.cfr and s.cfg["cfr_gains"] == ch.CFR_GAINS
    pid = s.sim_manager.forcings_computer.PID_mass_flow_forcing
    assert (pid.K_P, pid.K_I, pid.K_D, pid.T_N, pid.T_V) == (15.8, 12.0, 0.0, 1.0, 1.0)
    target = s.input_manager.case_setup.forcing_setup.mass_flow_forcing.target_value(0.0)
    assert float(target) == pytest.approx(e.u_bulk_ref * ch.LY * ch.LZ, rel=1e-6)
    from jaxfluids.data_types.ml_buffers import ParametersSetup

    if "forcings" in ParametersSetup._fields:
        assert s.cfg["heat_tau"] == 5.0 and ch.uses_custom_forcing(s.cfg)
    _, info0 = e.reset(seed=0)
    gx = s.d["gx"]
    # warm start: the first force is g_x plus the proportional part of the initial error
    err0 = (e.u_bulk_ref - info0["bulk_velocity"]) / e.u_bulk_ref
    f1 = float(s.mass_flow_force(e.buffers))
    assert f1 == pytest.approx(gx + 15.8 * err0 + 12.0 * err0 * e.dt, rel=0.05, abs=1e-3)
    ub = [info0["bulk_velocity"]]
    for _ in range(3):
        _, r, term, _, info = e.step(np.zeros(e.n_jets))
        assert np.isfinite(r) and not term
        assert r == pytest.approx(1 - info["skin_friction"] / e.cf_ref, rel=1e-9)
        assert info["driving_force"] != pytest.approx(gx, rel=1e-6)  # the PID force, not the CPG force
        ub.append(info["bulk_velocity"])
    # the laminar start (bulk velocity u_bulk_ref of the solver, 5.34) is driven towards the target (the env's 5.42)
    assert abs(ub[-1] - e.u_bulk_ref) < abs(ub[0] - e.u_bulk_ref)


def test_cfr_refused_without_configurable_gains(monkeypatch):
    import hydrogym.jaxfluids.utils.channel as ch

    monkeypatch.setattr(ch, "has_mass_flow_gains", lambda: False)
    with pytest.raises(ValueError, match="configurable PID gains"):
        ChannelFlowJXFEnv(dict(CFG, driving="cfr"))
    with pytest.raises(ValueError):
        ChannelFlowJXFEnv(dict(CFG, driving="cfr", cfr_gains={"K_P": 1.0}))
    with pytest.warns(UserWarning, match="built-in PID gains"):
        e = ChannelFlowJXFEnv(dict(CFG, driving="cfr", cfr_gains="builtin"))
    assert e.solver.cfg["cfr_gains"] is None  # no gain keys in the case setup: stock JAX-Fluids gains
    assert "K_P" not in str(ch.case_setup(e.solver.cfg)["forcings"]["mass_flow"])


def test_tcflarge_refuses_cfr():
    from hydrogym.jaxfluids.envs.channel_tcflarge import ChannelFlowJXFTCFlargeEnv

    import warnings

    with pytest.raises(ValueError, match="constant-pressure-gradient"), warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the experimental-variant warning
        ChannelFlowJXFTCFlargeEnv(dict(CFG, actuation="tcflarge", driving="cfr"))


def test_initial_field_library(tmp_path, monkeypatch):
    """Hub folder with initial_field.npz and initial_fields/*.npz: index 0 (default) = initial_field.npz, k = the
    k-th field of the library, "random" = drawn at every reset with the env's seeded generator."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    d = tmp_path / "TCFJaxFluids_3D_Re180"
    (d / "initial_fields").mkdir(parents=True)
    (d / ".JAXFLUIDS").touch()
    probe = ChannelFlowJXFEnv(dict(CFG))
    y = probe.solver.yc[None, :, None]
    p0 = probe.solver.d["p0"]
    fields = []
    for k, name in enumerate(("initial_field.npz", "initial_fields/a.npz", "initial_fields/b.npz")):
        u = np.broadcast_to((1.4 + 0.01 * k) * 5.0 * (1.0 - (y - 1.0) ** 2), (16, 16, 16))
        q = np.stack([np.ones_like(u), u, 0 * u, 0 * u, np.full_like(u, p0)]).astype(np.float32)
        np.savez(d / name, q=q)
        fields.append(q)
    base = dict(CFG, initial_condition="turbulent", local_fallback_dir=str(tmp_path))
    e = ChannelFlowJXFEnv(base)
    assert len(e._q_library) == 1 and np.array_equal(e._q0, fields[0])
    e = ChannelFlowJXFEnv(dict(base, initial_field_index=2))
    assert len(e._q_library) == 1 and np.array_equal(e._q0, fields[2])
    with pytest.raises(ValueError, match="3 fields"):
        ChannelFlowJXFEnv(dict(base, initial_field_index=3))
    e = ChannelFlowJXFEnv(dict(base, initial_field_index="random"))
    assert len(e._q_library) == 3
    picks = []
    for seed in range(6):
        _, info = e.reset(seed=seed)
        picks.append(next(i for i, f in enumerate(fields) if np.array_equal(e._q0, f)))
    assert len(set(picks)) >= 2
    e.reset(seed=4)
    again = next(i for i, f in enumerate(fields) if np.array_equal(e._q0, f))
    assert again == picks[4]  # reproducible with the seed
