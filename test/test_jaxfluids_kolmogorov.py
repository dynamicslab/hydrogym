"""Kolmogorov2D (JAX-Fluids) on a small grid: API, reward, no recompilation per action, gradient, registration."""

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("jaxfluids")

from jaxfluids.data_types.ml_buffers import ParametersSetup  # noqa: E402

if "forcings" not in ParametersSetup._fields:
    pytest.skip("JAX-Fluids without the parameterized custom forcing", allow_module_level=True)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from hydrogym.jaxfluids.envs.kolmogorov import Kolmogorov2D  # noqa: E402

SMALL = {
    "Re": 40.0,
    "grid_size": 16,
    "obs_size": 4,
    "params": {"action_time": 1.0, "save_time": 0.5, "max_episode_steps": 2, "reward_alpha": 2.0},
    "solver": {"cells": 32, "sound_speed": 10.0, "scheme": "KEEP-PE"},
}


@pytest.fixture(scope="module")
def env():
    return Kolmogorov2D(env_config=SMALL)


def test_reset_step_api(env):
    obs, info = env.reset(seed=0)
    assert obs.shape == (16,) and obs.dtype == np.float32 and np.all(np.isfinite(obs))
    assert env.time == pytest.approx(1.0)
    a = np.array([0.1, -0.2, 0.0, 0.3])
    obs, reward, terminated, truncated, info = env.step(a)
    assert obs.shape == (16,) and np.all(np.isfinite(obs))
    assert not terminated and not truncated
    assert reward == pytest.approx(-(2.0 * info["mean_tke"] + np.abs(a).sum()), rel=1e-6)
    assert info["actuation_power_per_actuator"].shape == (4,)
    _, _, _, truncated, _ = env.step(np.zeros(4))
    assert truncated


def test_action_is_clipped(env):
    env.reset()
    _, reward, *_, info = env.step(np.array([5.0, 0.0, 0.0, 0.0]))
    assert info["control_cost"] == pytest.approx(0.5)


def test_actions_do_not_recompile(env):
    env.reset()
    env.step(np.array([0.1, 0.0, 0.0, 0.0]))
    n = env._rollout._cache_size()
    env.step(np.array([-0.3, 0.2, 0.1, 0.0]))
    assert env._rollout._cache_size() == n


def test_rollout_is_differentiable_in_action(env):
    env.reset()
    primes = env.state

    def mean_u_mode(a):
        traj = env.rollout(primes, jnp.asarray(env.time, env.dtype), a)
        return jnp.mean(traj[-1, 1, :, :, 0] * env._sin_modes[1])

    g = jax.grad(mean_u_mode)(jnp.zeros(4, env.dtype))
    assert np.all(np.isfinite(np.asarray(g)))
    # the k = 5 mode of u responds most to its own forcing amplitude
    assert int(np.argmax(np.abs(np.asarray(g)))) == 1 and float(g[1]) > 0


def test_projection_matches_point_values(env):
    """Fourier projection of cell-centre values onto the env grid reproduces a band-limited field exactly."""
    X, Y = env._X, env._Y
    f = np.sin(3 * X) * np.cos(2 * Y) + 0.5 * np.cos(5 * Y + 0.3)
    g = np.asarray(env._to_grid(jnp.asarray(f, env.dtype)))
    xr = 2 * np.pi * np.arange(env.grid_size) / env.grid_size
    XR, YR = np.meshgrid(xr, xr, indexing="ij")
    ref = np.sin(3 * XR) * np.cos(2 * YR) + 0.5 * np.cos(5 * YR + 0.3)
    assert np.max(np.abs(g - ref)) < 1e-4


def test_gym_make():
    import gymnasium as gym

    import hydrogym.registration  # noqa: F401

    e = gym.make("hydrogym-jaxfluids/Kolmogorov2D-v0", env_config=SMALL)
    assert e.unwrapped.N == 32


def test_mass_is_conserved(env):
    """With the affine RK3 stages the mean density stays at 1 in float32 (stock RK3 gains ~3e-8 per step)."""
    env.reset()
    for _ in range(2):
        env.step(np.zeros(4))
    rho = np.asarray(env.state[0], np.float64)
    assert abs(rho.mean() - 1.0) < 2e-6


def test_actuation_power_definition():
    """P_i = <f_i . u> = a_i <sin(k_i y) u> (as the spectral KolmogorovFlow env), zero without control; with one
    snapshot per window the mean is the value of the final state."""
    cfg = dict(SMALL, params=dict(SMALL["params"], save_time=1.0))
    e = Kolmogorov2D(env_config=cfg)
    e.reset(seed=0)
    *_, i0 = e.step(np.zeros(4))
    assert np.all(np.asarray(i0["actuation_power_per_actuator"]) == 0.0)
    assert i0["actuation_power"] == 0.0 and i0["actuation_power_abs"] == 0.0
    a = np.array([0.3, -0.2, 0.1, -0.4])
    *_, info = e.step(a)
    u = np.asarray(e.state[1, :, :, 0], dtype=np.float64)
    y = np.asarray(e._Y, dtype=np.float64) if np.shape(e._Y) == u.shape else None
    modes = np.asarray(e._sin_modes, dtype=np.float64)
    expect = a * np.mean(modes * u[None], axis=(1, 2))
    np.testing.assert_allclose(info["actuation_power_per_actuator"], expect, rtol=2e-4, atol=1e-9)
    if y is not None:  # the modes are sin(k y), k = 4..7, on the cell centres
        np.testing.assert_allclose(modes, np.stack([np.sin(k * y) for k in (4, 5, 6, 7)]), atol=1e-5)
    per = np.asarray(info["actuation_power_per_actuator"])
    assert info["actuation_power"] == pytest.approx(per.sum(), rel=1e-6, abs=1e-12)
    assert info["actuation_power_abs"] == pytest.approx(np.abs(per).sum(), rel=1e-6, abs=1e-12)
    assert info["actuation_power_positive"] == pytest.approx(np.clip(per, 0, None).sum(), rel=1e-6, abs=1e-12)
    assert "forcing_power" in info["objective"] and info["power_sampling"] == "mean"


def test_developed_initial_states(env, tmp_path, monkeypatch):
    """initial_condition="developed": states from the hub folder initial_fields/Re<Re>_N<cells>/ (offline here),
    index 0 by default, "random" drawn with the seeded generator, other sound speed rebuilt from the velocity."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    env.reset(seed=0)
    s0 = np.asarray(env.state)
    env.step(np.zeros(4))
    s1 = np.asarray(env.state)
    d = tmp_path / "KolmogorovJaxFluids_2D" / "initial_fields" / "Re40_N32"
    d.mkdir(parents=True)
    (tmp_path / "KolmogorovJaxFluids_2D" / ".JAXFLUIDS").touch()
    np.savez(d / "init_00.npz", q=s0, sound_speed=10.0, Re=40.0)
    np.savez(d / "init_01.npz", q=s1, sound_speed=10.0, Re=40.0)
    base = dict(SMALL, initial_condition="developed", local_fallback_dir=str(tmp_path))
    e = Kolmogorov2D(env_config=base)
    lib0 = np.asarray(e._library[0])
    # the states are converted to the env dtype (the state of the reset may be float64 if x64 is enabled)
    assert len(e._library) == 1 and np.array_equal(lib0, s0.astype(lib0.dtype))
    obs, _ = e.reset(seed=0)
    assert np.all(np.isfinite(obs)) and e.time == pytest.approx(1.0)
    e = Kolmogorov2D(env_config=dict(base, initial_field_index="random"))
    assert len(e._library) == 2
    obs = [e.reset(seed=seed)[0] for seed in range(6)]
    distinct = {tuple(np.round(o, 4)) for o in obs}
    assert len(distinct) == 2  # both states are drawn
    assert np.array_equal(e.reset(seed=3)[0], obs[3])  # reproducible with the seed
    with pytest.raises(ValueError, match="holds 2"):
        Kolmogorov2D(env_config=dict(base, initial_field_index=2))
    with pytest.raises(ValueError, match="Re200_N32"):
        Kolmogorov2D(env_config=dict(base, Re=200.0))
    with pytest.raises(ValueError):
        Kolmogorov2D(env_config=dict(SMALL, initial_condition="spun_up"))
    # stored at another sound speed: rebuilt from the velocity (same velocity, new thermodynamic state)
    e = Kolmogorov2D(env_config=dict(base, solver=dict(SMALL["solver"], sound_speed=20.0)))
    q = np.asarray(e._library[0])
    assert np.allclose(q[1:3], s0[1:3], atol=1e-6) and not np.allclose(q[4], s0[4])
