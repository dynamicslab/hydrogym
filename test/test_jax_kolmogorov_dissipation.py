"""Kolmogorov energy dissipation against analytic fields.

On a periodic box the mean dissipation 2ν⟨S_ij S_ij⟩ equals ν⟨|∇u|²⟩ = ν⟨ω²⟩ (Pope 2000), so for a field with a
known vorticity the expected value is exact. ``compute_energy_dissipation`` evaluates it from the vorticity spectrum
(Parseval), so it matches to rounding for every resolved wavenumber. The shear cases check the shear term (counted
twice by the estimate of HydroGym <= 1.0.2, 2ν(u_x² + v_y² + (u_y + v_x)²) instead of 2ν(u_x² + v_y² + ½(u_y + v_x)²)),
also at higher wavenumbers where finite differences fall short; the cellular case has u_y + v_x = 0 and checks the
normal-strain terms.

``legacy=True`` (``legacy_dissipation`` of the flow, set by the extreme-event preset) keeps the HydroGym <= 1.0.2
estimate bit for bit, so that the released Kolmogorov policies keep their rewards.
"""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("gymnax")
jnp = jax.numpy

from hydrogym.jax.envs.kolmogorov import KOLMOGOROV_EXTREME_EVENTS_RE40, KolmogorovFlow  # noqa: E402
from hydrogym.jax.utils.utils import compute_energy_dissipation, compute_velocity_fft  # noqa: E402

# The spectral sum runs in the precision of the state (float32 unless jax_enable_x64 is on). The expected value is the
# float64 mean of the same grid field, so the difference is only the float32 rounding of the FFT and of the sum over
# the modes: at most 3e-7 relative for these fields on 32² to 128² grids. 1e-6 bounds it and is far below any
# discretisation error (finite differences are off by 4e-3 already for u = sin y with the shear term counted once).
REL_TOL = 1e-6

FIELDS = [
    ("shear u = sin y", lambda x, y: -jnp.cos(y)),  # ω = -∂u/∂y
    ("shear u = sin 4y", lambda x, y: -4 * jnp.cos(4 * y)),
    ("shear u = sin 10y", lambda x, y: -10 * jnp.cos(10 * y)),
    ("cellular ψ = sin x sin y", lambda x, y: 2 * jnp.sin(x) * jnp.sin(y)),  # ω = -∇²ψ
]


@pytest.fixture(scope="module")
def env():
    return KolmogorovFlow(flow_config={"grid_size": (64, 64)})


def _dissipation(env, omega, **kw):
    omega_hat = jnp.fft.rfftn(omega)
    return float(compute_energy_dissipation(omega_hat, env.kx, env.ky, env.flow.nu, env.n, **kw))


def _hydrogym_1_0_2_dissipation(omega_hat, kx, ky, nu, n):
    """The estimate of HydroGym <= 1.0.2, copied verbatim: the reference of ``legacy=True``."""
    uhat, vhat = compute_velocity_fft(omega_hat, kx, ky)
    ureal = jnp.fft.irfftn(uhat)
    vreal = jnp.fft.irfftn(vhat)
    du_dy = jnp.gradient(ureal, axis=1)
    dv_dx = jnp.gradient(vreal, axis=0)
    du_dx = jnp.gradient(ureal, axis=0)
    dv_dy = jnp.gradient(vreal, axis=1)
    avg_epsilon = 2 * nu * ((du_dx) ** 2 + (dv_dy) ** 2 + (du_dy + dv_dx) ** 2)
    epsilon = jnp.sum(avg_epsilon) / (4 * jnp.pi**2)
    return epsilon


@pytest.mark.parametrize("name, omega", FIELDS)
def test_dissipation_matches_analytic(env, name, omega):
    om = omega(env.x, env.y)
    expected = float(env.flow.nu * np.mean(np.asarray(om, dtype=np.float64) ** 2))
    assert _dissipation(env, om) == pytest.approx(expected, rel=REL_TOL), name


def test_dissipation_ignores_mean_vorticity(env):
    """A uniform vorticity carries no velocity gradient on the periodic box (its mode is dropped by the velocity)."""
    om = -jnp.cos(env.y)
    assert _dissipation(env, om + 0.3) == pytest.approx(_dissipation(env, om), rel=REL_TOL)


def test_dissipation_odd_grid():
    """``m`` gives the length of the rfft axis when it is odd (there is no Nyquist column)."""
    e = KolmogorovFlow(flow_config={"grid_size": (45, 45)})
    om = -3 * jnp.cos(3 * e.y) + 2 * jnp.sin(e.x) * jnp.sin(e.y)
    expected = float(e.flow.nu * np.mean(np.asarray(om, dtype=np.float64) ** 2))
    eps = compute_energy_dissipation(jnp.fft.rfftn(om), e.kx, e.ky, e.flow.nu, e.n, m=e.m)
    assert float(eps) == pytest.approx(expected, rel=REL_TOL)
    assert float(e._dissipation(jnp.fft.rfftn(om))) == pytest.approx(expected, rel=REL_TOL)


@pytest.mark.parametrize("name, omega", FIELDS)
def test_legacy_is_hydrogym_1_0_2_bit_for_bit(env, name, omega):
    w = jnp.fft.rfftn(omega(env.x, env.y))
    ref = _hydrogym_1_0_2_dissipation(w, env.kx, env.ky, env.flow.nu, env.n)
    got = compute_energy_dissipation(w, env.kx, env.ky, env.flow.nu, env.n, legacy=True)
    assert np.asarray(got).tobytes() == np.asarray(ref).tobytes(), name


def test_legacy_on_random_state_bit_for_bit(env):
    w = jnp.fft.rfftn(jax.random.normal(jax.random.PRNGKey(3), (env.n, env.m)))
    ref = jax.jit(_hydrogym_1_0_2_dissipation, static_argnums=4)(w, env.kx, env.ky, env.flow.nu, env.n)
    got = jax.jit(lambda w: compute_energy_dissipation(w, env.kx, env.ky, env.flow.nu, env.n, legacy=True))(w)
    assert np.asarray(got).tobytes() == np.asarray(ref).tobytes()


def test_legacy_counts_shear_twice(env):
    """The estimate of HydroGym <= 1.0.2 is about twice the exact value for a large-scale shear flow."""
    om = -jnp.cos(env.y)
    ratio = _dissipation(env, om, legacy=True) / _dissipation(env, om)
    assert ratio == pytest.approx(1.993, abs=2e-3)


def test_env_default_is_spectral(env):
    """Without ``legacy_dissipation`` the environment uses the exact dissipation, with it the HydroGym <= 1.0.2 one."""
    assert env.flow.legacy_dissipation is False
    w = jnp.fft.rfftn(-4 * jnp.cos(4 * env.y) + 2 * jnp.sin(env.x) * jnp.sin(env.y))
    exact = compute_energy_dissipation(w, env.kx, env.ky, env.flow.nu, env.n)
    assert float(env._dissipation(w)) == float(exact)
    assert float(env._avg_dissipation(jnp.stack([w, w]))) == pytest.approx(float(exact), rel=REL_TOL)

    legacy_env = KolmogorovFlow(flow_config={"grid_size": (64, 64), "legacy_dissipation": True})
    legacy = compute_energy_dissipation(w, env.kx, env.ky, env.flow.nu, env.n, legacy=True)
    assert float(legacy_env._dissipation(w)) == float(legacy)
    assert abs(float(legacy) / float(exact) - 1) > 0.05


def test_preset_uses_legacy_dissipation():
    assert KOLMOGOROV_EXTREME_EVENTS_RE40["flow_config"]["legacy_dissipation"] is True
    assert KolmogorovFlow.extreme_events_re40().flow.legacy_dissipation is True
    # an explicit flow_config entry overrides the preset
    assert (
        KolmogorovFlow.extreme_events_re40(flow_config={"legacy_dissipation": False}).flow.legacy_dissipation is False
    )


# Reward and mean dissipation of the first step of the preset after its deterministic reset, action
# (0.1, -0.2, 0.05, -0.1), computed before the exact dissipation was introduced (commit 53a95dd, float32, CPU). The
# roll-out (two windows of 4000 solver steps) is not bit-reproducible across platforms and JAX versions, hence the
# tolerance; the legacy and the exact dissipation differ by far more.
REF_REWARD = -1.046142339706421
REF_DISSIPATION = 0.18422846496105194


def test_preset_rollout_reproduces_previous_reward():
    env = KolmogorovFlow.extreme_events_re40()
    p = env.default_params
    _, state = env.reset_env(jax.random.PRNGKey(0), p)
    a = jnp.array([0.1, -0.2, 0.05, -0.1], dtype=jnp.float32)
    _, state, reward, _, info = env.step_env(jax.random.PRNGKey(1), state, a, p)
    tol = 1e-4 if jax.config.jax_enable_x64 else 1e-5
    assert float(info["mean_dissipation"]) == pytest.approx(REF_DISSIPATION, rel=tol)
    assert float(reward) == pytest.approx(REF_REWARD, rel=tol)
    exact = jnp.mean(
        jax.vmap(lambda w: compute_energy_dissipation(w, env.kx, env.ky, env.flow.nu, env.n))(state.trajectory)
    )
    assert abs(float(exact) / REF_DISSIPATION - 1) > 1e-2
