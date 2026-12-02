"""Kolmogorov energy dissipation against analytic fields.

On a periodic box the mean dissipation 2ν⟨S_ij S_ij⟩ equals ν⟨|∇u|²⟩ = ν⟨ω²⟩ (Pope 2000), so for a field with a
known vorticity the expected value is exact. The shear case catches a double-counted shear term
(2ν(u_x² + v_y² + (u_y + v_x)²) instead of 2ν(u_x² + v_y² + ½(u_y + v_x)²)), which doubles the result; the cellular
case has u_y + v_x = 0 and checks the normal-strain terms. The tolerance allows for the second-order finite
differences used by ``compute_energy_dissipation``.
"""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("gymnax")
jnp = jax.numpy

from hydrogym.jax.envs.kolmogorov import KolmogorovFlow  # noqa: E402
from hydrogym.jax.utils.utils import compute_energy_dissipation  # noqa: E402


@pytest.fixture(scope="module")
def env():
    return KolmogorovFlow(flow_config={"grid_size": (64, 64)})


def _dissipation(env, omega):
    omega_hat = jnp.fft.rfftn(omega)
    return float(compute_energy_dissipation(omega_hat, env.kx, env.ky, env.flow.nu, env.n))


@pytest.mark.parametrize(
    "name, omega",
    [
        ("shear u = sin y", lambda x, y: -jnp.cos(y)),  # ω = -∂u/∂y
        ("cellular ψ = sin x sin y", lambda x, y: 2 * jnp.sin(x) * jnp.sin(y)),  # ω = -∇²ψ
    ],
)
def test_dissipation_matches_analytic(env, name, omega):
    om = omega(env.x, env.y)
    expected = float(env.flow.nu * np.mean(np.asarray(om) ** 2))
    assert _dissipation(env, om) == pytest.approx(expected, rel=1e-2), name
