"""Tests for the 2/3 dealiasing used by the JAX Kolmogorov environment (no Firedrake needed)."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy

from hydrogym.jax.utils.utils import dealias_mask_2_3, dealiasing  # noqa: E402

N = 64


def _rfft_wavenumbers(n):
    kx = np.fft.fftfreq(n, 1.0 / n)[:, None]
    ky = np.fft.rfftfreq(n, 1.0 / n)[None, :]
    return kx, ky


def test_dealiasing_zeroes_high_modes_and_keeps_low_modes():
    field = jax.random.normal(jax.random.PRNGKey(0), (N, N))
    field_hat = jnp.fft.rfftn(field)
    out = np.asarray(dealiasing(field_hat))

    kx, ky = _rfft_wavenumbers(N)
    keep = np.broadcast_to((np.abs(kx) <= N // 3) & (np.abs(ky) <= N // 3), out.shape)
    assert out.shape == field_hat.shape
    np.testing.assert_array_equal(out[~keep], 0.0)
    np.testing.assert_allclose(out[keep], np.asarray(field_hat)[keep])


def test_dealiasing_is_symmetric_in_kx():
    """+k and -k must be treated the same (the previous index-based version kept -22 and dropped +21)."""
    field_hat = jnp.ones((N, N // 2 + 1), dtype=jnp.complex128)
    out = np.asarray(dealiasing(field_hat))
    kx, _ = _rfft_wavenumbers(N)
    for k in range(1, N // 2):
        row_pos = int(np.where(kx[:, 0] == k)[0][0])
        row_neg = int(np.where(kx[:, 0] == -k)[0][0])
        np.testing.assert_array_equal(out[row_pos], out[row_neg])


def test_dealiasing_matches_full_spectrum_mask():
    """The rfft mask must be the non-negative-ky part of dealias_mask_2_3 on the full grid."""
    full = np.asarray(dealias_mask_2_3(N, N))
    out = np.asarray(dealiasing(jnp.ones((N, N // 2 + 1), dtype=jnp.complex128))).real
    np.testing.assert_array_equal(out, full[:, : N // 2 + 1])
