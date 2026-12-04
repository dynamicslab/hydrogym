---
sidebar_label: utils
title: hydrogym.jax.utils.utils
---

#### dealias\_mask\_2\_3

```python
def dealias_mask_2_3(Nx: int, Ny: int)
```

Standard 2/3 rule in x,y for modes after fftfreq ordering.

#### cheb\_D\_matrices

```python
def cheb_D_matrices(N: int, Lz: float)
```

Chebyshev-Gauss-Lobatto points on [-1,1], and D1/D2 scaled to physical z in [0,Lz] or [-Lz/2,Lz/2]
We keep points on [-1,1] and scale derivatives by (2/Lz).

#### compute\_velocity\_fft

```python
def compute_velocity_fft(omega_hat, kx, ky)
```

Computing the fourier velocity components (u_hat, v_hat) from the stream function (phi_hat)
(Yin, Z. 2004)

**Arguments**:

- `omega_hat` - the Fourier transform of the vorticity
- `kx` - wavenumbers x
- `ky` - wavenumbers y
  

**Returns**:

  Tuple `(u_hat, v_hat)`.

#### dealiasing

```python
def dealiasing(advection_term, m=None)
```

2/3 dealiasing rule for a 2D field in `rfftn` layout: the Fourier modes with
`|k_x| > n // 3` or `k_y > m // 3` are set to 0 (the same cut-off as
`dealias_mask_2_3`).
Reference: S. A. Orszag, J. Atmos. Sci. 28, 1074 (1971) (the 2/3 rule).

**Arguments**:

- `advection_term` - field in Fourier space, shape `(n, m // 2 + 1)`.
- `m` - length of the real-space axis that was transformed with `rfft`
  (default `2 * (advection_term.shape[1] - 1)`, i.e. an even grid).
  

**Returns**:

  The truncated field (same shape and dtype).

#### compute\_energy\_mode

```python
def compute_energy_mode(uhat, vhat, kx, ky, n, m)
```

Compute the energy of a specific mode and wavenumber.

**Arguments**:

  uhat, vhat: fft velocity components
- `kx` - wavenumber x
- `ky` - wavenumber y
  n, m: grid size

#### compute\_velocity\_mode

```python
def compute_velocity_mode(uhat, vhat, kx, ky, n, m)
```

Compute the velocity of a specific mode and wavenumber.

**Arguments**:

  uhat, vhat: fft velocity components
- `kx` - wavenumber x
- `ky` - wavenumber y
  n, m: grid size

#### compute\_real\_velocity\_point

```python
def compute_real_velocity_point(uhat, vhat, x_idx, y_idx)
```

Compute the velocity of a specific point in real space.

**Arguments**:

  uhat, vhat: fft velocity components
- `x_idx` - grid index of the point in x
- `y_idx` - grid index of the point in y

#### mean\_product\_rfft

```python
def mean_product_rfft(a_hat, b_hat, m=None)
```

Domain mean `<a b>` of two real 2D fields from their `rfftn` coefficients (Parseval).

The `rfftn` layout stores only the half-plane `k_y >= 0`; every column except `k_y = 0` (and, for an even
grid, the Nyquist column `k_y = m / 2`) stands for itself and its complex conjugate, so it carries the weight 2.

**Arguments**:

  a_hat, b_hat: `rfftn` coefficients, shape `(n, m // 2 + 1)`.
- `m` - length of the real-space axis that was transformed with `rfft`
  (default `2 * (a_hat.shape[1] - 1)`, i.e. an even grid).
  

**Returns**:

  The domain mean `<a b>` (real scalar).

#### compute\_energy\_dissipation

```python
def compute_energy_dissipation(omega_hat,
                               kx,
                               ky,
                               nu,
                               n,
                               *,
                               m=None,
                               legacy=False)
```

Computes the mean energy dissipation rate of the system given the fft vorticity field.

The mean dissipation rate is `ε = 2ν<S_ij S_ij>` with the strain-rate tensor
`S_ij = (∂u_i/∂x_j + ∂u_j/∂x_i) / 2` [1, 2], in 2D
`ε = 2ν<u_x² + v_y² + ½(u_y + v_x)²>`. For an incompressible flow on a periodic domain the domain mean satisfies
`2ν<S_ij S_ij> = ν<|∇u|²> = ν<ω²>` [1], so ε is evaluated exactly from the vorticity spectrum (Parseval), with the
mean mode of `ω` (which carries no velocity gradient) excluded.

With `legacy=True` the estimate of HydroGym &lt;= 1.0.2 is returned instead:
`2ν<u_x² + v_y² + (u_y + v_x)²>` with second-order finite differences (`jnp.gradient`, one-sided at the array
edges, not periodic) of the velocity, normalised for the domain [0, 2π]². It counts the shear term twice and
underestimates the gradients of the small scales: on a 64 x 64 grid it gives 1.99 times the exact value for
`u = sin y`, 1.89 times for `u = sin 4y` and 0.997 times for the cellular flow `ψ = sin x sin y`. Kept to
reproduce results obtained with it (`legacy_dissipation` of `KolmogorovFlow`).

[1] S. B. Pope, Turbulent Flows, Cambridge University Press (2000)
[2] Buaria et. al, eq 1.1 in doi: 10.1098/rsta.2021.0088

**Arguments**:

- `omega_hat` - fft vorticity (`rfftn` layout, shape `(n, m // 2 + 1)`)
- `kx` - wavenumber x
- `ky` - wavenumber y
- `nu` - kinematic viscosity
- `n` - grid length (not used)
- `m` - length of the real-space axis that was transformed with `rfft`
  (default `2 * (omega_hat.shape[1] - 1)`, i.e. an even grid; not used with `legacy=True`)
- `legacy` - use the finite-difference estimate of HydroGym &lt;= 1.0.2 (see above)
  

**Returns**:

  The domain-mean energy dissipation rate (scalar).

#### compute\_tke

```python
def compute_tke(omega_hat, kx, ky, n)
```

Computes the TKE of the system given the fft vorticity field.

**Arguments**:

- `omega_hat` - fft vorticity
- `kx` - wavenumber x
- `ky` - wavenumber y
- `n` - grid length

#### compute\_reward

```python
def compute_reward(omega_hat, kx, ky, nu, n, actions)
```

Computes the energy dissipation of the system given the fft vorticity field.

**Arguments**:

- `omega_hat` - fft vorticity
- `kx` - wavenumber x
- `ky` - wavenumber y
- `nu` - kinematic viscosity
- `n` - grid length

#### compute\_divergence

```python
def compute_divergence(omega_hat, kx, ky)
```

Computes the divergence of the system given the fft vorticity field.

**Arguments**:

- `omega_hat` - fft vorticity
- `kx` - wavenumber x
- `ky` - wavenumber y

