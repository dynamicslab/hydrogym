---
sidebar_position: 2
---

# Kolmogorov flow (JAX-Fluids)

`Kolmogorov2D` is the two-dimensional Kolmogorov flow of the JAX environment
[`KolmogorovFlow`](../jax/kolmogorov) solved with JAX-Fluids, a compressible finite-volume solver, at low Mach
number. Problem, action, observation and reward are those of `KolmogorovFlow` (non-legacy defaults):

| | |
|---|---|
| Domain | periodic box `[0, 2π)²`, density 1, kinematic viscosity `1/Re` (default `Re = 200`) |
| Background force | `f_x = sin(4 y)` |
| Action | 4 amplitudes `a_i ∈ [-0.5, 0.5]`, control force `f_x = Σ a_i sin(k_i y)`, `k_i = 4, 5, 6, 7`, held for 10 time units |
| Observation | mean over the 10 snapshots of an action window of the velocity magnitude at 8 × 8 points of the 64 × 64 grid |
| Reward | `-(reward_alpha · objective + action_penalty_weight · Σ|a_i|)`, objective = window-mean TKE (or dissipation) |
| Reset | initial state `u = -sin y`, `v = cos x` (default), or a developed state, advanced one action window without control |

Observation, TKE and dissipation are evaluated on the velocity projected onto the 64 × 64 grid of the spectral env
(Fourier interpolation of the cell-centre values), with the same functions.

```python
import gymnasium as gym
import hydrogym.registration

env = gym.make("hydrogym-jaxfluids/Kolmogorov2D-v0")
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

Developed initial states: with `env_config={"initial_condition": "developed"}` the reset starts from a developed
turbulent state of the Hugging Face environment data `KolmogorovJaxFluids_2D` (`initial_fields/Re<Re>_N<cells>/`,
for Re 200 and Re 40 at 128 cells), selected with `initial_field_index` (an index, default 0, or `"random"`: drawn at
every reset with the environment's seeded generator). `gym.make("hydrogym-jaxfluids/KolmogorovJaxFluids_2D-v0")` is
the same environment.

## Solver settings

`env_config["solver"]`:

| Key | Default | Meaning |
|---|---|---|
| `cells` | 128 | finite-volume cells per direction |
| `sound_speed` | 25 | speed of sound in units of the forcing velocity scale (Mach number `|u| / sound_speed`) |
| `scheme` | `"KEEP-PE"` | convective scheme: KEEP-PE split form (Kuya et al.), second order; `"KENNEDY"` (Kennedy–Gruber), `"CENTRAL6"` (non-split, 6th order, unstable at 64 cells), `"WENO5-Z"` (HLLC) etc. |
| `double_precision` | False | float64 (needs `jax_enable_x64`) |
| `cfl`, `velocity_bound` | 0.5, 8 | fixed time step from the CFL number at speed `velocity_bound + sound_speed` |
| `rk_affine` | True | mass-conserving RK3 stage combination (required for long runs in float32, see below) |

The viscous heating is removed by JAX-Fluids' temperature forcing (isothermal flow), and the net momentum is held at
zero. The action is a run-time parameter of the custom forcing, so it changes between windows without recompilation
and the roll-out `env.unwrapped.rollout(state, t, action)` is differentiable with respect to it (with the central
scheme; the WENO schemes return NaN gradients).

This needs a JAX-Fluids with two additions of the HydroGym patch set for JAX-Fluids that are not in the released
JAX-Fluids: the parameterized custom forcing (`ParametersSetup.forcings`) and the affine RK3 stage combination
(`RungeKutta3.affine_stages`). Without the second, the stock RK3 in float32 multiplies mass, momentum and
energy by 1 + 3e-8 every step: at a few thousand steps per time unit the mean density grows by ~1e-4 per time unit, the
kinematic viscosity `mu / rho` falls and the large scales drift (mean density 1.9 after 3500 time units at 256 cells).
The environment warns if `affine_stages` is missing.

Cost: 7.4 s per action window (10 time units, 128 cells) on a Quadro RTX 6000, 2.1 times the spectral environment.

## Validation

Against the spectral `KolmogorovFlow` (non-legacy defaults). The tolerance for long-time statistics is the spread of
the spectral solution itself under 1 % changes of the forcing or of Re (TKE -1.4 % to +1.7 %, dissipation -3.1 % to
+1.2 %).

| Check | Result |
|---|---|
| First window after reset (deterministic) | observation 0.95 % (rel. L2), TKE -0.10 %, dissipation -0.24 % |
| Laminar instability, energy growth rate | -0.5 % (float64, 256 cells, Mach-extrapolated); 128 cells -1.3 % |
| Re 200, 2450 time units, 128 cells (default) | TKE +0.6 %, dissipation -1.2 %, shear mode +2.9 %, `k_x = 1` -0.7 % |
| Re 200, 2450 time units, 256 cells | TKE +0.1 %, dissipation -0.6 %, shear mode -0.1 %, `k_x = 1` +0.7 % |
| Re 200, 2450 time units, 64 cells | TKE +2.6 %, dissipation 0.0 %, shear mode +6 % (64-cell resolution effect) |
| Constant actions (5 cases, 1450 time units each, 128 cells) | TKE -1.4 % to +1.9 %, dissipation -3.8 % to +0.3 % |
| Re 40 (128 cells, two independent runs, 6900 time units) | TKE +0.3 %, dissipation -2.3 % (0.6 standard errors) against the 64² spectral run; against a 128² spectral run (same dissipation definition) TKE -0.5 %, dissipation +3.2 % (1.0 standard error). The two spectral runs differ by 5 % in dissipation, which is dominated by rare bursts at Re 40 |
| Gradient of a roll-out w.r.t. the action | equal to finite differences to 1e-5 (KEEP-PE) |

The mean density stays at 1 to 1e-3 over 2500 time units. In float32 the small-amplitude linear phase of an instability
is resolved only up to a sound speed of about 100: at higher sound speeds the pressure of a small perturbation falls
below float32 resolution (use `double_precision` for linear-stability work).
