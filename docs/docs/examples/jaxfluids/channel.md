---
sidebar_position: 3
---

# Turbulent channel (JAX-Fluids)

`TCFJaxFluids_3D_Re180` is a turbulent channel flow at $Re_\tau = 180$ with 48 wall jets, solved with the
compressible finite-volume solver JAX-Fluids at bulk Mach number 0.4. Class
`hydrogym.jaxfluids.envs.channel.ChannelFlowJXFEnv`, gym id `hydrogym-jaxfluids/TCFJaxFluids_3D_Re180-v0`; the
initial fields are the Hugging Face environment data `TCFJaxFluids_3D_Re180`.

| | |
|---|---|
| Domain | $2\pi \times 2 \times \pi$ (streamwise $x$, wall-normal $y$, spanwise $z$), walls at $y = 0$ and $y = 2$, periodic in $x$ and $z$; half height $h = 1$, density 1, $\nu = 1.9\times10^{-3}$, nominal friction velocity $u_\tau = 0.342$ |
| Numerics | $72^3$ cells, tanh-stretched in $y$ (first cell $\Delta y^+ = 1.37$), KEEP-PE split-form convective flux, fourth-order viscous fluxes, RK3 with affine stage combination, fixed time step from CFL 1.0, float32 |
| Driving | constant pressure gradient (default), body force $\rho g_x$ with $g_x = 8\nu^2 Re_\tau^2/H^3$ and a uniform heat sink; `driving="cfr"`: constant flow rate at `u_bulk_ref`, held by a PID-controlled uniform force |
| Action | 48 values in $[-1, 1]$: $6 \times 4$ jets on each wall (bottom wall first), circular footprint of radius 0.25, parabolic profile, peak velocity one nominal friction velocity per unit action (`jet_amplitude`); positive = suction; zero net mass flux per wall in every solver step |
| Interval | 0.6686 time units per action (`action_interval`); an episode is 50 actions |
| Observation | streamwise velocity at the 24 jet centres of each wall on the cell-centre plane closest to $y^+ = 15$ (48 values) |
| Reward | $1 - \langle C_f\rangle / C_{f,\mathrm{ref}}$ (`reward="cf"`): $\langle C_f\rangle$ the mean over the solver steps of the action of $C_f = 2\tau_w/(\rho_b U_b^2)$, with $\tau_w = h\,(F - \mathrm{d}M/\mathrm{d}t)$ from the x-momentum balance ($F$ the driving force per unit volume, $M$ the mean streamwise momentum) and $C_{f,\mathrm{ref}} = 2 g_x h / U_{b,\mathrm{ref}}^2$, $U_{b,\mathrm{ref}}$ = `u_bulk_ref` = 5.42, the bulk velocity of the uncontrolled flow: a zero action scores 0 on average, a positive reward is a drag reduction. Options: `drag_estimate="first_cell"`, `reward="ratio"` ($\tau_\mathrm{ref}/\tau_w$, `tau_ref` = 0.1166) and `reward="neg_tau"` |
| Power | jet power $P = \sum v_n\,(p - \langle p\rangle + \rho v_n^2/2)\,\mathrm{d}A$, normalised with $0.5\,U_{b,\mathrm{ref}}^3 L_x L_z n_\mathrm{walls}$, in `info` (`actuation_power`, `_positive`, `_abs`, `_per_actuator`); charged in the reward only with `power_weight > 0` |

```python
import gymnasium as gym
import hydrogym.registration

env = gym.make("hydrogym-jaxfluids/TCFJaxFluids_3D_Re180-v0")
env = gym.make("hydrogym-jaxfluids/TCFJaxFluids_3D_Re180-v0",
               env_config={"initial_field_index": "random"})  # a developed field of the library at every reset
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

`initial_field_index`: 0 (default) = `initial_field.npz` of the environment data, `k` = the k-th field of
`[initial_field.npz] + initial_fields/*.npz` (six developed fields, 10 time units apart), `"random"` = drawn at every
reset with the environment's seeded generator. `terminated` is set if the state is no longer finite.

## JAX-Fluids version

Stock JAX-Fluids runs the gravity body force (`driving="cpg"`). The validated configuration needs the HydroGym patch
set for JAX-Fluids: parameterized custom forcing (body force and heat sink set at run time, without recompilation),
affine RK3 stage combination (exact conservation of mass, momentum and energy in float32; without it the mean density
grows by about $10^{-4}$ per time unit), and configurable gains of the mass-flow PID (for `driving="cfr"`). The patch
set is GPL-3.0, as JAX-Fluids, and is distributed with JAX-Fluids, not with HydroGym. The environment checks for each
addition at run time and warns or refuses the options that need it.

## Validation

Uncontrolled flow (210 time units after a 10-unit transient) against the DNS of Moser, Kim and Mansour (1999) at
$Re_\tau = 180$:

| Quantity | Value |
|---|---|
| $Re_\tau$ | 179.7 |
| $U^+$ maximum deviation / centreline | +1.7 % / +0.4 % |
| peak $u'^+$ / $v'^+$ / $w'^+$ / $-\overline{u'v'}^+$ | -0.7 / -0.1 / -3.4 / +0.4 % |
| bulk velocity $U_b$ | 5.42 |
| mean density | constant to $2\cdot10^{-6}$ over 220 time units |

Closed-loop control with the 48 jets, compared with an incompressible finite-difference reference solver of the same
channel (same box, jets, sensors and initial field; 100 actions, 66.85 time units). Feedback from the sensed
fluctuations at $y^+ = 15$ above each jet, in nominal friction velocities; drag change from the bulk velocity over the
second half, paired with the uncontrolled run of the same solver (negative = drag increase), mean ± std of 4 blocks:

| Policy | JAX-Fluids | finite-difference reference |
|---|---|---|
| opposition control | -13.3 ± 1.0 % | -12.5 ± 1.2 % |
| $\mathrm{sign}(u')$ | -27.4 ± 2.4 % | -24.7 ± 2.7 % |
| $\tanh(\cos(-60°)\,u' + \sin(-60°)\,v_n')$ | -18.3 ± 1.4 % | -16.6 ± 1.8 % |

All runs stay stable.

Cost: about 13 s per action (1859 solver steps) on one NVIDIA Quadro RTX 6000, about 11 s on an RTX A5000.

## Experimental per-cell variant

`ChannelFlowJXFEnv({"actuation": "tcflarge"})` returns `ChannelFlowJXFTCFlargeEnv`, the same channel with one
wall-normal actuator per wall cell of both walls (the actuation, sensors and reward of `TCFlarge_3D_Re207`). It is
an experimental option without a gym id and warns on construction: in the compressible solver the dense wall-plane
feedback drives acoustic waves that the sensors see within one interval.
