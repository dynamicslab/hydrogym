---
sidebar_position: 2
---

# Stenotic pipe (m-AIA)

`StenoticPipe_2D_Re100` and `StenoticPipe_3D_Re100` are pulsatile flows through a stenosed plane channel (2D) and an
axisymmetric stenosed pipe (3D), solved with the m-AIA lattice Boltzmann solver together with the temperature of the
fluid. The controller sets the inlet temperature and holds the temperature downstream of the stenosis at a set point
against the pulsation. Class `hydrogym.maia.envs.stenotic_pipe.StenoticPipe`, gym ids
`hydrogym-maia/StenoticPipe_2D_Re100-v0` and `hydrogym-maia/StenoticPipe_3D_Re100-v0`; the case data are the Hugging
Face environment folders of the same names. The case was set up by Mario Rüttgers (m-AIA boundary condition 1081).

| | |
|---|---|
| Geometry | length unit = pipe radius $R$ ($D = 2$): inlet at $x = -8$, outlet at $x = 20$, wall radius 1 except the cosine stenosis on $-2 \le x \le 2$ that halves the radius ($r = 0.5$ at $x = 0$); 2D: plane channel of height $D$ with this wall contour on both walls, 3D: axisymmetric pipe |
| Numerics | BGK lattice Boltzmann (D2Q9 / D3Q27) with a second distribution for the temperature (advection–diffusion, $Pr = 0.72$), Ma 0.03, uniform grid $D/50$ (2D, 35 176 cells) / $D/100$ (3D) |
| Flow | $Re = U D/\nu = 100$ with $U = Ma\,c_s$ the centre-line velocity of the steady part of the inflow. Inlet (BC 1081): $u = U\,[(1 - r^2) + 0.6\,\mathrm{Re}(1 - J_0(i^{3/2}\alpha r)/J_0(i^{3/2}\alpha))\sin\omega t]$, $r$ = distance from the axis over $R$, $\alpha = 3$, $\omega = \nu\alpha^2/D^2$: one period is 201 534 LB steps (2D) / 403 068 (3D) = 20 actions; walls at $T_w = 1$; outlet BC 4110 |
| Action | one value in $[-1, 1]$; inlet temperature $T_\mathrm{in} = 0.9 + 0.05\,a$ (`max_control` 0.05) |
| Interval | 10 077 LB steps (2D) / 20 153 (3D) per action = 1/20 of the pulsation period; an episode is 30 actions (1.5 periods) |
| Observation | `observation_type` (default `u`) at `probe_locations` (required by `from_hf`; the gym ids default to the 5 × 5 (× 5) grid on $x \in [-7, 1]$, $y\,(z) \in [-1, 1]$, `default_probe_locations(n_dim)`). Observable: `u`, `v`, `w` (3D), `rho`, `T`; probes outside the fluid read 0 |
| Reward | $-\lvert T(x_r) - T_\mathrm{ref}\rvert / T_\mathrm{scale}$ at $x_r = (2, 0[, 0])$, the end of the stenosis; $T_\mathrm{ref}, T_\mathrm{scale}$ = 0.9560, 0.0143 (2D) and 0.9776, 0.0127 (3D) (`reward_probe`, `reward_temperature_ref`, `reward_temperature_scale` in `environment_config.yaml`) |
| Power | heat added by the actuation, $C_P = (\Delta T_\mathrm{in}/T_w)\,Q/(U A)$ with $Q$ the volume flux through the inlet section (probe values of $u$ two cells downstream of the inlet) and $A$ the inlet area ($D$ per unit depth / $\pi D^2/4$); in `info` (`actuation_power`, `_positive`, `_abs`, `_per_actuator`), exactly 0 for a zero action, charged in the reward only with `power_weight > 0`. No drag coefficient |
| Start state | `restart_.Netcdf`, a developed uncontrolled state; m-AIA reloads its time step at every reset, so every episode starts at the same phase of the pulsation |

```python
import gymnasium as gym
import hydrogym.registration

# inside an MPMD launch: mpirun -np 1 python train.py : -np 8 maia properties_run.toml
env = gym.make("hydrogym-maia/StenoticPipe_2D_Re100-v0")
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
print(info["objective"]["temperature"], info["actuation_power"])
```

With `hydrogym.maia.from_hf("StenoticPipe_2D_Re100", probe_locations=[...])` the probes are chosen freely;
`obs_normalization_strategy="U_inf"` scales the velocities by `U_inf` and the temperature as
$(T - T_\mathrm{in,0})/(T_w - T_\mathrm{in,0})$ with $T_\mathrm{in,0} = 0.9$.

## Validation

Uncontrolled flow from the restart of `StenoticPipe_2D_Re100` (two pulsation periods = 40 actions):

| | |
|---|---|
| Developed state | period-to-period difference at 435 probes (centre line, seven cross-sections): $\max \lvert\Delta u\rvert = 2\times10^{-4}\,U$, $\max \lvert\Delta T\rvert = 9\times10^{-6}$; a second episode is bit-identical to the first |
| Reynolds number | $\nu = 0.00866$ (lattice units), $Re = U D/\nu = 100$; bulk velocity $0.665\,U$ ($Re_\mathrm{bulk} = 66.5$); time-mean centre-line velocity upstream of the stenosis $0.996\,U$ |
| Inflow | the profile at the inlet matches the boundary condition's formula within $0.13\,\%$ of $U$, the pulsation amplitude within 1 %. Two diameters downstream ($x = -4$) the oscillating part has relaxed to the exact plane-channel Womersley profile of the pulsation frequency ($Wo = R\sqrt{\omega/\nu} = 1.5$, relative $L_2$ difference 0.4 %; 4.1 % from the inlet shape) |
| Stenosis jet | time-mean centre-line velocity $1.76\,U$ at $x = 0.35$ (instantaneous maximum $2.77\,U$), $1.41\,U$ at the reward probe $x = 2$, back to $1.04\,U$ at $x = 8$; weak reverse flow next to the wall at $x = 2$ |
| Reward probe | $T(2, 0)$: mean 0.9571, standard deviation 0.0195, range 0.933–0.987 over a period; zero action: reward $-1.18$ on average (between $-2.16$ and $-0.06$) |

## m-AIA version

Boundary condition 1081 (pulsatile inflow with the inlet temperature as the control) is part of the m-AIA version
pinned by HydroGym 1.0.2 (`third_party/m-AIA`) and of the HydroGym 1.0.2 images. In that version the thermal solver
does not refresh the flow variables of the halo cells when it reloads the restart, so with more than one m-AIA rank
the observation returned by `reset()` can be stale at probes next to a domain boundary (the steps and rewards are not
affected). Serial runs are exact, and so are m-AIA versions that exchange the halo variables after loading the
restart.
