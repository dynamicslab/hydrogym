"""
Stenotic Pipe Environment
=========================

Thermal pulsatile flow through a stenosed pipe (2D: plane channel) on the m-AIA lattice Boltzmann solver.

Hugging Face cases ``StenoticPipe_2D_Re100`` and ``StenoticPipe_3D_Re100``:

* geometry (length unit = pipe radius R, diameter ``referenceLength`` D = 2): inlet at x = -8, outlet at x = 20,
  wall radius 1 except the cosine-shaped stenosis on -2 <= x <= 2 that halves the radius (radius 0.5 at x = 0). In 2D a
  plane channel of height D with the same wall contour on both walls, in 3D the axisymmetric pipe;
* BGK lattice Boltzmann with a second distribution for the temperature (``MAIA_LATTICE_BGK_THERMAL``: advection and
  diffusion, Pr = 0.72; D2Q9 / D3Q27), Ma 0.03, Re = U D / nu = 100 with U = Ma c_s the centre-line velocity of the
  steady part of the inflow; uniform grid D/50 (2D) and D/100 (3D);
* inlet (boundary condition 1081): pulsatile velocity profile
  ``u = U [(1 - r^2) + 0.6 Re(1 - J0(i^{3/2} alpha r) / J0(i^{3/2} alpha)) sin(omega t)]`` with ``r`` the distance
  from the axis over R, alpha = 3 and ``omega = nu alpha^2 / D^2`` (period 201534 LB steps in 2D, 403068 in 3D),
  and the inlet temperature ``T_in = 0.9 + a`` where ``a`` is the action; walls (2220) at T = 1
  (``initTemperatureKelvin``); outlet 4110;
* control: one action in [-1, 1] times ``max_control`` = 0.05, i.e. inlet temperature 0.85-0.95; one action =
  1/20 of the pulsation period (10077 LB steps in 2D, 20153 in 3D), an episode is 30 actions (1.5 periods);
* observation: the probe variables of ``observation_type`` (default ``u``) at ``probe_locations`` (required; the
  original probe grid is ``default_probe_locations(n_dim)``, also the default of the gym ids). The thermal solver
  returns u, v, (w), rho, T per point, so ``T`` is observable and ``p`` is not;
* reward: ``-|T(x_r) - T_ref| / T_scale`` at the reward probe ``x_r`` = (2, 0[, 0]) (end of the stenosis), with
  ``T_ref``, ``T_scale`` = 0.9560, 0.0143 (2D) and 0.9776, 0.0127 (3D) of the original setup (``reward_probe``,
  ``reward_temperature_ref``, ``reward_temperature_scale`` in the environment configuration): the controller holds the
  temperature downstream of the stenosis at a set point against the pulsation;
* restart: a developed uncontrolled state; m-AIA reloads the restart time step with the state, so every episode
  starts at the same phase of the pulsation.

The case was set up by Mario Rüttgers (m-AIA boundary condition 1081).

Actuation power (``info['actuation_power']`` etc.): the actuator heats or cools the inflow, so its power is the heat
it adds to the flow, ``P = rho c_p dT Q`` with ``dT = a * max_control`` the change of the inlet temperature and ``Q``
the volume flux through the inlet, normalised with ``rho c_p T_w U A`` (``T_w`` the wall temperature, ``A`` the inlet
area: D per unit depth in 2D, pi D^2 / 4 in 3D): ``C_P = (dT / T_w) Q / (U A)``. ``Q`` is integrated from the probe
values of u on the cross-section two cells downstream of the inlet. A zero action has exactly zero power; there is no
drag coefficient. Charged in the reward only with ``power_weight > 0``.

Timing of the MPMD loop as for all m-AIA environments: ``step(a_k)`` sets ``a_k``, advances one action interval with
it and returns the state at its end; ``reset()`` returns the state of the restart after the reinitialisation.
"""

import math
import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import toml

from hydrogym.maia.env_core import ConfigError, MaiaFlowEnv, register_environment
from hydrogym.power import power_forms

# Inlet temperature of the unactuated flow, set by m-AIA boundary condition 1081 (T_in = 0.9 + action).
INFLOW_TEMPERATURE = 0.9

# Reward constants of the original setup per dimension: reward probe, set-point temperature, temperature scale.
REWARD_DEFAULTS = {
    2: ([2.0, 0.0], 0.9560, 0.0143),
    3: ([2.0, 0.0, 0.0], 0.9776, 0.0127),
}


def default_probe_locations(n_dim: int) -> List[float]:
    """The observation probes of the original setup, flattened ``[x0, y0, (z0,) x1, ...]``.

    5 x 5 (x 5) points on x in [-7, 1], y (and z) in [-1, 1], in ``numpy.meshgrid`` order (y outermost).
    Points on or outside the wall (|y| = 1 where the wall is at |y| <= 1, and the corners in 3D) lie outside the fluid;
    m-AIA returns 0 for them.
    """
    xs = np.linspace(-7.0, 1.0, 5)
    ys = np.linspace(-1.0, 1.0, 5)
    if n_dim == 2:
        return [float(c) for y in ys for x in xs for c in (x, y)]
    if n_dim == 3:
        zs = np.linspace(-1.0, 1.0, 5)
        return [float(c) for y in ys for x in xs for z in zs for c in (x, y, z)]
    raise ValueError(f"n_dim must be 2 or 3, got {n_dim}")


def inlet_position(geometry_file: str, bc_id: int = 1081) -> float:
    """Smallest x of the geometry segment(s) with boundary condition ``bc_id`` (the inlet plane).

    Reads the segment files of ``geometry.toml``: 2D polylines (first line the number of points, then ``x y`` rows) or
    ASCII STL (``vertex x y z`` rows).
    """
    geo = toml.load(geometry_file)
    base = os.path.dirname(os.path.abspath(geometry_file))
    # dotted keys (BC.0 = ...) parse as tables, quoted ones ("BC.0" = ...) as flat keys
    bcs = {str(k): v for k, v in geo.get("BC", {}).items()}
    files = {str(k): v for k, v in geo.get("filename", {}).items()}
    for key, val in geo.items():
        m = re.fullmatch(r"BC\.(\d+)", key)
        if m is not None:
            bcs[m.group(1)] = val
        m = re.fullmatch(r"filename\.(\d+)", key)
        if m is not None:
            files[m.group(1)] = val
    xs = []
    for seg, val in bcs.items():
        if int(val) != bc_id:
            continue
        path = os.path.join(base, files[seg])
        with open(path) as f:
            lines = f.read().splitlines()
        if any(ln.strip().startswith("vertex") for ln in lines[:20]):
            xs += [float(ln.split()[1]) for ln in lines if ln.strip().startswith("vertex")]
        else:
            xs += [float(ln.split()[0]) for ln in lines[1:] if ln.strip()]
    if not xs:
        raise ConfigError(f"{geometry_file}: no segment with boundary condition {bc_id}")
    return min(xs)


class InletHeatPower:
    """Heat added by the inlet-temperature actuation, ``C_P = (dT / T_w) Q / (U A)`` (see the module docstring).

    ``Q`` is the volume flux through a cross-section of the pipe at ``x_section``, integrated with the midpoint rule
    from probe values of u: 2D ``n`` points across the channel (one per cell), 3D a polar grid (one ring per cell,
    ``n_theta`` points per ring).

    Args:
        x_section: x of the cross-section.
        radius: Pipe radius (half channel height in 2D) at the section.
        n_dim: 2 or 3.
        n_vars: Values per probe point returned by m-AIA.
        dX: Finest cell size.
        u_ref: Reference velocity U (lattice units).
        t_ref: Reference temperature T_w.
        n_theta: Points per ring in 3D.
    """

    def __init__(
        self,
        x_section: float,
        radius: float,
        n_dim: int,
        n_vars: int,
        dX: float,
        u_ref: float,
        t_ref: float,
        n_theta: int = 32,
    ):
        self.n_dim = int(n_dim)
        self.n_vars = int(n_vars)
        self.u_ref = float(u_ref)
        self.t_ref = float(t_ref)
        n = max(int(round(radius / dX)), 1)
        dr = radius / n
        if self.n_dim == 2:
            y = -radius + (np.arange(2 * n) + 0.5) * dr
            pts = np.stack([np.full_like(y, x_section), y], 1)
            self.weights = np.full(len(y), dr)  # per unit depth
            self.area = 2.0 * radius
        else:
            r = (np.arange(n) + 0.5) * dr
            th = (np.arange(n_theta) + 0.5) * 2.0 * math.pi / n_theta
            rr, tt = np.meshgrid(r, th, indexing="ij")
            pts = np.stack([np.full(rr.size, x_section), (rr * np.cos(tt)).ravel(), (rr * np.sin(tt)).ravel()], 1)
            self.weights = (rr * dr * 2.0 * math.pi / n_theta).ravel()
            self.area = math.pi * radius**2
        self.probe_coordinates = pts.ravel()
        self.last_volume_flux = float("nan")

    def volume_flux(self, data) -> float:
        """Volume flux through the section from the flat probe data of the section points (lattice velocity units)."""
        vals = np.asarray(data, dtype=float).reshape(-1, self.n_vars)
        return float(np.sum(self.weights * vals[:, 0]))

    def evaluate(self, data, commands) -> Dict:
        """Per-actuator power coefficient and cost forms for the inlet temperature changes ``commands``."""
        q = self.volume_flux(data)
        self.last_volume_flux = q
        d_t = np.asarray(commands, dtype=float).ravel()
        per = d_t / self.t_ref * (q / (self.u_ref * self.area))
        return {"per_actuator": per, "forms": power_forms(per)}


class StenoticPipe(MaiaFlowEnv):
    """
    Stenotic pipe (2D channel / 3D pipe) with the inlet temperature as the control (see the module docstring).

    Additional ``environment_config.yaml`` keys (``maia`` section), with the values of the original setup as defaults:
    ``reward_probe`` (coordinates), ``reward_temperature_ref``, ``reward_temperature_scale``.

    Observation types: ``u``, ``v``, ``w`` (3D), ``rho``, ``T``. With ``obs_normalization_strategy='U_inf'`` the
    velocities are scaled by ``U_inf``, the density by ``rho_inf`` and the temperature as ``(T - T_in) / (T_w - T_in)``
    (0 at the unactuated inlet temperature, 1 at the wall temperature).

    Attributes:
        numJetsInSimulation: Number of actuators of the solver (``lbNoJets`` = 1: the inlet temperature).
    """

    OBSERVATION_ORDER = ("u", "v", "w", "rho", "T")

    def __init__(self, env_config: Dict):
        """
        Initialize the stenotic pipe environment.

        Args:
            env_config: Environment configuration dictionary (see ``MaiaFlowEnv``).
        """
        super().__init__(env_config)
        props = self.runtime_property_file_data
        self.numJetsInSimulation = self._get_property(props, "lbNoJets")
        if self.num_inputs != 1 or int(self.numJetsInSimulation) != 1:
            raise ConfigError("StenoticPipe has one actuator (the inlet temperature): num_action_inputs = lbNoJets = 1")
        self.wall_temperature = float(props.get("initTemperatureKelvin", 1.0))

        probe, t_ref, t_scale = REWARD_DEFAULTS[self.nDim]
        cfg = self.cfg.maia
        self.reward_probe = [float(c) for c in cfg.get("reward_probe", probe)]
        if len(self.reward_probe) != self.nDim:
            raise ConfigError(f"reward_probe must have {self.nDim} coordinates, got {self.reward_probe}")
        self.reward_temperature_ref = float(cfg.get("reward_temperature_ref", t_ref))
        self.reward_temperature_scale = float(cfg.get("reward_temperature_scale", t_scale))
        self._reward_probe_values = None

        self.configure_observations()
        self.configure_probe_dimensions()
        self.set_observation_action_spaces()

        self.setup_normalization()
        self.setup_inlet_heat_power()

    # ------------------------------------------------------------------ probes
    def probe_variables(self) -> Tuple[str, ...]:
        """Values per probe point of the thermal solver: u, v, (w), rho, T and one unused slot (always 0).

        For thermal runs m-AIA writes the temperature into the pressure position (``PV->T == PV->P``) and leaves the
        last of its ``m_noVariables + 1`` values unset.
        """
        return ("u", "v", "rho", "T", "unused") if self.nDim == 2 else ("u", "v", "w", "rho", "T", "unused")

    def configure_observations(self) -> None:
        """Number of observations: one per probe and observed variable (``u``, ``v``, ``w`` (3D), ``rho``, ``T``)."""
        allowed = [n for n in self.OBSERVATION_ORDER if n in self.probe_variables()]
        bad = [n for n in self.observation_type if n not in allowed]
        if bad:
            raise ConfigError(f"StenoticPipe_{self.nDim}D: observation_type {bad} not available; choose from {allowed}")
        self.num_probes = int(len(self.probe_locations) / self.nDim)
        self.num_outputs = self.num_probes * sum(n in self.observation_type for n in allowed)

    def setup_normalization(self) -> None:
        """As ``MaiaFlowEnv.setup_normalization``; ``U_inf`` also scales the temperature (see the class docstring)."""
        if self.obs_normalization_strategy != "U_inf":
            return super().setup_normalization()
        scales = {
            "u": (0.0, self.cfg.maia.U_inf),
            "v": (0.0, self.cfg.maia.U_inf),
            "w": (0.0, self.cfg.maia.U_inf),
            "rho": (0.0, self.cfg.maia.rho_inf),
            "T": (INFLOW_TEMPERATURE, self.wall_temperature - INFLOW_TEMPERATURE),
        }
        names = [n for n in self.OBSERVATION_ORDER if n in self.observation_type and n in self.probe_variables()]
        self.obs_loc = np.concatenate([np.full(self.noProbes, scales[n][0]) for n in names])
        self.obs_scale = np.concatenate([np.full(self.noProbes, scales[n][1]) for n in names])

    def _read_probes(self):
        """Observation probes, power-model points and the reward probe in one request (one cached point list)."""
        self._power_probe_data = None
        self._reward_probe_values = None
        obs = np.asarray(self.probe_locations, dtype=float).ravel()
        power = self._probe_power_points()
        power = np.zeros(0) if power is None else power
        coords = np.concatenate([obs, power, np.asarray(self.reward_probe, dtype=float)])
        data = self.maiaInterface.getProbeData(coords.tolist())
        if data is None:  # non-root controller rank: m-AIA answers the root only
            return data
        data = np.asarray(data, dtype=float)
        nv = self.noProbeVars
        n_obs, n_pow = len(obs) // self.nDim * nv, len(power) // self.nDim * nv
        if n_pow:
            self._power_probe_data = data[n_obs : n_obs + n_pow]
        self._reward_probe_values = data[n_obs + n_pow : n_obs + n_pow + nv]
        return data[:n_obs]

    # ------------------------------------------------------------------ reward
    def get_reward(self) -> Tuple[float, Dict]:
        """``-|T(reward_probe) - reward_temperature_ref| / reward_temperature_scale``.

        Returns:
            Tuple of the reward and a dict with the reward-probe ``temperature`` and all its probe values (``probe``).
        """
        vals = self._reward_probe_values
        if vals is None:  # e.g. a caller that did not go through _read_probes
            vals = np.asarray(self.maiaInterface.getProbeData(list(self.reward_probe)), dtype=float)
        temperature = float(vals[self.probe_variables().index("T")])
        reward = -abs(temperature - self.reward_temperature_ref) / self.reward_temperature_scale
        return reward, {"temperature": temperature, "probe": np.array(vals, copy=True)}

    # ------------------------------------------------------------------ actuation power
    def setup_inlet_heat_power(self) -> None:
        """Build the ``InletHeatPower`` model (cross-section two cells downstream of the inlet)."""
        x_in = inlet_position(os.path.join(self.env_data_path, "geometry.toml"))
        self._power_kind = "inlet_heat"
        self._power_model = InletHeatPower(
            x_section=x_in + 2.0 * self.dX,
            radius=0.5 * self.referenceLength,
            n_dim=self.nDim,
            n_vars=self.noProbeVars,
            dX=self.dX,
            u_ref=self.Ma / math.sqrt(3.0),
            t_ref=self.wall_temperature,
        )

    def _probe_power_points(self) -> Optional[np.ndarray]:
        """Flat coordinates of the inlet cross-section of the power model."""
        if self._power_kind == "inlet_heat" and self._power_model is not None:
            return np.asarray(self._power_model.probe_coordinates, dtype=float).ravel()
        return super()._probe_power_points()

    def convert_action(self, action: np.ndarray) -> List[float]:
        """Inlet temperature change (``action * max_control``) for the solver: one value."""
        return [float(a) for a in np.atleast_1d(action)[: int(self.numJetsInSimulation)]]


register_environment("StenoticPipe", StenoticPipe)
