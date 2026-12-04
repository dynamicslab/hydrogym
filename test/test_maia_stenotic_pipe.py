"""m-AIA stenotic pipe (``StenoticPipe_{2D,3D}_Re100``): thermal probe layout, reward, inlet heat power, defaults.

No solver: the m-AIA interface is a fake that returns an analytic thermal field in the m-AIA layout
(u, v, (w), rho, T, unused slot) and the env objects are built without ``__init__``.
"""

import math

import gymnasium as gym
import numpy as np
import pytest

pytest.importorskip("mpi4py")
pytest.importorskip("omegaconf")

import hydrogym.maia as maia  # noqa: E402  (importing the package registers the env classes)
import hydrogym.registration  # noqa: E402,F401
from hydrogym.maia import env_core  # noqa: E402
from hydrogym.maia.envs.stenotic_pipe import (  # noqa: E402
    INFLOW_TEMPERATURE,
    InletHeatPower,
    StenoticPipe,
    default_probe_locations,
    inlet_position,
)
from hydrogym.power import PowerConfig  # noqa: E402

U = 0.03 / math.sqrt(3.0)


def field(pts, n_dim):
    """Thermal flow at the probe points in the m-AIA layout: Poiseuille u, small v (w), rho 1, T(x), unused 0."""
    x = pts[:, 0]
    r2 = np.sum(pts[:, 1:] ** 2, 1)
    u = U * np.clip(1.0 - r2, 0.0, None)
    t = 0.9 + 0.01 * (x + 8.0)
    cols = [u, 1e-4 * x] + ([2e-4 * x] if n_dim == 3 else []) + [np.ones_like(x), t, np.zeros_like(x)]
    return np.stack(cols, 1)


class FieldInterface:
    def __init__(self, n_dim):
        self.n_dim = n_dim
        self.requests = []
        self.controls = []

    def runTimeSteps(self, n):
        pass

    def setControlProperties(self, props):
        self.controls.append(list(np.atleast_1d(props)))

    def continueRun(self):
        pass

    def getProbeData(self, locations):
        self.requests.append(list(locations))
        return field(np.asarray(locations, dtype=float).reshape(-1, self.n_dim), self.n_dim).ravel()


def _env(n_dim=2, obs=("u",), weight=0.0):
    env = StenoticPipe.__new__(StenoticPipe)
    env.nDim = n_dim
    env.dX = 0.04 if n_dim == 2 else 0.02
    env.MAX_CONTROL = 0.05
    env.num_substeps_per_iteration = 3
    env.num_inputs = 1
    env.numJetsInSimulation = 1
    env.maiaInterface = FieldInterface(n_dim)
    env.probe_locations = default_probe_locations(n_dim)
    env.observation_type = list(obs)
    env.bcId = [0]
    env.obs_normalization_strategy = "none"
    env.iter = 0
    env.max_episode_steps = 30
    env.wall_temperature = 1.0
    env.reward_probe = [2.0, 0.0] if n_dim == 2 else [2.0, 0.0, 0.0]
    env.reward_temperature_ref = 0.9560
    env.reward_temperature_scale = 0.0143
    env.power_cfg = PowerConfig(weight=weight, cost="abs")
    env.configure_observations()
    env.configure_probe_dimensions()
    env.set_observation_action_spaces()
    env.setup_normalization()
    env._power_kind = "inlet_heat"
    env._power_model = InletHeatPower(-8.0 + 2 * env.dX, 1.0, n_dim, env.noProbeVars, env.dX, U, 1.0)
    return env


@pytest.mark.parametrize("name", ["StenoticPipe_2D_Re100", "StenoticPipe_3D_Re100"])
def test_from_hf_routes_names(monkeypatch, name):
    seen = {}

    class Capture:
        def __init__(self, env_config):
            seen.update(env_config)

    monkeypatch.setitem(env_core._ENVIRONMENT_REGISTRY, "StenoticPipe", Capture)
    maia.from_hf(name, local_fallback_dir="/nonexistent", probe_locations=[0.0, 0.0])
    assert seen["environment_name"] == name


@pytest.mark.parametrize("n_dim", [2, 3])
def test_default_probes_are_the_original_grid(n_dim):
    """Original setup: numpy.meshgrid(xp, yp[, zp]) raveled, x in [-7, 1], y (z) in [-1, 1], 5 points each."""
    xs, ys, zs = np.linspace(-7, 1, 5), np.linspace(-1, 1, 5), np.linspace(-1, 1, 5)
    grids = np.meshgrid(xs, ys) if n_dim == 2 else np.meshgrid(xs, ys, zs)
    ref = np.stack([g.ravel() for g in grids], 1).ravel()
    np.testing.assert_array_equal(default_probe_locations(n_dim), ref)
    name = f"StenoticPipe_{n_dim}D_Re100"
    spec = gym.spec(f"hydrogym-maia/{name}-v0")
    assert spec is not None
    defaults = hydrogym.registration._MAIA_ENVS[name]
    np.testing.assert_array_equal(defaults["probe_locations"], ref)


@pytest.mark.parametrize("n_dim", [2, 3])
def test_step_reads_thermal_layout_and_reward(n_dim):
    env = _env(n_dim, obs=("u", "T"))
    assert env.noProbeVars == n_dim + 3
    obs, r, term, trunc, info = env.step(np.array([0.5]))
    pts = np.asarray(env.probe_locations).reshape(-1, n_dim)
    ref = field(pts, n_dim)
    np.testing.assert_allclose(obs, np.r_[ref[:, 0], ref[:, n_dim + 1]], rtol=1e-12)
    t_r = 0.9 + 0.01 * 10.0  # reward probe at x = 2
    assert info["objective"]["temperature"] == pytest.approx(t_r)
    assert r == pytest.approx(-abs(t_r - 0.9560) / 0.0143)
    assert env.maiaInterface.controls[-1] == pytest.approx([0.025])
    # one request: observation probes, power-model points, reward probe
    req = env.maiaInterface.requests[-1]
    expected = list(env.probe_locations) + env._power_model.probe_coordinates.tolist() + env.reward_probe
    assert req == pytest.approx(expected)
    assert not term and not trunc


@pytest.mark.parametrize("n_dim", [2, 3])
def test_inlet_heat_power(n_dim):
    env = _env(n_dim)
    _, _, _, _, info0 = env.step(np.array([0.0]))
    assert info0["actuation_power"] == 0.0 and info0["actuation_power_abs"] == 0.0
    np.testing.assert_array_equal(info0["actuation_power_per_actuator"], [0.0])
    _, _, _, _, info = env.step(np.array([-1.0]))
    # Poiseuille flux: 2D Q = 4/3 U R (A = 2R), 3D Q = pi R^2 U / 2 (A = pi R^2); dT = -0.05, T_w = 1
    q_over_ua = 2.0 / 3.0 if n_dim == 2 else 0.5
    assert info["actuation_power"] == pytest.approx(-0.05 * q_over_ua, rel=2e-3)
    assert info["actuation_power_abs"] == pytest.approx(0.05 * q_over_ua, rel=2e-3)
    assert info["power_model"] == "inlet_heat" and info["actuation_power_valid"]


def test_power_weight_charges_abs():
    env = _env(2, weight=3.0)
    _, r, _, _, info = env.step(np.array([1.0]))
    t_r = 1.0
    assert r == pytest.approx(-abs(t_r - 0.9560) / 0.0143 - 3.0 * info["actuation_power_abs"], rel=1e-12)


def test_reset_power_info_is_zero():
    env = _env(2)
    info = env_core.MaiaFlowEnv._power_info(env, None, None)
    np.testing.assert_array_equal(info["actuation_power_per_actuator"], [0.0])


def test_pressure_is_not_observable():
    with pytest.raises(env_core.ConfigError, match="not available"):
        _env(2, obs=("u", "p"))
    with pytest.raises(env_core.ConfigError, match="not available"):
        _env(2, obs=("w",))


def test_u_inf_normalisation_of_temperature():
    env = _env(2, obs=("u", "T"))
    env.obs_normalization_strategy = "U_inf"

    class Cfg:
        class maia:
            U_inf = U
            rho_inf = 1.0

    env.cfg = Cfg
    env.setup_normalization()
    n = env.noProbes
    np.testing.assert_allclose(env.obs_loc, np.r_[np.zeros(n), np.full(n, INFLOW_TEMPERATURE)])
    np.testing.assert_allclose(env.obs_scale, np.r_[np.full(n, U), np.full(n, 1.0 - INFLOW_TEMPERATURE)])


def test_inlet_position_from_geometry(tmp_path):
    (tmp_path / "stl").mkdir()
    (tmp_path / "stl" / "in.stl").write_text("2\n-8.0\t-1.0\n-8.0\t1.0\n")
    (tmp_path / "stl" / "pipe.stl").write_text(
        "solid s\nfacet normal 1 0 0\nouter loop\nvertex -9 0 0\nvertex 1 0 0\nvertex 1 1 0\nendloop\nendfacet\n"
    )
    (tmp_path / "geometry.toml").write_text(
        'noSegments = 2\nfilename.0 = "stl/in.stl"\nfilename.1 = "stl/pipe.stl"\nBC.0 = 1081\nBC.1 = 2220\n'
    )
    assert inlet_position(str(tmp_path / "geometry.toml")) == -8.0
    assert inlet_position(str(tmp_path / "geometry.toml"), bc_id=2220) == -9.0
