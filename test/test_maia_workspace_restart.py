"""A run directory whose restart file is no longer the environment's (m-AIA wrote its end state there) is relinked
to the environment's restart before the first reset (``MaiaFlowEnv._restore_workspace_restart``)."""

import os

import pytest

pytest.importorskip("mpi4py")
pytest.importorskip("omegaconf")

from hydrogym.maia.env_core import MaiaFlowEnv  # noqa: E402

PROPS = {"useNonSpecifiedRestartFile": True, "outputDir": "out_lb/"}


def _env(tmp_path, props=PROPS, solver_type="MAIA_LB"):
    data = tmp_path / "env_data"
    data.mkdir()
    (data / "restart_.Netcdf").write_bytes(b"developed state")
    env = MaiaFlowEnv.__new__(MaiaFlowEnv)
    env.SOLVER_TYPE = solver_type
    env.env_data_path = str(data)
    env.environment_name = "Test_2D_Re100"
    env.runtime_property_file_data = dict(props)
    run = tmp_path / "run"
    (run / "out_lb").mkdir(parents=True)
    return env, data / "restart_.Netcdf", run


def test_end_state_written_by_the_solver_is_replaced(tmp_path, monkeypatch):
    env, source, run = _env(tmp_path)
    # what m-AIA leaves after a run with restartInterval > 0: the link renamed to _bkp, its end state as the file
    (run / "out_lb" / "restart_.Netcdf_bkp").symlink_to(source)
    (run / "out_lb" / "restart_.Netcdf").write_bytes(b"end state of the previous run")
    monkeypatch.chdir(run)
    with pytest.warns(RuntimeWarning, match="links to the environment's restart again"):
        env._restore_workspace_restart()
    target = run / "out_lb" / "restart_.Netcdf"
    assert target.is_symlink() and os.path.realpath(target) == os.path.realpath(source)
    assert (run / "out_lb" / "restart_.Netcdf.previous_run").read_bytes() == b"end state of the previous run"


def test_link_to_another_file_is_replaced(tmp_path, monkeypatch):
    env, source, run = _env(tmp_path)
    other = tmp_path / "other.Netcdf"
    other.write_bytes(b"x")
    (run / "out_lb" / "restart_.Netcdf").symlink_to(other)
    monkeypatch.chdir(run)
    with pytest.warns(RuntimeWarning):
        env._restore_workspace_restart()
    assert os.path.realpath(run / "out_lb" / "restart_.Netcdf") == os.path.realpath(source)
    assert other.read_bytes() == b"x"


def test_prepared_run_directory_is_untouched(tmp_path, monkeypatch, recwarn):
    env, source, run = _env(tmp_path)
    (run / "out_lb" / "restart_.Netcdf").symlink_to(source)
    monkeypatch.chdir(run)
    env._restore_workspace_restart()
    assert os.path.realpath(run / "out_lb" / "restart_.Netcdf") == os.path.realpath(source)
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


@pytest.mark.parametrize(
    "props,solver_type",
    [
        (PROPS, "MAIA_STRCTRD"),  # structured solver: own restart handling
        ({"useNonSpecifiedRestartFile": False, "outputDir": "out_lb/"}, "MAIA_LB"),  # step-numbered restart files
    ],
)
def test_other_configurations_are_untouched(tmp_path, monkeypatch, props, solver_type):
    env, source, run = _env(tmp_path, props, solver_type)
    (run / "out_lb" / "restart_.Netcdf").write_bytes(b"user file")
    monkeypatch.chdir(run)
    env._restore_workspace_restart()
    assert (run / "out_lb" / "restart_.Netcdf").read_bytes() == b"user file"


def test_outside_a_run_directory_nothing_happens(tmp_path, monkeypatch):
    env, source, run = _env(tmp_path)
    monkeypatch.chdir(tmp_path)  # no out_lb/restart_.Netcdf here
    env._restore_workspace_restart()
    assert not (tmp_path / "out_lb").exists()


def test_restart_dir_and_per_solver_keys(tmp_path, monkeypatch):
    props = {"useNonSpecifiedRestartFile": True, "outputDir": {"default": "out/"}, "restartDir": {"0": "rst/"}}
    env, source, run = _env(tmp_path, props)
    (run / "rst").mkdir()
    (run / "rst" / "restart_.Netcdf").write_bytes(b"stale")
    monkeypatch.chdir(run)
    with pytest.warns(RuntimeWarning):
        env._restore_workspace_restart()
    assert os.path.realpath(run / "rst" / "restart_.Netcdf") == os.path.realpath(source)
