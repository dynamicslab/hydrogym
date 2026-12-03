"""Unit test: NekEnv.reset does not replace the restart files at the first episode of a v19 channel case.

Nek5000 (KTH Toolbox multi-step checkpoint) reads the restart files of the run folder one per time step during its
first steps, the last one after the first reset; files copied by that reset would mix two initial fields.
No Nek solver or MPI workers are needed.
"""

import pytest

pytest.importorskip("mpi4py")
pytest.importorskip("omegaconf")
pytest.importorskip("pandas")

from omegaconf import OmegaConf  # noqa: E402

from hydrogym.nek5000.env import NekEnv  # noqa: E402


def _env(version, episode):
    env = NekEnv.__new__(NekEnv)
    env.conf = OmegaConf.create({"simulation": {"solver_version": version}})
    env.restart_index = episode
    return env


@pytest.mark.parametrize(
    "version,episode,copy",
    [("v19", 1, False), ("v19", 2, True), ("v19", 5, True), ("v17", 1, True), ("v17", 3, True)],
)
def test_copy_restart_at_reset(version, episode, copy):
    assert _env(version, episode)._copy_restart_at_reset() is copy


def test_legacy_configuration_without_simulation_section():
    env = NekEnv.__new__(NekEnv)
    env.conf = OmegaConf.create({"runner": {}})
    env.restart_index = 1
    assert env._copy_restart_at_reset() is True


def test_channel_cases_reload_restart_on_rsets():
    """The channel cases read the restart set again on RSETS (drl/drl_main.f), with zero actuation."""
    import re
    from pathlib import Path

    cases = Path(__file__).resolve().parents[1] / "third_party" / "nek5000" / "cases"
    srcs = [(cases / c / "drl" / "drl_main.f").read_text() for c in ("large_channel", "mini_channel")]
    assert srcs[0] == srcs[1]
    src = srcs[0]
    rsets = src[src.index("case ('RSETS')") : src.index("case ('EVOLV')")]
    assert "call rzero(actions" in rsets and "call drl_restart_reload(0,rs_done)" in rsets
    assert "call drl_restart_reload(1,rs_done)" in src
    body = re.search(r"subroutine drl_restart_reload\(ireq,ldone\)(.*?)^      end$", src, flags=re.S | re.M).group(1)
    assert "chkptms_restart_read" in body and "chkptms_nsnap" in body
