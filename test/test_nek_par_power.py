"""The v19 Nek5000 channel cases (TCFlarge, TCFmini): power mode in userParam09 of the .par, channel drl_power.f."""

import re
import shutil
from pathlib import Path

import pytest

pytest.importorskip("mpi4py")  # hydrogym.nek5000.env (imported by nek_utils) needs mpi4py and pandas
pytest.importorskip("omegaconf")
pytest.importorskip("pandas")
from omegaconf import OmegaConf  # noqa: E402

from hydrogym.nek5000.nek_lib.nek_utils import (  # noqa: E402
    NEK_INIT,
    V19_POWER_PARAM,
    read_par_power_mode,
    write_par_from_config,
    write_par_power_mode,
)

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "third_party" / "nek5000" / "cases"

# The .par of the TCFlarge_3D_Re207 package (no userParam09)
PAR = """# nek parameter file
[GENERAL]
stopAt = numSteps
dt = -2.000e-03

#------DRL SETUP-------
userParam01 = 25
userParam02 = 1
userParam07 = 0.0
userParam08 = 1
#---------------------

[PROBLEMTYPE]
stressFormulation = no
"""


def _general(text):
    return text.split("[PROBLEMTYPE]")[0]


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_write_par_power_mode_inserts_in_general(tmp_path, mode):
    par = tmp_path / "tcf.par"
    par.write_text(PAR)
    assert read_par_power_mode(par) is None
    write_par_power_mode(par, mode)
    text = par.read_text()
    assert read_par_power_mode(par) == mode
    assert f"{V19_POWER_PARAM} = {mode}" in _general(text)
    # inserted right after the last userParam, the other entries unchanged
    lines = [ln.strip() for ln in text.splitlines()]
    assert lines[lines.index("userParam08 = 1") + 1].startswith(V19_POWER_PARAM)
    assert text.replace(f"{V19_POWER_PARAM} = {mode} \n", "") == PAR
    write_par_power_mode(par, 2)  # replaced, not duplicated
    assert par.read_text().count(V19_POWER_PARAM) == 1 and read_par_power_mode(par) == 2


def test_write_par_replaces_symlink(tmp_path):
    src = tmp_path / "cache.par"
    src.write_text(PAR)
    src.chmod(0o444)
    link = tmp_path / "tcf.par"
    link.symlink_to(src)
    write_par_power_mode(link, 1)
    assert not link.is_symlink() and read_par_power_mode(link) == 1
    assert read_par_power_mode(src) is None  # the cached file is untouched


def test_write_par_from_config(tmp_path):
    (tmp_path / "tcf.par").write_text(PAR)
    conf = OmegaConf.create({"simulation": {"CASENAME": "tcf"}, "power": {"power_sampling": "end"}})
    write_par_from_config(conf, str(tmp_path))
    assert read_par_power_mode(tmp_path / "tcf.par") == 2 and conf.simulation.power_mode == 2
    conf = OmegaConf.create({"simulation": {"CASENAME": "tcf"}, "power": {"enabled": False}})
    write_par_from_config(conf, str(tmp_path))
    assert read_par_power_mode(tmp_path / "tcf.par") == 0


def test_rewrite_rea_v19_writes_power_mode(tmp_path):
    from hydrogym.nek5000.configs import Config

    sim = OmegaConf.structured(Config()).simulation
    sim.CASENAME = "tcf"
    sim.power_mode = 1
    init = NEK_INIT(nek=sim, drl=OmegaConf.create({}), rank_folder=str(tmp_path))
    assert init.rewrite_REA_v19()
    assert read_par_power_mode(tmp_path / "tcf.par") == 1
    text = (tmp_path / "tcf.par").read_text()
    assert "[_CHKPT]\nREADCHKPT = yes" in text and "[_CHKPOINT]" not in text


@pytest.mark.parametrize("case,par", [("large_channel", "tcf.par"), ("mini_channel", "phill.par")])
def test_case_par_checkpoint_section(case, par):
    """The checkpoint module of the KTH Toolbox reads its parameters (READCHKPT ...) from the section _CHKPT."""
    text = (CASES / case / par).read_text()
    assert re.search(r"^\[_CHKPT\]", text, flags=re.M) and "[_CHKPOINT]" not in text


@pytest.mark.parametrize("case,par", [("large_channel", "tcf.par"), ("mini_channel", "phill.par")])
def test_case_par_samples_every_step(case, par):
    assert read_par_power_mode(CASES / case / par) == 1


def _routine(src, name):
    m = re.search(rf"^      subroutine {name}\(.*?^      end\n", src, flags=re.S | re.M)
    assert m, f"{name} not found"
    return m.group(0)


def test_channel_power_sources():
    """Both channel cases carry the same drl_power.f, hooked into drl_main.f and the builds; its cost-form kernel is
    the wing's (numerically tested in test_nek5000_power_kernel.py)."""
    large = (CASES / "large_channel" / "drl" / "drl_power.f").read_text()
    assert (CASES / "mini_channel" / "drl" / "drl_power.f").read_text() == large
    wing = (CASES / "naca0012_200k" / "drl" / "drl_power.f").read_text()
    assert _routine(large, "drl_power_kernel") == _routine(wing, "drl_power_kernel")
    assert "uparam(9)" in large
    for case in ("large_channel", "mini_channel"):
        main = (CASES / case / "drl" / "drl_main.f").read_text()
        assert "case ('POWER')" in main and "call drl_power_out" in main
        assert "call drl_power_sample(i_evolv)" in main and "call drl_power_reset" in main
        assert "drl_power.o" in (CASES / case / "compile_script").read_text()
        assert "drl/drl_power.f" in (CASES / case / "makefile_usr.inc").read_text()
        assert (CASES / case / "inc_src" / "DRL_POWER").exists()
    build = (ROOT / ".devcontainer" / "features" / "nek5000" / "build_nek5000.sh").read_text()
    assert build.count("drl_init.o drl_power.o") == 2
    for line in large.splitlines():  # fixed form: nothing past column 72
        assert line.startswith(("c", "C", "!")) or len(line) <= 72, line
