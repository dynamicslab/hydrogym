"""
Collection of NEK5000 usage
"""

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from ...lfs import check_not_lfs_pointer
from ..configs import Runner as drl
from ..configs import Simulation as nek
from .writer_int_pos import write_channel

"""
A checklist of dependencies:

        - CASE.re2
        - CASE.ma2
        - CASE.par
        - SESSION.NAME
        - int_pos (if needed)
        - nek5000

"""

V17_PARAM_MAPPING = {
    "density": "p001",
    "viscosity": "p002",
    "numSteps": "p011",
    "dt": "p012",
    "writeInterval": "p015",
    "target_cfl": "p026",
    "writeLA2": "p070",
    "p_residualTol": "p021",
    "v_residualTol": "p022",
    "writePTS": "p051",
    "READCHKPT": "p076",
    "CHKPFNUMBER": "p067",
    "CHKPINTERVAL": "p075",
    "AVSTEP": "p087",
    "IOSTEP": "p088",
    "ndrl": "p089",
    "znmf_avg": "p090",
    "frame": "p092",
    "power_mode": "p096",
}

# Observation frame of the v17 wing case (p092, drl/drl_state.f normal_V_project), names as in the NekRS
# backend (probes.frame): wall = wall-tangent frame (default), hg_fortran = u_t = u n_y + v n_x (not a rotation).
FRAME_CODES = {"hg_fortran": 0, "wall": 1}


def _rea_value(nek, attr):
    """Value of a mapped configuration entry for the .rea file, or None if the configuration does not set it."""
    try:
        val = nek.get(attr) if hasattr(nek, "get") else getattr(nek, attr, None)
    except Exception:
        val = getattr(nek, attr, None)
    if val is None:
        return None
    if attr == "frame":
        if val not in FRAME_CODES:
            raise ValueError(f"simulation.frame must be one of {sorted(FRAME_CODES)}, got {val!r}")
        return float(FRAME_CODES[val])
    return val


# Power modes (p096 of the v17 wing cases, userParam09 of the v19 channel cases; drl/drl_power.f): every solver step
# of an action (mean) or its end
POWER_MODES = {"off": 0, "mean": 1, "end": 2}


def power_mode(conf):
    """p096 from the ``power`` section of a configuration: 0 without it (or enabled: false), else the sampling."""
    from omegaconf import OmegaConf

    from hydrogym.power import PowerConfig

    spec = conf.get("power", None) if hasattr(conf, "get") else None
    if spec is None:
        return POWER_MODES["off"]
    spec = dict(OmegaConf.to_container(spec, resolve=True)) if not isinstance(spec, dict) else dict(spec)
    if not spec.get("enabled", bool(spec)):
        return POWER_MODES["off"]
    return POWER_MODES[PowerConfig.from_config(spec).resolve_sampling("mean")]


# v19 (.par) channel cases (large_channel, mini_channel): userParam of the actuation power mode, read by
# drl/drl_power.f (UPARAM(9); UPARAM(8) is gllUnique of drl_init.f). Same codes as p096 of the wing.
V19_POWER_PARAM = "userParam09"


def _par_key_value(line):
    """(key, value) of a ``key = value`` line of a .par file (inline ``#`` comment removed), else None."""
    body = line.split("#", 1)[0]
    if "=" not in body:
        return None
    key, val = body.split("=", 1)
    return key.strip(), val.strip()


def read_par_power_mode(path):
    """Power mode (userParam09) of a v19 .par file, or None if the file has no such entry."""
    with open(path) as f:
        for line in f:
            kv = _par_key_value(line)
            if kv is not None and kv[0].lower() == V19_POWER_PARAM.lower():
                try:
                    return float(kv[1])
                except ValueError:
                    return None
    return None


def write_par_power_mode(path, mode):
    """
    Set userParam09 (actuation power mode) in the [GENERAL] section of a v19 .par file; insert it after the last
    userParam entry of that section (or at its end) if missing. A symbolic link (to the read-only cache) is replaced
    by a copy first. Nek5000 reads the .par once at start-up, so this must happen before the launch.
    """
    _own_copy(path)
    with open(path) as f:
        lines = f.readlines()
    entry = f"{V19_POWER_PARAM} = {int(mode)} \n"
    out, done, section, insert_at = [], False, None, None
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            if section == "GENERAL" and not done and insert_at is None:
                insert_at = len(out)
            section = stripped[1:-1].strip().upper()
        kv = _par_key_value(line)
        if kv is not None and section == "GENERAL":
            if kv[0].lower() == V19_POWER_PARAM.lower():
                out.append(entry)
                done = True
                continue
            if kv[0].lower().startswith("userparam"):
                insert_at = len(out) + 1
        out.append(line)
    if not done:
        if insert_at is None:
            insert_at = len(out)
        out.insert(insert_at, entry)
    with open(path, "w") as f:
        f.writelines(out)
    return path


def write_par_from_config(conf, folder):
    """
    v19 workspace: write simulation.power_mode (from the power section of the configuration) into the .par of the
    case as userParam09 before Nek5000 is launched. Returns the path of the .par file.
    """
    sim = conf.simulation
    sim["power_mode"] = power_mode(conf)
    path = os.path.join(folder, f"{sim.CASENAME}.par")
    return write_par_power_mode(path, sim["power_mode"])


def read_rea_params(path):
    """{pkey: value} of the mapped entries (V17_PARAM_MAPPING) of a .rea file."""
    keys = set(V17_PARAM_MAPPING.values())
    out = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) > 1 and parts[1] in keys:
                try:
                    out[parts[1]] = float(parts[0])
                except ValueError:
                    pass
    return out


def rea_mismatches(nek, path):
    """Mapped entries whose value in the .rea file differs from the configuration: [(pkey, attr, file, config)]."""
    have = read_rea_params(path)
    out = []
    for attr, pkey in V17_PARAM_MAPPING.items():
        val = _rea_value(nek, attr)
        if val is None or pkey not in have:
            continue
        if not np.isclose(float(val), have[pkey], rtol=1e-6, atol=1e-12):
            out.append((pkey, attr, have[pkey], float(val)))
    return out


def _own_copy(path):
    """Replace a symbolic link (e.g. to the read-only cache of the environment) by a copy before writing to it."""
    if os.path.islink(path):
        src = os.path.realpath(path)
        os.remove(path)
        shutil.copyfile(src, path)


def write_rea_from_config(conf, folder):
    """
    Write the configuration into the .rea file of a v17 workspace before Nek5000 is launched (Nek5000 reads the file
    once at start-up). A symbolic link (to the read-only cache) is replaced by a copy first. Sets
    simulation.power_mode from the power section. Returns the path of the .rea file.
    """
    sim = conf.simulation
    sim["power_mode"] = power_mode(conf)
    path = os.path.join(folder, f"{sim.CASENAME}.rea")
    NEK_INIT(nek=sim, drl=conf.get("runner", None), rank_folder=folder).rewrite_REA_v17()
    return path


class NEK_INIT:
    def __init__(self, nek: nek, drl: drl, rank_folder):
        """
        A class for initialization of NEK Dependencies
        nek:[dataclass]Simulation config
        drl:[dataclass]DRL config
        rank_folder:[str]target folders to run drl
        """
        self.nek = nek
        self.drl = drl
        self.rank_folder = rank_folder
        self.is_done = []

    def _is_v17(self) -> bool:
        version = getattr(self.nek, "solver_version", "v19")
        return "v17" in str(version).lower()

    def get_Case_Files(self):
        """
        Get required case files for running simulation
        IF it is complusory, it will be rewritten no matter if the file exists
        IF it is optional, it will NOT be covered if it Exist.
        """
        if self._is_v17():
            checklist = {
                "must": [
                    # Solver
                    "nek5000",
                    # Mesh
                    f"{self.nek.CASENAME}.re2",
                    f"{self.nek.CASENAME}.map",
                    f"{self.nek.CASENAME}.wall",
                    f"{self.nek.CASENAME}.restart",
                    # Time Series Probs
                    "stat_pts.in",
                    # Tripping
                    "forparam.i",
                ],
                "option": [
                    "SIZE",
                    f"mask_{self.nek.CASENAME}0.f00002",
                ],
            }
        else:
            checklist = {
                "must": [
                    # Solver
                    "nek5000",
                    # Mesh
                    f"{self.nek.CASENAME}.re2",
                    f"{self.nek.CASENAME}.ma2",
                    f"{self.nek.CASENAME}.usr",
                    "int_pos",
                ],
                "option": [
                    "SIZE",
                ],
            }
        for fname in checklist["must"]:
            from_file = os.path.join(self.nek.compile_path, fname)
            to_file = os.path.join(self.rank_folder, fname)
            if not os.path.exists(from_file):
                raise FileNotFoundError(f"[IO] {from_file} not EXIST!")
            else:
                # IF the file exist, we clean it to ensure everything works fine.
                if os.path.exists(to_file):
                    os.remove(to_file)
                    print(f"[IO] REMOVE EXIST: {to_file}")

                check_not_lfs_pointer(from_file)
                shutil.copy(from_file, to_file)  # keeps the mode (nek5000 is an executable)
                print(f"[IO] {to_file} COPIED", flush=True)

        for fname in checklist["option"]:
            from_file = os.path.join(self.nek.compile_path, fname)
            to_file = os.path.join(self.rank_folder, fname)
            if not os.path.exists(to_file):
                print(f"[IO] WARNING: {to_file} not EXIST", flush=True)
                shutil.copy(from_file, to_file)
            else:
                print(f"[IO] {to_file} EXIST", flush=True)
                pass

        return True

    def write_SESSION_NAME(self):
        """Write the session name and where the code should be executed"""

        solver_root = Path(self.rank_folder)
        fileName = os.path.join(solver_root, "SESSION.NAME")
        is_exist = os.path.exists(fileName)
        if is_exist:
            os.remove(fileName)
        command = "cd %s && touch SESSION.NAME" % solver_root
        subprocess.call(command, shell=True)
        command = "cd %s && echo %s > SESSION.NAME" % (solver_root, self.nek.CASENAME)
        subprocess.call(command, shell=True)
        command = "cd %s && echo $(pwd) >> SESSION.NAME" % solver_root
        subprocess.call(command, shell=True)
        print("[IO] SESSION NAME WRITTEN", flush=True)
        return True

    def rewrite_REA_v17(self):
        """
        Re-Write parameter files for NEK version <= 17.
        For the controllable params, please see config.
        """
        output_path = os.path.join(self.rank_folder, f"{self.nek.CASENAME}.rea")
        _own_copy(output_path)  # never write through a link into the cached environment

        with open(output_path, "r") as f:
            lines = f.readlines()
            updated_lines = []
            for line in lines:
                if "p" in line:
                    parts = line.split()
                    if len(parts) > 1 and parts[1] in V17_PARAM_MAPPING.values():
                        for attr, pkey in V17_PARAM_MAPPING.items():
                            if parts[1] == pkey:
                                val = _rea_value(self.nek, attr)
                                if val is not None:  # entries the configuration does not set keep the file value
                                    parts[0] = f"{val:.6E}"
                                    line = "\t".join(parts) + "\n"
                                break
                updated_lines.append(line)

        with open(output_path, "w") as f:
            f.writelines(updated_lines)

        return True

    def rewrite_REA_v19(self):
        """
        Write parameter files for NEK version >= 19
        """
        fname = os.path.join(self.rank_folder, f"{self.nek.CASENAME}.par")
        if os.path.islink(fname):
            os.remove(fname)  # a new file, never written through a link into the cached environment
        print(f"[IO] Writing .par file:\n{fname}", flush=True)
        with open(fname, "w") as fpar:
            fpar.write("# nek parameter file\n")

            # General Setup
            fpar.write("[GENERAL]\n")
            if self.nek.stopAt is not None:
                fpar.write("stopAt = %s   \n" % self.nek.stopAt)
                fpar.write("numSteps = %d \n" % self.nek.numSteps)

            fpar.write("dt = %.3e           \n" % self.nek.dt)
            fpar.write("timeStepper = %s  \n" % self.nek.timeStepper)
            fpar.write("variableDt = %s   \n" % self.nek.variableDt)
            fpar.write("\n")
            fpar.write("writeControl = %s \n" % self.nek.writeControl)
            fpar.write("writeInterval = %d\n" % self.nek.writeInterval)
            fpar.write("\n")
            fpar.write("dealiasing = %s   \n" % self.nek.dealiasing)
            fpar.write("filtering = %s    \n" % self.nek.filtering)
            fpar.write("filterWeight = %f \n" % self.nek.filterWeight)
            fpar.write("filterCutoffRatio = %f \n" % self.nek.filterCutoffRatio)
            fpar.write("\n")

            # DRL SETUP
            userp = 1
            fpar.write("#------DRL SETUP-------\n")
            fpar.write("userParam%02d = %s \n" % (userp, self.nek.ndrl))  # Number of DRL step
            userp += 1
            fpar.write("userParam%02d = %s \n" % (userp, self.nek.znmf_avg))  # Average Z-mode for DRL
            userp += 1
            fpar.write("userParam%02d = %s \n" % (userp, self.nek.y_sensing))  # Sensing plane location for DRL
            userp += 1
            fpar.write("userParam%02d = %s \n" % (userp, self.nek.retau))  # Reynolds number for reference channel
            userp += 1
            fpar.write("userParam%02d = %s \n" % (userp, self.nek.ys_bdf))  # Sensing plane location for Body-Force
            userp += 1
            fpar.write("userParam%02d = %s \n" % (userp, self.nek.amp_bdf))  # Amplitude for Body-Force
            userp += 1
            fpar.write("userParam%02d = %s \n" % (userp, self.nek.ret_bdf))  # Scale for Body-Force
            # userParam08 (gllUnique of drl_init.f) is left at its default 0, as in the released cases
            fpar.write("%s = %d \n" % (V19_POWER_PARAM, int(getattr(self.nek, "power_mode", 0) or 0)))  # power
            fpar.write("#---------------------\n")
            fpar.write("\n")

            # Problem Type
            fpar.write("[PROBLEMTYPE]\n")
            fpar.write("stressFormulation = %s\n" % self.nek.stressFormulation)
            fpar.write("variableProperties = %s\n" % self.nek.variableProperties)
            fpar.write("\n")

            # PRESSURE
            fpar.write("[PRESSURE]\n")
            fpar.write("residualTol = %e\n" % self.nek.p_residualTol)
            fpar.write("residualProj = %s\n" % self.nek.p_residualProj)
            fpar.write("\n")

            # VELOCITY
            fpar.write("[VELOCITY]\n")
            fpar.write("residualTol = %e\n" % self.nek.v_residualTol)
            fpar.write("residualProj = %s\n" % self.nek.v_residualProj)
            fpar.write("density = %f\n" % self.nek.density)
            fpar.write("viscosity = %f\n" % self.nek.viscosity)
            fpar.write("advection = %s\n" % self.nek.advection)
            fpar.write("\n")

            # _RUNPAR
            fpar.write("[_RUNPAR]\n")
            fpar.write("PARFWRITE = %s\n" % self.nek.PARFWRITE)
            fpar.write("outparfile = %s\n" % self.nek.PARFNAME)
            fpar.write("\n")

            # MONITOR
            fpar.write("[_MONITOR]\n")
            fpar.write("LOGLEVEL = %d\n" % self.nek.LOGLEVEL)
            fpar.write("WALLTIME = %s\n" % self.nek.WALLTIME)
            fpar.write("\n")

            # Checkpoint module of the KTH Toolbox (section _CHKPT); READCHKPT = yes: start from the restart files
            fpar.write("[_CHKPT]\n")
            fpar.write("READCHKPT = %s\n" % self.nek.READCHKPT)
            fpar.write("CHKPFNUMBER = %d\n" % self.nek.CHKPFNUMBER)
            fpar.write("CHKPINTERVAL = %d\n" % self.nek.CHKPINTERVAL)
            fpar.write("\n")

            # _STAT
            fpar.write("[_STAT]\n")
            fpar.write("AVSTEP = %d\n" % self.nek.AVSTEP)
            fpar.write("IOSTEP = %d\n" % self.nek.IOSTEP)
            fpar.write("\n")

            # _STAT
            fpar.write("[_TSRS]\n")
            fpar.write("SMPSTEP = %d\n" % self.nek.SMPSTEP)
            fpar.write("\n")
            fpar.close()
            print(f"[IO] WRITTEN .par file: {fname}", flush=True)
        return True

    def init_restart(self):
        """Copy the restart file to the target folder only if RSTART NOT EXIST"""

        restart_folder = os.path.join(self.nek.restart_folder, f"init_{self.drl.rank}")
        rs_list = os.listdir(restart_folder)
        rs_list = [f for f in rs_list if "rs" in f]

        rs_exist = os.listdir(self.rank_folder)
        rs_exist = [f for f in rs_exist if "rs" in f]

        if len(rs_exist) == 0:
            print("[INIT] IMPORTING RESTART FILES!", flush=True)
            for rsfile in rs_list:
                rsfile = os.path.join(restart_folder, rsfile)
                dst = os.path.join(self.rank_folder, os.path.basename(rsfile))
                if os.path.lexists(dst):
                    os.remove(dst)
                shutil.copyfile(rsfile, dst)  # contents only: the cached restarts are read-only
                print(f"[STB3] RS6 file RESET: {rsfile}", flush=True)
        else:
            file_example = rs_exist[0]
            loc = file_example.find("rs")
            rsx = int(file_example[loc + 2 : loc + 3])
            print(f"[INIT] {rsx} FILE!", flush=True)
            if len(rs_exist) < rsx // 2:
                print(
                    f"[INIT] {rsx} > {len(rs_list)}: IMPORTING RESTART FILES!",
                    flush=True,
                )
                for rsfile in rs_list:
                    rsfile = os.path.join(restart_folder, rsfile)
                    dst = os.path.join(self.rank_folder, os.path.basename(rsfile))
                    if os.path.lexists(dst):
                        os.remove(dst)
                    shutil.copyfile(rsfile, dst)  # contents only: the cached restarts are read-only
                    print(f"[STB3] RS6 file RESET: {rsfile}", flush=True)
            else:
                print("[INIT] File Exists no need to copy!", flush=True)

        return True

    def write_timeSeries(self):
        """Write the int_pos file for the case file"""
        is_done = write_channel(
            path=self.nek.compile_path,
            Ret=self.nek.retau,
            yplus=self.nek.y_sensing,
            Lx=self.nek.Lx,
            Lz=self.nek.Lz,
            Nx=self.nek.Nx,
            Nz=self.nek.Nz,
            lx1=self.nek.lx1,
        )
        return is_done

    def main(self):
        # -- Initialize Nek --
        if self._is_v17():
            self.is_done.append(self.get_Case_Files())
            self.is_done.append(self.write_SESSION_NAME())
            self.is_done.append(self.rewrite_REA_v17())
            self.is_done.append(self.init_restart())
        else:
            self.is_done.append(self.write_timeSeries())
            self.is_done.append(self.get_Case_Files())
            self.is_done.append(self.write_SESSION_NAME())
            self.is_done.append(self.rewrite_REA_v19())
            self.is_done.append(self.init_restart())

        if False not in self.is_done:
            return True
        else:
            return False


def remove_sch(current_path):
    file_list = os.listdir(current_path)
    file_list = [f for f in file_list if ".sch" in f]
    if len(file_list) > 0:
        for f in file_list:
            os.remove(os.path.join(current_path, f))
    return
