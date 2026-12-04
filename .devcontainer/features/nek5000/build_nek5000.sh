#!/bin/bash
# Build the nek5000 binaries of HydroGym's Nek5000 cases from a
# third_party/nek5000 tree. Shared by features/nek5000/postCreateCommand.sh
# (CUDA devcontainer, at container start) and rocm/Dockerfile.hydrogym-rocm
# (at image build time).
#   NEK_ROOT/solver/KTH_DRL_Framework/Nek5000   (submodule, core solver)
#   NEK_ROOT/solver/KTH_DRL_Framework/Toolbox   (submodule, KTH DRL toolbox)
#   NEK_ROOT/solver/DEC_DRL_Nek5000/             (submodule, different, older
#                                                 Nek5000 core: upstream
#                                                 v16.0.0)
#   NEK_ROOT/patches/DEC_DRL_Nek5000/*.patch     (the DRL changes to that
#                                                 core, one patch per file -
#                                                 see the README.md there)
#   NEK_ROOT/cases/<case>/                       (case source, committed)
#
# Two build flavors, mirroring the case's own committed compile_script. The
# two cores above are NOT interchangeable (see patches/DEC_DRL_Nek5000/README.md
# for the structural reasons why) - each flavor must stay pointed at its own:
#   - "kth":  mini_channel, large_channel - links against the KTH Toolbox
#             for the frame/mntrlog/rprm/tsrs DRL hooks (nekconfig -build-dep
#             + makenek + an explicit `make`, since makenek alone does not
#             always finish the build). Uses
#             NEK_CORE (KTH_DRL_Framework/Nek5000).
#   - "dec":  naca0012_200k, small_wing - self-contained case source (no
#             Toolbox dependency), built via the case's own compile_script,
#             pointed at the patched DEC_DRL_Nek5000 core via its override
#             arg. Uses NEK_CORE_DEC (DEC_DRL_Nek5000) - a distinctly-named
#             variable from NEK_CORE on purpose, so the two can never be
#             silently swapped in a future edit.
#
# Idempotent per case: skips a case if its binary already exists.
#
# Environment:
#   NEK_ROOT   the third_party/nek5000 tree (case binaries end up in NEK_ROOT/cases/<case>/nek5000)
#   CASES      comma-separated (default: mini_channel,large_channel,naca0012_200k,small_wing)
#   MPI_FC, MPI_CC  GNU-based MPI Fortran/C compiler wrappers
#   MPI_BIN    directory put first on PATH, so the bare mpif77/mpicc of the
#              vendored scripts resolve to the same wrappers

set -euo pipefail

: "${NEK_ROOT:?}" "${MPI_FC:?}" "${MPI_CC:?}" "${MPI_BIN:?}"
CASES="${CASES:-mini_channel,large_channel,naca0012_200k,small_wing}"
NEK_CORE="${NEK_ROOT}/solver/KTH_DRL_Framework/Nek5000"
TOOLBOX_SRC="${NEK_ROOT}/solver/KTH_DRL_Framework/Toolbox"
NEK_CORE_DEC="${NEK_ROOT}/solver/DEC_DRL_Nek5000"
CASES_DIR="${NEK_ROOT}/cases"

if [[ ! -d "${NEK_CORE}/bin" ]]; then
    echo "WARNING: Nek5000 core not found at ${NEK_CORE}."
    echo "Run 'git submodule update --init third_party/nek5000/solver/KTH_DRL_Framework/Nek5000 third_party/nek5000/solver/KTH_DRL_Framework/Toolbox' in the hydrogym repo on the host."
    exit 0
fi

# Only the "dec" flavor (naca0012_200k, small_wing) needs NEK_CORE_DEC - the
# "kth" flavor (mini_channel, large_channel) never touches it, so a missing
# submodule checkout shouldn't block cases that don't need it.
needs_dec=0
case ",${CASES}," in
    *,naca0012_200k,*|*,small_wing,*) needs_dec=1 ;;
esac
if [[ ${needs_dec} -eq 1 && ! -d "${NEK_CORE_DEC}/core" ]]; then
    echo "WARNING: DEC_DRL_Nek5000 core not found at ${NEK_CORE_DEC}, but CASES=${CASES} requests a case that needs it."
    echo "Run 'git submodule update --init third_party/nek5000/solver/DEC_DRL_Nek5000' in the hydrogym repo on the host."
    echo "Dropping naca0012_200k/small_wing from this run; mini_channel/large_channel are unaffected."
    CASES="$(echo ",${CASES}," | sed -e 's/,naca0012_200k,/,/g' -e 's/,small_wing,/,/g' -e 's/^,//' -e 's/,$//')"
    needs_dec=0
fi

chmod -R +x "${NEK_CORE}/bin" "${NEK_CORE}/core" "${TOOLBOX_SRC}" "${NEK_CORE_DEC}/core" 2>/dev/null || true

# NEK_CORE is a submodule pinned to plain upstream Nek5000, whose drive.f
# hands all of MPI_COMM_WORLD to nek_init - in hydrogym's MPMD launch that
# includes the Python controller rank, so DRL_main's MPI_INTERCOMM_CREATE
# hangs forever. The fix (split world rank 0 off before nek_init) can't be
# committed upstream, so it lives here as a patch applied to the checked-out
# submodule. Idempotent: skips if the reverse patch applies (already there).
DRIVE_PATCH="${NEK_ROOT}/patches/nek5000-drive-mpmd-comm-split.patch"
if git -C "${NEK_CORE}" apply --reverse --check "${DRIVE_PATCH}" 2>/dev/null; then
    echo "drive.f MPMD comm-split patch already applied."
elif git -C "${NEK_CORE}" apply "${DRIVE_PATCH}"; then
    echo "Applied drive.f MPMD comm-split patch to ${NEK_CORE}/core/drive.f"
else
    echo "ERROR: could not apply ${DRIVE_PATCH} to ${NEK_CORE} (submodule pin changed?)."
    echo "Without it, mini_channel/large_channel hang at the DRL MPMD handshake."
    exit 1
fi

# NEK_CORE_DEC is a submodule pinned to plain upstream Nek5000 v16.0.0. The
# DRL changes the wing cases need in that core (MPMD communicator split,
# episode restart loop in the solve driver, ...) live as one patch per
# modified file in patches/DEC_DRL_Nek5000/ and are applied to the checked-out
# submodule here. Idempotent per patch: skips one whose reverse applies.
if [[ ${needs_dec} -eq 1 ]]; then
    DEC_PATCH_DIR="${NEK_ROOT}/patches/DEC_DRL_Nek5000"
    shopt -s nullglob
    dec_patches=("${DEC_PATCH_DIR}"/*.patch)
    shopt -u nullglob
    if [[ ${#dec_patches[@]} -eq 0 ]]; then
        echo "ERROR: no patches found in ${DEC_PATCH_DIR}."
        echo "Without them, the naca0012_200k/small_wing binaries have no DRL coupling."
        exit 1
    fi
    for dec_patch in "${dec_patches[@]}"; do
        if git -C "${NEK_CORE_DEC}" apply --reverse --check "${dec_patch}" 2>/dev/null; then
            echo "DEC_DRL_Nek5000: $(basename "${dec_patch}") already applied."
        # --whitespace=nowarn: the patched Fortran lines keep the trailing
        # blanks of the original sources.
        elif git -C "${NEK_CORE_DEC}" apply --whitespace=nowarn "${dec_patch}"; then
            echo "DEC_DRL_Nek5000: applied $(basename "${dec_patch}")"
        else
            echo "ERROR: could not apply ${dec_patch} to ${NEK_CORE_DEC} (submodule pin changed?)."
            exit 1
        fi
    done
fi

build_kth_case() {
    local case_dir="$1" case_name="$2" pplist="$3" usr="$4"

    cd "${case_dir}"
    export NEK_SOURCE_ROOT="${NEK_CORE}"
    export TOOLBOX_SRC="${TOOLBOX_SRC}"
    # shellcheck disable=SC1091
    source "${TOOLBOX_SRC}/toolbox_path.sh"
    # The vendored case makefile_usr.inc files reference $(MONITOR_SRC) and
    # $(RUNPARAM_SRC), but this Toolbox fork's toolbox_path.sh exports the
    # same directories under different names (MNTR_SRC, RPRM_SRC) - alias
    # them rather than editing the vendored case files.
    export MONITOR_SRC="${MNTR_SRC}"
    export RUNPARAM_SRC="${RPRM_SRC}"
    export CASE="${case_name}"
    # Explicit paths, not bare mpif77/mpicc - in the CUDA devcontainer those
    # resolve to NVHPC's compilers since HPCX is first on PATH (see
    # base/Dockerfile.base).
    # makefile_usr.inc's own rules for mntrlog.o/mntrtmr.o/rprm.o etc invoke
    # $(F77) directly (not $(FC)) with no other -I flags of their own, so
    # F77 needs the same TOOLBOX_INC include paths baked in as FC - without
    # them, compiling Toolbox sources fails with "Cannot open included file
    # 'FRAMELP'" (it lives under Toolbox/driver/frame, one of TOOLBOX_INC's
    # -I entries).
    export FC="${MPI_FC} ${TOOLBOX_INC:-}"
    export F77="${MPI_FC} ${TOOLBOX_INC:-}"
    export CC="${MPI_CC}"
    # Belt-and-suspenders: makenek's generated Makefile/makefile_usr.inc can
    # reference $(F77) resolved from a bare `mpif77` at generation time
    # rather than the FC/F77 exported above (same PATH-order trap as
    # elsewhere - HPCX's nvfortran is first on PATH, and it doesn't
    # understand gfortran flags like -fdefault-real-8/-std=legacy).
    export PATH="${MPI_BIN}:${PATH}"
    export PPLIST="${pplist}"
    export USR="${usr}"
    export USR_LFLAGS=""
    unset CFLAGS FFLAGS CXXFLAGS LDFLAGS CPPFLAGS

    # makenek.inc's "clean"/"-build-dep" paths prompt interactively
    # ("do you want to clean/rebuild all 3rd party dependencies too? [N]")
    # with no way to pass a default non-interactively - </dev/null makes
    # `read` hit EOF immediately instead of hanging forever waiting for a
    # TTY that doesn't exist in this context; empty input falls through to
    # the shown [N] default either way.
    "${NEK_SOURCE_ROOT}/bin/nekconfig" -build-dep < /dev/null
    "${NEK_SOURCE_ROOT}/bin/makenek" clean < /dev/null 2>&1 | tail -20 || true
    "${NEK_SOURCE_ROOT}/bin/makenek" "${CASE}" < /dev/null 2>&1 | tail -20 || true
    make -j4 2>&1 | tee make.log
}

build_dec_case() {
    local case_dir="$1" case_name="$2"

    cd "${case_dir}"
    chmod +x compile_script
    # compile_script hardcodes bare CC="mpicc"/F77="mpif77" internally (it's
    # vendored case source, left untouched) - putting MPI_BIN first on PATH
    # makes those resolve to the GNU-based wrappers (in the CUDA devcontainer
    # the apt OpenMPI ones via update-alternatives, instead of NVHPC's, which
    # are first on PATH by default - see base/Dockerfile.base).
    # $2 overrides compile_script's default SOURCE_ROOT
    # (../../solver/DEC_DRL_Nek5000, which already resolves to the same
    # place) - passed explicitly so this never silently drifts if either
    # path changes. Unlike the KTH path, DEC_DRL_Nek5000's makenek.inc runs
    # unconditionally (no config_nek, no interactive 3rd-party-deps prompt),
    # so no </dev/null guard is needed here.
    local script=compile_script
    if [[ "$(uname -m)" == aarch64 ]]; then
        # compile_script sets -mcmodel=medium/large (x86_64 code models);
        # GCC on aarch64 has no medium model, and its large model does not
        # work with PIE. The default (small) model addresses 4 GB of static
        # data there, plenty for these cases. Built from a copy, so the
        # vendored script stays untouched.
        sed -E 's/ -mcmodel=(medium|large)//' compile_script > compile_script.aarch64
        script=compile_script.aarch64
    fi
    PATH="${MPI_BIN}:${PATH}" bash "${script}" "${case_name}" "${NEK_CORE_DEC}"
}

IFS=',' read -ra CASE_LIST <<< "${CASES}"
for case in "${CASE_LIST[@]}"; do
    CASE_DIR="${CASES_DIR}/${case}"

    if [[ ! -d "${CASE_DIR}" ]]; then
        echo "WARNING: unknown case '${case}' (no directory at ${CASE_DIR}), skipping."
        continue
    fi

    if [[ -f "${CASE_DIR}/nek5000" ]]; then
        echo "${case}: binary already present at ${CASE_DIR}/nek5000 - skipping build."
        continue
    fi

    # The case sources (*.usr, *.par) are Git LFS files, like the meshes: a
    # checkout without git-lfs has only the pointer text, which makenek would
    # hand to the compiler.
    lfs_pointers="$(grep -lI '^version https://git-lfs' "${CASE_DIR}"/*.usr "${CASE_DIR}"/*.par 2>/dev/null || true)"
    if [[ -n "${lfs_pointers}" ]]; then
        echo "ERROR: Git LFS pointer files instead of the case sources (install git-lfs, run 'git lfs pull' in the hydrogym repo):"
        echo "${lfs_pointers}"
        exit 1
    fi

    echo "=== Building Nek5000 case: ${case} ==="
    # Each case builds in its own subshell: build_kth_case exports FC/CC/
    # TOOLBOX_INC etc (needed since Nek5000's generated makefile reads them
    # via $(FC) for core files, not just via the compile_script's own local
    # vars), and without a subshell those exports leak into the next case's
    # build via this script's own environment - e.g. a DEC-flavor case
    # picking up the previous KTH case's Toolbox -I flags and double-
    # declaring symbols already provided by its own core includes.
    case "${case}" in
        mini_channel)
            ( build_kth_case "${CASE_DIR}" phill "MPIIO DRL TSRS" \
                "frame.o mntrlog_block.o mntrlog.o mntrtmr_block.o mntrtmr.o rprm_block.o rprm.o io_tools_block.o io_tools.o chkpt.o chkptms.o comm_mpi_tool.o map2D.o stat.o stat_IO.o math_tools.o misc.o drl_main.o drl_state.o drl_reward.o drl_IO.o drl_action.o drl_init.o drl_power.o tsrs.o tsrs_IO.o pts_redistribute.o" )
            ;;
        large_channel)
            ( build_kth_case "${CASE_DIR}" tcf "MPIIO DRL BDFD TSRS" \
                "frame.o mntrlog_block.o mntrlog.o mntrtmr_block.o mntrtmr.o rprm_block.o rprm.o io_tools_block.o io_tools.o chkpt.o chkptms.o comm_mpi_tool.o map2D.o stat.o stat_IO.o math_tools.o drl_main.o drl_state.o drl_reward.o drl_IO.o drl_action.o drl_init.o drl_power.o tsrs.o tsrs_IO.o pts_redistribute.o bdforce.o" )
            ;;
        naca0012_200k)
            ( build_dec_case "${CASE_DIR}" naca_wing )
            ;;
        small_wing)
            ( build_dec_case "${CASE_DIR}" small_wing )
            ;;
        *)
            echo "WARNING: no build recipe registered for case '${case}', skipping."
            continue
            ;;
    esac

    if [[ -f "${CASE_DIR}/nek5000" ]]; then
        echo "=== ${case} build successful: ${CASE_DIR}/nek5000 ==="
    else
        echo "ERROR: ${case} build failed - nek5000 binary not found"
        exit 1
    fi
done
