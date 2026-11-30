# Patches for the Nek5000 v16.0.0 core (`solver/DEC_DRL_Nek5000`)

`../../solver/DEC_DRL_Nek5000` is a git submodule of upstream
[Nek5000](https://github.com/Nek5000/Nek5000), pinned to the v16.0.0 release
merge (`fb08cf04b0744df6073683c19f142580f162180f`, "Merge pull request #171
from Nek5000/release/v16.0.0"). The wing cases (`cases/naca0012_200k`,
`cases/small_wing`) are written against this core. It is not interchangeable
with the newer core in `solver/KTH_DRL_Framework/Nek5000` used by the channel
cases (inlined gslib in `jl/`, `.rea` input, no KTH Toolbox), so do not
advance the pin.

Every file that differs from upstream is one patch in this directory, named
after the file it modifies (`/` replaced by `-`). Each patch touches exactly
one file and they are independent of each other.

| Patch | Change |
|---|---|
| `core-drive.f.patch` | main program: split world rank 0 (the Python controller of the MPMD launch) off and run Nek5000 on the remaining ranks |
| `core-drive1.f.patch` | `nek_solve`: episode loop with `drl_if_restart` / `drl_chkpt_reset` (defined in the cases' `drl/drl_main.f`) |
| `core-comm_mpi.f.patch` | `MPI_TAG_UB` queried on the session communicator; the upstream lower-bound check is disabled |
| `core-singlmesh.f.patch` | duplicate the communicator passed in instead of `MPI_COMM_WORLD` |
| `core-multimesh.f.patch` | size and rank from the session communicator |
| `core-prepost.f.patch` | output file counters are reset once per run (DRL sets `ISTEP = 0` mid-run) |
| `core-makenek.patch` | `G="-g"` |
| `core-makenek.inc.patch` | flags for the Cray `ftn` wrapper |
| `tools-genmap-SIZE.patch` | `lelm = 1 000 000` |

## Applying

`.devcontainer/features/nek5000/build_nek5000.sh` applies the patches before it
builds the wing cases. By hand, from the repository root:

    git submodule update --init third_party/nek5000/solver/DEC_DRL_Nek5000
    for p in third_party/nek5000/patches/DEC_DRL_Nek5000/*.patch; do
        git -C third_party/nek5000/solver/DEC_DRL_Nek5000 apply "$(pwd)/$p"
    done

The submodule has `ignore = dirty` in `.gitmodules`, so the patched working
tree does not show up in `git status` of HydroGym.

## Changing a patch

Edit the file in the patched submodule and regenerate its patch:

    cd third_party/nek5000/solver/DEC_DRL_Nek5000
    git diff -- core/drive1.f > ../../patches/DEC_DRL_Nek5000/core-drive1.f.patch

The patch files are applied verbatim; do not reformat them (trailing whitespace
is part of the patched Fortran lines).

## Licence

Nek5000 is GNU GPL v3 or later (`LICENSE` in the submodule); the patches modify
its source files and are under the same terms.
