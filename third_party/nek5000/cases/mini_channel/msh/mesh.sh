#!/bin/bash
# Generate the mesh of the minimal channel from a .box file (run in this directory).
NEK_BIN="../../../solver/KTH_DRL_Framework/Nek5000/bin"
# the .box files are Git LFS files: a checkout without git-lfs has only the pointer text
if grep -lI '^version https://git-lfs' ./*.box ../*.box 2>/dev/null; then
    echo "ERROR: Git LFS pointer files instead of the .box files (install git-lfs, run 'git lfs pull' in the hydrogym repo)"
    exit 1
fi
"${NEK_BIN}/genbox"
"${NEK_BIN}/genmap"
mv box.re2 ../phill.re2
mv box.ma2 ../phill.ma2
