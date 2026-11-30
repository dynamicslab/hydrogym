#!/usr/bin/env bash
#
# Run NEK5000 PettingZoo tests with MPMD coupling.
# Config is loaded automatically from HuggingFace (environment_config.yaml).
#
# Usage:
#     ./run_pettingzoo_docker.sh                    # Test only
#     ./run_pettingzoo_docker.sh train              # Train SB3 agent
#     ./run_pettingzoo_docker.sh train pettingzoo_tcfmini_re180.yml    # a file name in examples/nek5000/configs

set -e

# Python environment: the HydroGym container images have it in /opt/venvs;
# elsewhere, activate your own environment before running this script.
if [ -f /opt/venvs/hydrogym/bin/activate ]; then source /opt/venvs/hydrogym/bin/activate; fi
# Nek5000 case executable: in the images /opt/nek5000/cases/mini_channel/nek5000;
# elsewhere, put the directory of your mini_channel build on PATH.
if [ -d /opt/nek5000/cases/mini_channel ]; then export PATH=/opt/nek5000/cases/mini_channel:$PATH; fi

export OMP_NUM_THREADS=1

# Configuration
WORK_DIR="./train_run"
# Local copy of the environment files, used when the Hugging Face Hub is
# unreachable (compute nodes without internet; see prepare_workspace.py).
LOCAL_DIR="${LOCAL_DIR:-$PWD/packaged_envs}"
# Extra mpirun options, e.g. MPIRUN_ARGS=--oversubscribe on machines with
# fewer cores than MPI ranks (Open MPI 5 counts slots by physical core).
MPIRUN_ARGS="${MPIRUN_ARGS:-}"
ENV_NAME="TCFmini_3D_Re180"
NPROC_NEK=10
NUM_STEPS=100
TOTAL_TIMESTEPS=50000
MODE="${1:-test}"  # test or train
CONFIG_FILE="${2:-pettingzoo_tcfmini_re180.yml}"
# Convert CONFIG_FILE to absolute path
CONFIG_FILE=$(realpath "../../configs/$CONFIG_FILE")

echo "=== NEK5000 PettingZoo (SuperSuit) ==="
echo "Mode: $MODE"
echo "Environment: $ENV_NAME"
echo "Nek5000 procs: $NPROC_NEK"
echo "Config file: $CONFIG_FILE"
echo ""

if [ "$MODE" == "train" ]; then
    echo "=== Training SB3 Agent (SuperSuit Production Wrapper) ==="

    # Prepare workspace
    python ../prepare_workspace.py \
        --local-dir "$LOCAL_DIR" \
        --env "$ENV_NAME" \
        --work-dir "$WORK_DIR" \
        --cache-dir "$HOME/.cache/hydrogym"

    cd "$WORK_DIR" || exit 1

    mpirun --use-hwthread-cpus ${MPIRUN_ARGS} \
        -np 1 python ../train_sb3_pettingzoo.py \
            --env "$ENV_NAME" \
            --local-dir "$LOCAL_DIR" \
            --nproc ${NPROC_NEK} \
            --config-file "$CONFIG_FILE" \
            --total-timesteps ${TOTAL_TIMESTEPS} \
            --algo PPO \
        : \
        -np ${NPROC_NEK} bash -c "nek5000 > /dev/null 2>&1"

else
    echo "=== Testing PettingZoo Interface ==="

    # Prepare workspace
    python ../prepare_workspace.py \
        --local-dir "$LOCAL_DIR" \
        --env "$ENV_NAME" \
        --work-dir "$WORK_DIR" \
        --cache-dir "$HOME/.cache/hydrogym"

    cd "$WORK_DIR" || exit 1

    mpirun --use-hwthread-cpus ${MPIRUN_ARGS} \
        -np 1 python ../test_nek_pettingzoo.py \
            --env "$ENV_NAME" \
            --local-dir "$LOCAL_DIR" \
            --steps ${NUM_STEPS} \
            --nproc ${NPROC_NEK} \
            --config-file "$CONFIG_FILE" \
        : \
        -np ${NPROC_NEK} nek5000
fi

EXIT_CODE=$?

if [ $EXIT_CODE -eq 0 ]; then
    echo "✓ Completed successfully!"
else
    echo "✗ Failed with exit code: $EXIT_CODE"
fi

exit $EXIT_CODE
