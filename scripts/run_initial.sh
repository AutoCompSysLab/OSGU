#!/bin/bash
# Initial 3D scene graph generation on an AI2-THOR FloorPlan sequence.
# Usage: bash scripts/run_initial.sh [SAVE_DIR]
#
# Expects (see README, "Dataset"):
#   ${OSGU_DATA_ROOT}/cam_params_AI2THOR.json
#   ${OSGU_DATA_ROOT}/FloorPlan/results/{frame*.jpg,depth*.png}
#   ${OSGU_DATA_ROOT}/FloorPlan/traj.txt
set -e

cd "$(dirname "${BASH_SOURCE[0]}")/.."

eval "$(conda shell.bash hook)"
conda activate OSGU

export OSGU_DATA_ROOT="${OSGU_DATA_ROOT:-./data}"
SAVE_DIR="${1:-./outputs/initial/FloorPlan}"
GPU="${GPU:-0}"

if [ -z "${OPENAI_API_KEY:-}" ]; then
    echo "OPENAI_API_KEY is not set. It is required for VLM tagging and object classification."
    exit 1
fi

echo "============================================"
echo "  Initial scene graph generation (GPU ${GPU})"
echo "  Data root: ${OSGU_DATA_ROOT}"
echo "  Save to:   ${SAVE_DIR}"
echo "============================================"

CUDA_VISIBLE_DEVICES="${GPU}" \
    python run_initial_scene_graph.py \
    --dataset ai2thor \
    --save_dir "${SAVE_DIR}"

echo "Done: ${SAVE_DIR}"
