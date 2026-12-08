#!/bin/bash
# Scene graph update: compares the initial scene graph against a new observation
# sequence and reports disappeared / appeared objects.
# Usage: bash scripts/run_update.sh [BEFORE_SCENE_DIR] [SAVE_DIR]
#
# Expects (see README, "Dataset"):
#   BEFORE_SCENE_DIR                       output of scripts/run_initial.sh
#   ${OSGU_DATA_ROOT}/FloorPlan/next_results/{frame*.jpg,depth*.png}
#   ${OSGU_DATA_ROOT}/FloorPlan/next_traj.txt
set -e

cd "$(dirname "${BASH_SOURCE[0]}")/.."

eval "$(conda shell.bash hook)"
conda activate OSGU

export OSGU_DATA_ROOT="${OSGU_DATA_ROOT:-./data}"
BEFORE_SCENE_DIR="${1:-./outputs/initial/FloorPlan}"
SAVE_DIR="${2:-./outputs/update/FloorPlan}"
NEW_TARGET_DIR="${OSGU_DATA_ROOT}/FloorPlan"
GPU="${GPU:-0}"

if [ -z "${OPENAI_API_KEY:-}" ]; then
    echo "OPENAI_API_KEY is not set. It is required for VLM tagging."
    exit 1
fi

# Scene-update thresholds (the remaining ones are inherited from mapping/pipeline_config.py)
TAU_IGGT_SIM=0.80
TAU_MATCH_DIST=0.25
TAU_NEW_DIST=0.25
MIN_CONSEC_FRAMES=1
MIN_TOTAL_DETECTIONS=1

echo "============================================"
echo "  Scene graph update (GPU ${GPU})"
echo "  Before:  ${BEFORE_SCENE_DIR}"
echo "  New:     ${NEW_TARGET_DIR}/next_results/"
echo "  Save to: ${SAVE_DIR}"
echo "============================================"

CUDA_VISIBLE_DEVICES="${GPU}" \
    python run_scene_graph_update.py \
    --before_scene_dir "${BEFORE_SCENE_DIR}" \
    --new_target_dir   "${NEW_TARGET_DIR}" \
    --save_dir         "${SAVE_DIR}" \
    --tau_iggt_sim              "${TAU_IGGT_SIM}" \
    --tau_match_gaussian_dist   "${TAU_MATCH_DIST}" \
    --tau_new_gaussian_dist     "${TAU_NEW_DIST}" \
    --min_consecutive_frames    "${MIN_CONSEC_FRAMES}" \
    --min_total_detections      "${MIN_TOTAL_DETECTIONS}" \
    --log_level INFO

echo "Done: ${SAVE_DIR}"
