#!/usr/bin/env bash
# Train PASCAL VOC 2012 semantic-segmentation models (MobileNet backbone + LR-ASPP), one config per run.
#
# Configs = configs/seg_<config>.yaml (name without the "seg_" prefix and ".yaml").
#
# Usage (from anywhere; the script cds to the project root):
#   bash scripts/train_seg.sh  # list configs
#   bash scripts/train_seg.sh mobilenet_v3_large  # run one config
#   bash scripts/train_seg.sh mobilenet_v3_large --resume  # continue an interrupted run
#   bash scripts/train_seg.sh all --data_root /data/pascal_voc  # every config in turn
# Extra flags go to the Python module (see: python -m src.segmentation.train --help).
#
# Results: outputs/seg_<config>/{final,latest}.weights.h5, train_log.csv, tensorboard/

set -euo pipefail
cd "$(dirname "$0")/.."

CONFIGS=(
    mobilenet_v1
    mobilenet_v2
    mobilenet_v3_large
    mobilenet_v3_small
    mobilenet_v4_conv_small
    mobilenet_v4_conv_medium
    mobilenet_v4_conv_large
    mobilenet_v4_hybrid_medium
    mobilenet_v4_hybrid_large
)

run_config() {
    local config=$1
    shift
    echo "=== seg_${config} ==="
    conda run --no-capture-output -n ml_final python -m src.segmentation.train --config "configs/seg_${config}.yaml" "$@"
}

if [[ $# -eq 0 ]]; then
    echo "Configs: ${CONFIGS[*]}"
    echo "Usage: bash $0 <config|all> [extra flags]"
    exit 0
fi

selected=$1
shift
if [[ ${selected} == all ]]; then
    for config in "${CONFIGS[@]}"; do
        run_config "${config}" "$@"
    done
elif [[ " ${CONFIGS[*]} " == *" ${selected} "* ]]; then
    run_config "${selected}" "$@"
else
    echo "Unknown config '${selected}'. Configs: ${CONFIGS[*]}" >&2
    exit 1
fi
