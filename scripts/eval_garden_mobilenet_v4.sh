#!/usr/bin/env bash
# ImageNet-1k validation of MobileNetV4 (tf-models-official model, timm weights), one checkpoint per run.
#
# Configs = the 14 ImageNet-1k (1000-class) timm checkpoints converted by src/tools/convert_timm_mobilenet_v4.py
# into checkpoints/garden/mobilenet_v4/mobilenetv4_<config>/ (name without the "mobilenetv4_" prefix).
# Each run uses the checkpoint's own config.json: timm eval preprocessing (bicubic resize, center crop
# crop_pct) at the training resolution (r224 / r256 / r384), 1000 classes -> label_offset 1.
# The in12k-only checkpoints (11821 classes) cannot be scored on ImageNet-1k and are not listed.
#
# Usage (from anywhere; the script cds to the project root):
#   bash scripts/eval_garden_mobilenet_v4.sh                                              # list configs
#   bash scripts/eval_garden_mobilenet_v4.sh conv_small.e2400_r224_in1k                   # run one config
#   bash scripts/eval_garden_mobilenet_v4.sh conv_medium.e500_r256_in1k --max_batches 10  # extra flags go to the eval module
#   bash scripts/eval_garden_mobilenet_v4.sh conv_small.e2400_r224_in1k --input_size 256 --crop_pct 0.95  # timm test size
#   bash scripts/eval_garden_mobilenet_v4.sh all                                          # run all 14 configs in turn
#
# Results: outputs/garden_mobilenetv4_<config>_<input_size>/eval_<source>_<timestamp>.json

set -euo pipefail
cd "$(dirname "$0")/.."

CONVERTED_ROOT=checkpoints/garden/mobilenet_v4
CONFIGS=(
    conv_small.e1200_r224_in1k
    conv_small.e2400_r224_in1k
    conv_small.e3600_r256_in1k
    conv_medium.e500_r224_in1k
    conv_medium.e500_r256_in1k
    conv_medium.e250_r384_in12k_ft_in1k
    conv_large.e500_r256_in1k
    conv_large.e600_r384_in1k
    hybrid_medium.e500_r224_in1k
    hybrid_medium.ix_e550_r256_in1k
    hybrid_medium.ix_e550_r384_in1k
    hybrid_medium.e200_r256_in12k_ft_in1k
    hybrid_large.e600_r384_in1k
    hybrid_large.ix_e600_r384_in1k
)

run_config() {
    local config=$1
    shift
    echo "=== mobilenetv4_${config} ==="
    conda run --no-capture-output -n ml_final python -m src.eval.evaluate_garden_mobilenet_v4 \
        --converted_dir "${CONVERTED_ROOT}/mobilenetv4_${config}" "$@"
}

if [[ $# -eq 0 ]]; then
    echo "Configs: ${CONFIGS[*]}"
    echo "Usage: bash $0 <config|all> [extra eval flags]"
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
