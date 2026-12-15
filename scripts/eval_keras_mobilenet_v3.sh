#!/usr/bin/env bash
# ImageNet validation of keras.applications MobileNetV3, one pretrained configuration per run.
#
# Configs (<variant>_<alpha>, input 224): every combination keras.applications has ImageNet weights for (6 configs),
#   large / small with alpha 0.75 or 1.0, and large_minimalistic / small_minimalistic with alpha 1.0 only.
#   V3 weights are published for 224x224 only.
#
# Usage (from anywhere; the script cds to the project root):
#   bash scripts/eval_keras_mobilenet_v3.sh                                 # list configs
#   bash scripts/eval_keras_mobilenet_v3.sh large_1.0                       # run one config
#   bash scripts/eval_keras_mobilenet_v3.sh small_0.75 --max_batches 10     # extra flags go to the eval module
#   bash scripts/eval_keras_mobilenet_v3.sh all                             # run all 6 configs in turn
#
# Results: outputs/keras_mobilenet_v3_<variant>_<alpha>_224/eval_<source>_<timestamp>.json

set -euo pipefail
cd "$(dirname "$0")/.."

INPUT_SIZE=224
CONFIGS=(
    large_0.75 large_1.0 large_minimalistic_1.0
    small_0.75 small_1.0 small_minimalistic_1.0
)

run_config() {
    local config=$1
    shift
    local variant=${config%_*}
    local alpha=${config##*_}
    echo "=== mobilenet_v3_${variant} alpha=${alpha} input_size=${INPUT_SIZE} ==="
    conda run --no-capture-output -n ml_final python -m src.eval.evaluate_keras_mobilenet \
        --model "mobilenet_v3_${variant}" --alpha "${alpha}" --input_size "${INPUT_SIZE}" "$@"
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
