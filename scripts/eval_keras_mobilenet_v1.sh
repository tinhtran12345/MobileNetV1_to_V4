#!/usr/bin/env bash
# ImageNet validation of keras.applications MobileNetV1, one pretrained configuration per run.
#
# Configs (<alpha>_<input_size>): every combination keras.applications has ImageNet weights for,
#   alpha in {0.25, 0.5, 0.75, 1.0} x input_size in {128, 160, 192, 224} (16 configs).
#
# Usage (from anywhere; the script cds to the project root):
#   bash scripts/eval_keras_mobilenet_v1.sh                                 # list configs
#   bash scripts/eval_keras_mobilenet_v1.sh 1.0_224                         # run one config
#   bash scripts/eval_keras_mobilenet_v1.sh 0.5_160 --max_batches 10        # extra flags go to the eval module
#   bash scripts/eval_keras_mobilenet_v1.sh all                             # run all 16 configs in turn
#
# Results: outputs/keras_mobilenet_v1_<alpha>_<input_size>/eval_<source>_<timestamp>.json

set -euo pipefail
cd "$(dirname "$0")/.."

CONFIGS=(
    0.25_128 0.25_160 0.25_192 0.25_224
    0.5_128  0.5_160  0.5_192  0.5_224
    0.75_128 0.75_160 0.75_192 0.75_224
    1.0_128  1.0_160  1.0_192  1.0_224
)

run_config() {
    local config=$1
    shift
    local alpha=${config%_*}
    local input_size=${config#*_}
    echo "=== mobilenet_v1 alpha=${alpha} input_size=${input_size} ==="
    conda run --no-capture-output -n ml_final python -m src.eval.evaluate_keras_mobilenet \
        --model mobilenet_v1 --alpha "${alpha}" --input_size "${input_size}" "$@"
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
