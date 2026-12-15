#!/usr/bin/env bash
# ImageNet validation of keras.applications MobileNetV2, one pretrained configuration per run.
#
# Configs (<alpha>_<input_size>): every combination keras.applications has ImageNet weights for (22 configs),
#   alpha in {0.35, 0.5, 0.75, 1.0} x input_size in {96, 128, 160, 192, 224}, plus alpha 1.3 / 1.4 at 224 only
#   (the 1.3 / 1.4 weight files for 96..192 do not exist on the Keras weight server).
#
# Usage (from anywhere; the script cds to the project root):
#   bash scripts/eval_keras_mobilenet_v2.sh                                 # list configs
#   bash scripts/eval_keras_mobilenet_v2.sh 1.0_224                         # run one config
#   bash scripts/eval_keras_mobilenet_v2.sh 0.35_96 --max_batches 10        # extra flags go to the eval module
#   bash scripts/eval_keras_mobilenet_v2.sh all                             # run all 22 configs in turn
#
# Results: outputs/keras_mobilenet_v2_<alpha>_<input_size>/eval_<source>_<timestamp>.json

set -euo pipefail
cd "$(dirname "$0")/.."

CONFIGS=(
    0.35_96 0.35_128 0.35_160 0.35_192 0.35_224
    0.5_96  0.5_128  0.5_160  0.5_192  0.5_224
    0.75_96 0.75_128 0.75_160 0.75_192 0.75_224
    1.0_96  1.0_128  1.0_160  1.0_192  1.0_224
    1.3_224
    1.4_224
)

run_config() {
    local config=$1
    shift
    local alpha=${config%_*}
    local input_size=${config#*_}
    # Batch 64 runs out of memory for alpha 1.3 / 1.4 on a 6 GB GPU; a --batch_size flag passed by the user still wins.
    local batch_size=64
    if [[ ${alpha} == 1.3 || ${alpha} == 1.4 ]]; then
        batch_size=32
    fi
    echo "=== mobilenet_v2 alpha=${alpha} input_size=${input_size} batch_size=${batch_size} ==="
    conda run --no-capture-output -n ml_final python -m src.eval.evaluate_keras_mobilenet \
        --model mobilenet_v2 --alpha "${alpha}" --input_size "${input_size}" --batch_size "${batch_size}" "$@"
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
