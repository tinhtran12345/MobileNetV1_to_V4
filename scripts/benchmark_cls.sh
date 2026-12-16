#!/usr/bin/env bash
# Benchmark parameter count, FLOPs/GMACs, and batch-1 GPU/CPU latency for ImageNet MobileNet V1-V4 classifiers.
#
# Groups:
#   main : Core alpha=1.0 flagship models across V1, V2, V3 (Small/Large), and V4 (Conv/Hybrid) (9 models)
#   v1   : All 16 keras.applications MobileNetV1 configs
#   v2   : All 22 keras.applications MobileNetV2 configs
#   v3   : All 6 keras.applications MobileNetV3 configs
#   v4   : All 14 converted Model Garden MobileNetV4 ImageNet-1k configs
#   all  : All 58 V1 + V2 + V3 + V4 configs
#
# Usage (from anywhere; the script cds to the project root):
#   bash scripts/benchmark_cls.sh                            # show usage
#   bash scripts/benchmark_cls.sh main                       # benchmark the 9 flagship V1-V4 models
#   CUDA_VISIBLE_DEVICES=1 bash scripts/benchmark_cls.sh all # benchmark all 58 models on GPU 1 + CPU
#   bash scripts/benchmark_cls.sh v4 --device gpu            # GPU latency only for V4 models
#
# Results: outputs/<model_run_name>/benchmark.json (and aggregate tables via summarize_classification).

set -euo pipefail
cd "$(dirname "$0")/.."

CONVERTED_ROOT=checkpoints/garden/mobilenet_v4

V1_CONFIGS=(
    0.25_128 0.25_160 0.25_192 0.25_224
    0.5_128  0.5_160  0.5_192  0.5_224
    0.75_128 0.75_160 0.75_192 0.75_224
    1.0_128  1.0_160  1.0_192  1.0_224
)

V2_CONFIGS=(
    0.35_96 0.35_128 0.35_160 0.35_192 0.35_224
    0.5_96  0.5_128  0.5_160  0.5_192  0.5_224
    0.75_96 0.75_128 0.75_160 0.75_192 0.75_224
    1.0_96  1.0_128  1.0_160  1.0_192  1.0_224
    1.3_224 1.4_224
)

V3_CONFIGS=(
    large_0.75 large_1.0 large_minimalistic_1.0
    small_0.75 small_1.0 small_minimalistic_1.0
)

V4_CONFIGS=(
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

run_keras() {
    local model=$1
    local alpha=$2
    local size=$3
    shift 3
    echo "=== ${model} alpha=${alpha} input_size=${size} ==="
    conda run --no-capture-output -n ml_final python -m src.eval.benchmark_classification \
        --model "${model}" --alpha "${alpha}" --input_size "${size}" "$@"
}

run_v4() {
    local config=$1
    shift
    echo "=== mobilenetv4_${config} ==="
    conda run --no-capture-output -n ml_final python -m src.eval.benchmark_classification \
        --converted_dir "${CONVERTED_ROOT}/mobilenetv4_${config}" "$@"
}

run_group_main() {
    run_keras mobilenet_v1 1.0 224 "$@"
    run_keras mobilenet_v2 1.0 224 "$@"
    run_keras mobilenet_v3_small 1.0 224 "$@"
    run_keras mobilenet_v3_large 1.0 224 "$@"
    run_v4 conv_small.e2400_r224_in1k "$@"
    run_v4 conv_medium.e500_r256_in1k "$@"
    run_v4 conv_large.e600_r384_in1k "$@"
    run_v4 hybrid_medium.e500_r224_in1k "$@"
    run_v4 hybrid_large.e600_r384_in1k "$@"
}

run_group_v1() {
    for cfg in "${V1_CONFIGS[@]}"; do
        run_keras mobilenet_v1 "${cfg%_*}" "${cfg#*_}" "$@"
    done
}

run_group_v2() {
    for cfg in "${V2_CONFIGS[@]}"; do
        run_keras mobilenet_v2 "${cfg%_*}" "${cfg#*_}" "$@"
    done
}

run_group_v3() {
    for cfg in "${V3_CONFIGS[@]}"; do
        run_keras "mobilenet_v3_${cfg%_*}" "${cfg##*_}" 224 "$@"
    done
}

run_group_v4() {
    for cfg in "${V4_CONFIGS[@]}"; do
        run_v4 "${cfg}" "$@"
    done
}

if [[ $# -eq 0 ]]; then
    echo "Groups: main | v1 | v2 | v3 | v4 | all"
    echo "Usage: bash $0 <group> [extra benchmark_classification flags]"
    exit 0
fi

group=$1
shift
case "${group}" in
    main) run_group_main "$@" ;;
    v1)   run_group_v1 "$@" ;;
    v2)   run_group_v2 "$@" ;;
    v3)   run_group_v3 "$@" ;;
    v4)   run_group_v4 "$@" ;;
    all)
        run_group_v1 "$@"
        run_group_v2 "$@"
        run_group_v3 "$@"
        run_group_v4 "$@"
        ;;
    *)
        echo "Unknown group '${group}'. Choose one of: main | v1 | v2 | v3 | v4 | all" >&2
        exit 1
        ;;
esac
