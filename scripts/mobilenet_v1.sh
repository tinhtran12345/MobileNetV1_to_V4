#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

# Task: classification 

# python -m src.models.keras_mobilenet \
#     --model mobilenet_v1 \
#     --source jpeg \
#     --alpha 1 \
#     --input_size 192 \
#     --batch_size 64




# python -m src.models.keras_mobilenet \
#     --model mobilenet_v1 \
#     --source jpeg \
#     --alpha 0.75 \
#     --input_size 224 \
#     --batch_size 64


# python -m src.models.keras_mobilenet \
#     --model mobilenet_v1 \
#     --source jpeg \
#     --alpha 1.0 \
#     --input_size 224 \
#     --batch_size 64


# python -m src.evaluate --config configs/mobilenet_v1.yaml

conda run -n ml_final python -m src.tools.eval_tflite \
    --model checkpoints/google/mobilenet_v1/mobilenet_v1_1.0_224_quant/mobilenet_v1_1.0_224_quant.tflite