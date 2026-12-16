#!/usr/bin/env bash
# PASCAL VOC 2012 semantic segmentation with backbone mobilenet_v1 + LR-ASPP (config: configs/seg_mobilenet_v1.yaml).
#
# Usage (from anywhere):
#   bash scripts/seg/run_mobilenet_v1.sh                        # train -> eval -> benchmark
#   bash scripts/seg/run_mobilenet_v1.sh train --resume         # continue an interrupted training run
#   bash scripts/seg/run_mobilenet_v1.sh eval --max_batches 10  # quick partial eval
#   bash scripts/seg/run_mobilenet_v1.sh benchmark --device gpu
#   bash scripts/seg/run_mobilenet_v1.sh all --data_root /data/pascal_voc
# Steps and flag routing: see scripts/seg/common.sh.
#
# Results: outputs/seg_mobilenet_v1/{final,latest}.weights.h5, train_log.csv, eval.json, benchmark.json, logs/*.log

set -euo pipefail
MODEL=mobilenet_v1
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
run_segmentation_steps "$@"
