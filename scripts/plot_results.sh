#!/usr/bin/env bash
# Plot the MobileNet V1-V4 results: ImageNet-1k classification and/or PASCAL VOC 2012 segmentation.
#
# Usage (from anywhere; the script cds to the project root):
#   bash scripts/plot_results.sh  # both tasks (= all)
#   bash scripts/plot_results.sh classification
#   bash scripts/plot_results.sh segmentation
#   bash scripts/plot_results.sh segmentation --recompute_cost  # recount seg params / GMACs (segmentation only)
#   bash scripts/plot_results.sh all --output_dir outputs/figures  # write the plots elsewhere
#   bash scripts/plot_results.sh classification_images  # V1-V4 top-3 predictions on 4 ImageNet val samples
#   bash scripts/plot_results.sh segmentation_images    # V1-V4 masks on 4 VOC val samples (+ --image_ids, --device)
# The *_images tasks run the models (GPU if available) and are not part of `all`.
# Extra flags go to each Python module (see: python -m src.visualization.plot_<task> --help):
#   --results_root (default outputs, searched recursively), --output_dir (default outputs/visualization).
#
# Results: <output_dir>/classification/*.png + summary.{csv,md}
#          <output_dir>/segmentation/*.png + summary.{csv,md}, class_iou.csv, seg_cost.csv
#          <output_dir>/classification/cls_samples.{png,csv}, <output_dir>/segmentation/seg_samples.{png,csv}

set -euo pipefail
cd "$(dirname "$0")/.."

run_task() {
    local task=$1
    shift
    echo "=== ${task} ==="
    conda run --no-capture-output -n ml_final python -m "src.visualization.$(module_name "${task}")" "$@"
}

module_name() {
    case "$1" in
        classification_images | segmentation_images) echo "visualize_$1" ;;
        *) echo "plot_$1" ;;
    esac
}

task=${1:-all}
shift || true
case "${task}" in
    classification | segmentation | classification_images | segmentation_images)
        run_task "${task}" "$@"
        ;;
    all)
        run_task classification "$@"
        run_task segmentation "$@"
        ;;
    *)
        echo "Unknown task: ${task} (classification | segmentation | classification_images | segmentation_images | all)" >&2
        exit 1
        ;;
esac
