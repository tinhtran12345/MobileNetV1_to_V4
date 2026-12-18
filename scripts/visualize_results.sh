# #!/usr/bin/env bash
# # Generate publication-quality figures (300 DPI) for ImageNet-1k Classification and PASCAL VOC 2012 Segmentation.
# #
# # Modes:
# #   all        (default) : Run cls + seg_plots + seg_masks
# #   cls                  : ImageNet-1k accuracy/efficiency/latency Pareto & scaling charts -> outputs/figures/classification/
# #   seg_plots            : PASCAL VOC 2012 loss curves, mIoU trade-offs & 21-class heatmap -> outputs/figures/segmentation/
# #   seg_masks            : Qualitative [Input | GT | V1..V4] color mask & overlay grids    -> outputs/figures/segmentation/qualitative/
# #
# # Usage (from anywhere; the script cds to the project root):
# #   bash scripts/visualize_results.sh
# #   bash scripts/visualize_results.sh cls
# #   bash scripts/visualize_results.sh seg_plots
# #   bash scripts/visualize_results.sh seg_masks --num_images 6 --device gpu

# set -euo pipefail
# cd "$(dirname "$0")/.."

# mode=${1:-all}
# if [[ $# -gt 0 && $1 != --* ]]; then
#     shift
# else
#     mode=all
# fi

# run_cls() {
#     echo "=== Generating ImageNet-1k Classification Charts ==="
#     conda run --no-capture-output -n ml_final python -m src.visualization.plot_classification "$@"
# }

# run_seg_plots() {
#     echo "=== Generating PASCAL VOC 2012 Quantitative Segmentation Charts ==="
#     conda run --no-capture-output -n ml_final python -m src.visualization.plot_segmentation "$@"
# }

# run_seg_masks() {
#     echo "=== Generating PASCAL VOC 2012 Qualitative Segmentation Grids ==="
#     conda run --no-capture-output -n ml_final python -m src.visualization.visualize_seg_predictions "$@"
# }

# case "${mode}" in
#     all)
#         run_cls
#         run_seg_plots
#         run_seg_masks "$@"
#         ;;
#     cls)
#         run_cls "$@"
#         ;;
#     seg_plots)
#         run_seg_plots "$@"
#         ;;
#     seg_masks)
#         run_seg_masks "$@"
#         ;;
#     *)
#         echo "Unknown mode '${mode}'. Usage: bash $0 [all|cls|seg_plots|seg_masks] [extra flags]" >&2
#         exit 1
#         ;;
# esac
