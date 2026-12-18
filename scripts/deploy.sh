#!/usr/bin/env bash
# Deploy the MobileNet V1-V4 classification and segmentation models: SavedModel -> TFLite -> benchmark -> demo.
#
# Usage (from anywhere; the script cds to the project root):
#   bash scripts/deploy.sh export      # step 1-2: SavedModels + model cards  (outputs/deploy/saved_models)
#   bash scripts/deploy.sh convert     # step 3: TFLite fp32 / fp16 / int8     (outputs/deploy/tflite)
#   bash scripts/deploy.sh benchmark   # step 5: TFLite CPU latency            (outputs/deploy/tflite_benchmark.md)
#   bash scripts/deploy.sh app         # step 6: Gradio demo on http://127.0.0.1:7860
#   bash scripts/deploy.sh space       # Hugging Face Space folder (outputs/deploy/hf_space), then upload it with:
#                                      #   hf auth login && hf upload <user>/<space> outputs/deploy/hf_space . --repo-type space
#   bash scripts/deploy.sh all         # export -> convert -> benchmark (not the app)
#   bash scripts/deploy.sh convert --task segmentation --models v3_large   # extra flags go to the module
#   bash scripts/deploy.sh app --host 0.0.0.0 --port 7861                  # serve on the local network
# Each step: python -m src.deploy.<module> --help

set -euo pipefail
cd "$(dirname "$0")/.."

run_module() {
    local module=$1
    shift
    echo "=== src.deploy.${module} ==="
    conda run --no-capture-output -n ml_final python -m "src.deploy.${module}" "$@"
}

step=${1:-}
shift || true
case "${step}" in
    export) run_module export_models "$@" ;;
    convert) run_module convert_tflite "$@" ;;
    benchmark) run_module benchmark_tflite "$@" ;;
    app) run_module app_gradio "$@" ;;
    space) run_module package_hf_space "$@" ;;
    all)
        run_module export_models
        run_module convert_tflite
        run_module benchmark_tflite
        ;;
    *)
        echo "Usage: bash $0 <export|convert|benchmark|app|space|all> [flags]" >&2
        exit 1
        ;;
esac
