#!/usr/bin/env bash
# Shared runner for the per-model PASCAL VOC 2012 segmentation scripts (scripts/seg/run_<model>.sh).
#
# Not meant to be executed directly: each run_<model>.sh sets MODEL and calls `run_segmentation_steps "$@"`.
#
# Arguments of run_<model>.sh:
#   [step] [extra flags]
#   step = all (default) | train | eval | benchmark
#     all       : train -> eval -> benchmark
#     train     : python -m src.segmentation.train      (e.g. --resume, --total_steps, --batch_size)
#     eval      : python -m src.segmentation.evaluate   (e.g. --weights, --max_batches, --batch_size)
#     benchmark : python -m src.segmentation.benchmark  (e.g. --warmup_runs, --timed_runs)
#   With a single step every extra flag goes to that module. With `all` every flag goes to train, and only the
#   shared flags (--device, --data_root, --checkpoint_dir, --output_dir) also go to eval and benchmark.
#
# Terminal output of each step is also appended to <output_dir>/logs/<step>_<YYYYmmdd_HHMMSS>.log
# (<output_dir> = --output_dir if given, else outputs/seg_<model>).

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

SHARED_FLAGS=(--device --data_root --checkpoint_dir --output_dir)

# Print the flags of "$@" that every segmentation module accepts (flag + value pairs), one per line.
select_shared_flags() {
    while [[ $# -gt 0 ]]; do
        if [[ " ${SHARED_FLAGS[*]} " == *" $1 "* ]]; then
            printf '%s\n%s\n' "$1" "$2"
            shift 2
        else
            shift
        fi
    done
}

# Print the run folder: the value of --output_dir in "$@", else outputs/seg_<MODEL>.
find_output_dir() {
    local output_dir="outputs/seg_${MODEL}"
    while [[ $# -gt 0 ]]; do
        if [[ $1 == --output_dir ]]; then
            output_dir=$2
        fi
        shift
    done
    echo "${output_dir}"
}

# Run one segmentation module for MODEL and tee its terminal output to a timestamped log file.
#   $1 = step (train | eval | benchmark), rest = flags for the module.
run_step() {
    local step=$1
    shift
    local -A step_modules=([train]=train [eval]=evaluate [benchmark]=benchmark)
    local log_dir
    log_dir="$(find_output_dir "$@")/logs"
    mkdir -p "${log_dir}"
    local log_file="${log_dir}/${step}_$(date +%Y%m%d_%H%M%S).log"
    echo "=== seg_${MODEL}: ${step} (log: ${log_file}) ==="
    conda run --no-capture-output -n ml_final python -m "src.segmentation.${step_modules[${step}]}" \
        --config "configs/seg_${MODEL}.yaml" "$@" 2>&1 | tee -a "${log_file}"
}

# Entry point of run_<model>.sh: parse the step and run it (or all three steps in order).
run_segmentation_steps() {
    local step=all
    if [[ $# -gt 0 && $1 != --* ]]; then
        step=$1
        shift
    fi
    case ${step} in
        all)
            local -a shared_flags
            mapfile -t shared_flags < <(select_shared_flags "$@")
            run_step train "$@"
            run_step eval "${shared_flags[@]}"
            run_step benchmark "${shared_flags[@]}"
            ;;
        train | eval | benchmark)
            run_step "${step}" "$@"
            ;;
        *)
            echo "Unknown step '${step}'. Usage: bash $0 [all|train|eval|benchmark] [extra flags]" >&2
            exit 1
            ;;
    esac
}
