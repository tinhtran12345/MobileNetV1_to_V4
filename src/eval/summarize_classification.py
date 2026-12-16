"""Aggregate ImageNet classification evaluation and latency benchmark results into Markdown and CSV tables.

Scans `outputs/keras_*` and `outputs/garden_*` run directories, pairing each folder's latest
`eval_*.json` (Top-1, Top-5, batch throughput) with its `benchmark.json` (Params, GMACs, batch-1 GPU/CPU
latency), and writes `<outputs_root>/<output_name>.md` and `.csv` sorted by Top-1 accuracy.

Run from the project root:
    conda run -n ml_final python -m src.eval.summarize_classification
    conda run -n ml_final python -m src.eval.summarize_classification --outputs_root outputs --output_name cls_summary
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Any

COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("run", "Model", "{}"),
    ("input_size", "Input", "{}"),
    ("params_m", "Params (M)", "{:.2f}"),
    ("gmacs", "GMACs", "{:.3f}"),
    ("latency_gpu_ms", "GPU latency (ms)", "{:.2f}"),
    ("latency_cpu_ms", "CPU latency (ms)", "{:.2f}"),
    ("top1", "Top-1 (%)", "{:.2f}"),
    ("top5", "Top-5 (%)", "{:.2f}"),
    ("throughput_img_s", "Eval img/s", "{:.0f}"),
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for classification summary generation.

    Returns:
        Namespace with `outputs_root` and `output_name`.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outputs_root", type=Path, default=Path("outputs"),
                        help="Root directory containing keras_* and garden_* run folders")
    parser.add_argument("--output_name", default="cls_summary",
                        help="Base filename for generated .md and .csv tables")
    return parser.parse_args()


def read_json_if_exists(file_path: Path) -> dict[str, Any]:
    """Read a JSON dictionary from `file_path`, or return `{}` when the file is absent.

    Args:
        file_path: Path to a JSON file.

    Returns:
        Parsed JSON dictionary or empty dict.
    """
    return json.loads(file_path.read_text()) if file_path.exists() else {}


def read_latest_eval_json(run_dir: Path) -> dict[str, Any]:
    """Load the most recent `eval_*.json` file inside `run_dir`, preferring `eval_tfrecord_*.json`.

    Args:
        run_dir: Model output directory (`outputs/keras_*` or `outputs/garden_*`).

    Returns:
        Parsed evaluation dict, or `{}` if no evaluation JSON exists yet.
    """
    tfrecord_evals = sorted(run_dir.glob("eval_tfrecord_*.json"))
    if tfrecord_evals:
        return json.loads(tfrecord_evals[-1].read_text())
    all_evals = sorted(run_dir.glob("eval_*.json"))
    return json.loads(all_evals[-1].read_text()) if all_evals else {}


def infer_input_size_from_name(run_name: str) -> int | None:
    """Extract trailing numeric input resolution from `<prefix>_<input_size>` run folder names.

    Args:
        run_name: Directory name such as `keras_mobilenet_v2_1.0_224`.

    Returns:
        Integer resolution if trailing token is numeric, otherwise `None`.
    """
    trailing_token = run_name.rsplit("_", 1)[-1]
    return int(trailing_token) if trailing_token.isdigit() else None


def collect_classification_row(run_dir: Path) -> dict[str, Any]:
    """Combine `eval_*.json` and `benchmark.json` from one classification output folder.

    Args:
        run_dir: Folder `outputs/keras_*` or `outputs/garden_*`.

    Returns:
        Row dictionary keyed by `COLUMNS` field names.
    """
    eval_results = read_latest_eval_json(run_dir)
    benchmark_results = read_json_if_exists(run_dir / "benchmark.json")

    raw_params = benchmark_results.get("params_total") or eval_results.get("num_params")
    input_size = (
        benchmark_results.get("input_size")
        or eval_results.get("input_size")
        or infer_input_size_from_name(run_dir.name)
    )
    return {
        "run": run_dir.name,
        "input_size": input_size,
        "params_m": (raw_params / 1e6) if raw_params is not None else None,
        "gmacs": benchmark_results.get("gmacs"),
        "latency_gpu_ms": benchmark_results.get("latency_gpu", {}).get("median_ms"),
        "latency_cpu_ms": benchmark_results.get("latency_cpu", {}).get("median_ms"),
        "top1": eval_results.get("top1"),
        "top5": eval_results.get("top5"),
        "throughput_img_s": eval_results.get("images_per_second"),
    }


def format_cell(value: Any, fmt: str) -> str:
    """Format one cell value using its column format string, leaving missing values empty.

    Args:
        value: Metric value or `None`.
        fmt: Python format specification for non-missing values.

    Returns:
        Formatted string, or `""` when `value` is `None`.
    """
    return "" if value is None else fmt.format(value)


def main() -> None:
    """Collect all classification runs and export Markdown and CSV summary tables."""
    args = parse_args()
    candidate_dirs = sorted([*args.outputs_root.glob("keras_*"), *args.outputs_root.glob("garden_*")])
    run_dirs = [
        path for path in candidate_dirs
        if path.is_dir() and ((path / "benchmark.json").exists() or any(path.glob("eval_*.json")))
    ]
    rows = [collect_classification_row(run_dir) for run_dir in run_dirs]
    rows.sort(key=lambda row: -(row["top1"] if row["top1"] is not None else float("-inf")))

    headers = [header for _, header, _ in COLUMNS]
    markdown_lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for row in rows:
        cells = [format_cell(row[key], fmt) for key, _, fmt in COLUMNS]
        markdown_lines.append("| " + " | ".join(cells) + " |")

    markdown_path = args.outputs_root / f"{args.output_name}.md"
    markdown_path.write_text("\n".join(markdown_lines) + "\n")

    csv_path = args.outputs_root / f"{args.output_name}.csv"
    with csv_path.open("w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(headers)
        for row in rows:
            writer.writerow([format_cell(row[key], fmt) for key, _, fmt in COLUMNS])

    print("\n".join(markdown_lines))
    print(f"Saved {markdown_path} and {csv_path} ({len(rows)} models)")


if __name__ == "__main__":
    main()
