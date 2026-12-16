"""Collect the segmentation results of every run into one comparison table (Markdown + CSV).

Run from the project root after evaluate / benchmark:
    conda run -n ml_final python -m src.segmentation.summarize
    conda run -n ml_final python -m src.segmentation.summarize --outputs_root outputs --output_name seg_summary

Reads <outputs_root>/seg_*/eval.json and benchmark.json (a run may have only one of them; missing values
are left empty) and writes <outputs_root>/<output_name>.md and .csv, sorted by mIoU.
"""

import argparse
import csv
import json
from pathlib import Path

COLUMNS = (
    ("run", "Run"),
    ("params_m", "Params (M)"),
    ("backbone_params_m", "Backbone params (M)"),
    ("gmacs", "GMACs"),
    ("latency_gpu_ms", "GPU latency (ms)"),
    ("latency_cpu_ms", "CPU latency (ms)"),
    ("miou", "mIoU (%)"),
    ("pixel_accuracy", "Pixel acc. (%)"),
    ("num_images", "Val images"),
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments (outputs folder and output file name)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outputs_root", type=Path, default=Path("outputs"), help="Folder with seg_* runs")
    parser.add_argument("--output_name", default="seg_summary", help="Name of the .md / .csv files")
    return parser.parse_args()


def read_json(path: Path) -> dict:
    """Return the JSON content of `path`, or {} when the file does not exist."""
    return json.loads(path.read_text()) if path.exists() else {}


def collect_run_row(run_dir: Path) -> dict:
    """Build one table row from a run folder's eval.json and benchmark.json.

    Args:
        run_dir: Folder `outputs/seg_<config>`.

    Returns:
        Dict keyed by the `COLUMNS` keys; missing metrics are None.
    """
    eval_results = read_json(run_dir / "eval.json")
    benchmark_results = read_json(run_dir / "benchmark.json")
    return {
        "run": run_dir.name.removeprefix("seg_"),
        "params_m": benchmark_results["params_total"] / 1e6 if benchmark_results else None,
        "backbone_params_m": benchmark_results["params_backbone"] / 1e6 if benchmark_results else None,
        "gmacs": benchmark_results.get("gmacs"),
        "latency_gpu_ms": benchmark_results.get("latency_gpu", {}).get("median_ms"),
        "latency_cpu_ms": benchmark_results.get("latency_cpu", {}).get("median_ms"),
        "miou": eval_results.get("miou"),
        "pixel_accuracy": eval_results.get("pixel_accuracy"),
        "num_images": eval_results.get("num_images"),
    }


def format_value(value: float | int | str | None) -> str:
    """Format a table cell: floats with 2 decimals, None as an empty cell."""
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def main() -> None:
    """Write the Markdown and CSV comparison tables."""
    args = parse_args()
    run_dirs = sorted(path for path in args.outputs_root.glob("seg_*")
                      if (path / "eval.json").exists() or (path / "benchmark.json").exists())
    rows = [collect_run_row(run_dir) for run_dir in run_dirs]
    rows.sort(key=lambda row: -(row["miou"] if row["miou"] is not None else float("-inf")))

    headers = [header for _, header in COLUMNS]
    markdown_lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    markdown_lines += ["| " + " | ".join(format_value(row[key]) for key, _ in COLUMNS) + " |" for row in rows]
    markdown_path = args.outputs_root / f"{args.output_name}.md"
    markdown_path.write_text("\n".join(markdown_lines) + "\n")

    csv_path = args.outputs_root / f"{args.output_name}.csv"
    with csv_path.open("w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(headers)
        writer.writerows([[format_value(row[key]) for key, _ in COLUMNS] for row in rows])

    print("\n".join(markdown_lines))
    print(f"Saved {markdown_path} and {csv_path} ({len(rows)} runs)")


if __name__ == "__main__":
    main()
