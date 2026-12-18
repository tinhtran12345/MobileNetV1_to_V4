"""Plot the ImageNet-1k classification results of MobileNet V1-V4: per family, then V1-V4 side by side.

Run from the project root:
    conda run -n ml_final python -m src.visualization.plot_classification
    conda run -n ml_final python -m src.visualization.plot_classification --results_root outputs \
        --output_dir outputs/visualization

Reads, anywhere under --results_root:
- <run>/eval_*.json      (top-1 / top-5; the newest by timestamp per run),
- <run>/benchmark.json   (params, GMACs, batch-1 GPU / CPU latency),
for runs named keras_mobilenet_<v1|v2|v3_*>_<width>_<resolution> or
garden_mobilenetv4_<arch>.<recipe>_<resolution>, joined on the run name (EXCLUDED_RUNS are left out).

Writes to <output_dir>/classification/:
- family_v1.png, family_v2.png  top-1 heatmap (width x resolution) + top-1 vs resolution per width;
- family_v3.png                 top-1 / top-5 of the V3 variants;
- family_v4.png                 top-1 of every MobileNetV4 checkpoint;
- compare_top1_vs_gmacs.png, compare_top1_vs_params.png  V1-V4 accuracy vs cost, with the Pareto front;
- compare_top1_vs_latency.png   accuracy vs GPU / CPU batch-1 latency;
- compare_representatives.png   top-1, GMACs and params of one representative per architecture;
- summary.csv, summary.md.
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.visualization.common import (FAMILY_COLORS, FAMILY_MARKERS, FAMILY_ORDER, MUTED_TEXT_COLOR,
                                      TEXT_COLOR, add_figure_note, apply_axes_style,
                                      find_result_files, save_figure, write_summary_tables)

KERAS_RUN_PATTERN = re.compile(r"^keras_mobilenet_(v\d)(?:_(large|small))?(_minimalistic)?_([\d.]+)_(\d+)$")
GARDEN_RUN_PATTERN = re.compile(r"^garden_mobilenetv4_([a-z]+)_([a-z]+)\.(.+)_(\d+)$")

# Runs left out of every figure and table: conv_small.e3600 gets 60% top-1 here, timm reports ~74%
EXCLUDED_RUNS = {"garden_mobilenetv4_conv_small.e3600_r256_in1k_256"}

# One representative per architecture: width 1.0 / the main published V4 checkpoint
REPRESENTATIVE_RUNS = [
    "keras_mobilenet_v1_1.0_224",
    "keras_mobilenet_v2_1.0_224",
    "keras_mobilenet_v3_small_1.0_224",
    "keras_mobilenet_v3_large_1.0_224",
    "garden_mobilenetv4_conv_small.e2400_r224_in1k_224",
    "garden_mobilenetv4_conv_medium.e500_r224_in1k_224",
    "garden_mobilenetv4_hybrid_medium.ix_e550_r256_in1k_256",
    "garden_mobilenetv4_conv_large.e600_r384_in1k_384",
    "garden_mobilenetv4_hybrid_large.ix_e600_r384_in1k_384",
]
# Label offsets (points, x / y) of representative runs per scatter x axis, to keep labels off other points;
# a negative x offset right-aligns the label. Runs not listed use (6, 4).
LABEL_OFFSETS = {
    "gmacs": {
        "keras_mobilenet_v1_1.0_224": (6, -12),
        "keras_mobilenet_v2_1.0_224": (6, -12),
        "keras_mobilenet_v3_small_1.0_224": (8, 0),
        "garden_mobilenetv4_conv_small.e2400_r224_in1k_224": (-6, 10),
        "garden_mobilenetv4_conv_medium.e500_r224_in1k_224": (6, -12),
        "garden_mobilenetv4_hybrid_medium.ix_e550_r256_in1k_256": (8, -6),
        "garden_mobilenetv4_conv_large.e600_r384_in1k_384": (-8, 6),
        "garden_mobilenetv4_hybrid_large.ix_e600_r384_in1k_384": (-8, 14),
    },
    "params_m": {
        "keras_mobilenet_v1_1.0_224": (8, -4),
        "keras_mobilenet_v2_1.0_224": (-8, 6),
        "keras_mobilenet_v3_small_1.0_224": (8, 0),
        "garden_mobilenetv4_conv_small.e2400_r224_in1k_224": (-8, 12),
        "garden_mobilenetv4_conv_medium.e500_r224_in1k_224": (6, -12),
        "garden_mobilenetv4_hybrid_medium.ix_e550_r256_in1k_256": (8, -4),
        "garden_mobilenetv4_conv_large.e600_r384_in1k_384": (-8, 6),
        "garden_mobilenetv4_hybrid_large.ix_e600_r384_in1k_384": (-8, 14),
    },
}
V4_ARCHITECTURE_ORDER = ["ConvSmall", "ConvMedium", "ConvLarge", "HybridMedium", "HybridLarge"]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments (results root and output folder)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results_root", type=Path, default=Path("outputs"),
                        help="Folder searched recursively for eval_*.json and benchmark.json")
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/visualization"),
                        help="Plots go to <output_dir>/classification/")
    return parser.parse_args()


def parse_run_name(run_name: str) -> dict | None:
    """Split a classification run name into family, architecture, width, recipe and resolution.

    Args:
        run_name: e.g. "keras_mobilenet_v3_large_1.0_224" or "garden_mobilenetv4_conv_small.e2400_r224_in1k_224".

    Returns:
        Dict with family ("V1".."V4"), architecture, width (NaN for V4), recipe ("" for keras runs),
        resolution and a short display label; None if the name is not a classification run.
    """
    keras_match = KERAS_RUN_PATTERN.match(run_name)
    if keras_match:
        version, size, minimalistic, width, resolution = keras_match.groups()
        architecture = "MobileNet" if size is None else size.capitalize() + ("-min" if minimalistic else "")
        family = version.upper()
        prefix = family if size is None else f"{family} {architecture}"
        return {"family": family, "architecture": architecture, "width": float(width), "recipe": "",
                "resolution": int(resolution), "label": f"{prefix} {width}@{resolution}"}
    garden_match = GARDEN_RUN_PATTERN.match(run_name)
    if garden_match:
        block_type, size, recipe, resolution = garden_match.groups()
        architecture = block_type.capitalize() + size.capitalize()
        recipe_tag = recipe.split("_r")[0]
        return {"family": "V4", "architecture": architecture, "width": np.nan, "recipe": recipe,
                "resolution": int(resolution), "label": f"V4 {architecture} {recipe_tag}@{resolution}"}
    return None


def load_classification_results(results_root: Path, excluded_dir: Path) -> pd.DataFrame:
    """Join the newest eval JSON and the benchmark JSON of every classification run.

    Args:
        results_root: Folder searched recursively.
        excluded_dir: Plot output folder (ignored).

    Returns:
        One row per run with accuracy, cost and latency columns, sorted by family and GMACs.
    """
    newest_evals = {}
    for eval_path in find_result_files(results_root, "eval_*.json", excluded_dir):
        eval_result = json.loads(eval_path.read_text())
        run_name = eval_path.parent.name
        if parse_run_name(run_name) and run_name not in EXCLUDED_RUNS and (run_name not in newest_evals
                                         or eval_result["timestamp"] > newest_evals[run_name]["timestamp"]):
            newest_evals[run_name] = eval_result
    benchmarks = {path.parent.name: json.loads(path.read_text())
                  for path in find_result_files(results_root, "benchmark.json", excluded_dir)
                  if parse_run_name(path.parent.name)}

    rows = []
    for run_name, eval_result in newest_evals.items():
        benchmark = benchmarks.get(run_name, {})
        rows.append({
            "run": run_name,
            **parse_run_name(run_name),
            "top1": eval_result["top1"],
            "top5": eval_result["top5"],
            "num_samples": eval_result["num_samples"],
            "params_m": benchmark.get("params_total", np.nan) / 1e6,
            "gmacs": benchmark.get("gmacs", np.nan),
            "latency_gpu_ms": benchmark.get("latency_gpu", {}).get("median_ms", np.nan),
            "latency_cpu_ms": benchmark.get("latency_cpu", {}).get("median_ms", np.nan),
            "gpu_name": benchmark.get("gpu_name"),
        })
    summary = pd.DataFrame(rows)
    summary["family_rank"] = summary["family"].map(FAMILY_ORDER.index)
    return summary.sort_values(["family_rank", "gmacs", "top1"]).drop(columns="family_rank").reset_index(drop=True)


def find_pareto_front(summary: pd.DataFrame, cost_column: str) -> pd.DataFrame:
    """Keep the runs no other run beats on both lower cost and higher top-1.

    Args:
        summary: Results table.
        cost_column: Cost axis, e.g. "gmacs".

    Returns:
        Pareto-optimal rows sorted by cost.
    """
    candidates = summary.sort_values([cost_column, "top1"], ascending=[True, False])
    front_rows, best_top1 = [], -np.inf
    for _, row in candidates.iterrows():
        if row["top1"] > best_top1:
            front_rows.append(row)
            best_top1 = row["top1"]
    return pd.DataFrame(front_rows)


def plot_width_resolution_family(family_runs: pd.DataFrame, family: str, color_map: str, path: Path) -> None:
    """Plot a width-multiplier family (V1 or V2): top-1 heatmap and top-1 vs resolution per width.

    Args:
        family_runs: Runs of one family, one per (width, resolution).
        family: "V1" or "V2".
        color_map: Sequential matplotlib colormap of the family hue (magnitude = width).
        path: Output .png path.
    """
    top1_grid = family_runs.pivot_table(index="width", columns="resolution", values="top1")  # [W, R]
    figure, (heatmap_axes, line_axes) = plt.subplots(1, 2, figsize=(13, 4.8),
                                                    gridspec_kw={"width_ratios": [1, 1.15]})

    image = heatmap_axes.imshow(top1_grid.values, cmap=color_map, aspect="auto")
    heatmap_axes.set_xticks(range(top1_grid.shape[1]), top1_grid.columns)
    heatmap_axes.set_yticks(range(top1_grid.shape[0]), [str(width) for width in top1_grid.index])
    lowest_top1, highest_top1 = np.nanmin(top1_grid.values), np.nanmax(top1_grid.values)
    color_threshold = lowest_top1 + 0.6 * (highest_top1 - lowest_top1)  # white text on dark cells
    for row_index, width in enumerate(top1_grid.index):
        for column_index, resolution in enumerate(top1_grid.columns):
            top1 = top1_grid.loc[width, resolution]
            if not np.isnan(top1):
                heatmap_axes.text(column_index, row_index, f"{top1:.1f}", ha="center", va="center", fontsize=9,
                                  color="white" if top1 > color_threshold else TEXT_COLOR)
    heatmap_axes.set_xlabel("Input resolution")
    heatmap_axes.set_ylabel("Width multiplier α")
    heatmap_axes.set_title(f"MobileNet{family} top-1 (%)", fontsize=11)
    for side in heatmap_axes.spines.values():
        side.set_visible(False)
    figure.colorbar(image, ax=heatmap_axes, fraction=0.046, pad=0.03).outline.set_visible(False)

    multi_resolution_widths = [width for width in top1_grid.index if top1_grid.loc[width].notna().sum() > 1]
    single_resolution_widths = [width for width in top1_grid.index if width not in multi_resolution_widths]
    line_colors = plt.get_cmap(color_map)(np.linspace(0.45, 0.95, len(multi_resolution_widths)))
    for width, line_color in zip(multi_resolution_widths, line_colors):
        width_runs = top1_grid.loc[width].dropna()
        line_axes.plot(width_runs.index, width_runs.values, color=line_color, linewidth=2,
                       marker=FAMILY_MARKERS[family], markersize=7, markeredgecolor="white")
        line_axes.annotate(f"α {width}", (width_runs.index[-1], width_runs.values[-1]), xytext=(8, 0),
                           textcoords="offset points", va="center", fontsize=9, color=TEXT_COLOR)
    line_axes.set_xticks(top1_grid.columns)
    line_axes.set_xlim(top1_grid.columns.min() - 8, top1_grid.columns.max() + 22)
    line_axes.set_xlabel("Input resolution")
    line_axes.set_ylabel("Top-1 (%)")
    line_axes.set_title(f"MobileNet{family}: top-1 vs resolution per width", fontsize=11)
    apply_axes_style(line_axes, "both")
    if single_resolution_widths:
        add_figure_note(figure, "α " + ", ".join(str(width) for width in single_resolution_widths)
                        + " evaluated at 224 only (heatmap).")
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    save_figure(figure, path)


def plot_v3_family(family_runs: pd.DataFrame, path: Path) -> None:
    """Plot top-1 / top-5 bars of the MobileNetV3 variants (Large / Small, width, minimalistic).

    Args:
        family_runs: V3 runs.
        path: Output .png path.
    """
    family_runs = family_runs.sort_values("gmacs")
    labels = [f"{architecture} α {width}\n({gmacs:.3f} GMACs)" for architecture, width, gmacs
              in zip(family_runs["architecture"], family_runs["width"], family_runs["gmacs"])]
    positions = np.arange(len(family_runs))
    bar_width = 0.38
    figure, axes = plt.subplots(figsize=(10, 4.6))
    for offset, column, bar_color, name in [(-bar_width / 2, "top1", FAMILY_COLORS["V3"], "Top-1"),
                                            (bar_width / 2, "top5", "#7fdbc4", "Top-5")]:
        bars = axes.bar(positions + offset, family_runs[column], bar_width - 0.03, color=bar_color, label=name)
        axes.bar_label(bars, fmt="%.1f", fontsize=8, padding=2, color=TEXT_COLOR)
    axes.set_xticks(positions, labels, fontsize=9)
    axes.set_ylim(0, 105)
    axes.set_ylabel("Accuracy (%)")
    axes.set_title("MobileNetV3 variants on ImageNet-1k (224 × 224), ordered by GMACs", fontsize=11)
    axes.legend(frameon=False, loc="upper left", ncols=2)
    apply_axes_style(axes)
    figure.tight_layout()
    save_figure(figure, path)


def plot_v4_family(family_runs: pd.DataFrame, path: Path) -> None:
    """Plot horizontal top-1 bars of every MobileNetV4 checkpoint, grouped by architecture.

    Args:
        family_runs: V4 runs.
        path: Output .png path.
    """
    family_runs = family_runs.assign(
        architecture_rank=family_runs["architecture"].map(V4_ARCHITECTURE_ORDER.index)
    ).sort_values(["architecture_rank", "gmacs", "top1"], ascending=[False, False, False])
    labels = [f"{label}  ({gmacs:.2f} GMACs)" for label, gmacs in zip(family_runs["label"], family_runs["gmacs"])]
    figure, axes = plt.subplots(figsize=(10, 0.42 * len(family_runs) + 1.2))
    bars = axes.barh(labels, family_runs["top1"], color=FAMILY_COLORS["V4"], height=0.7)
    axes.bar_label(bars, fmt="%.2f", fontsize=8, padding=3, color=TEXT_COLOR)
    axes.set_xlim(0, 105)
    axes.set_xlabel("Top-1 (%)")
    axes.set_title("MobileNetV4 checkpoints (timm weights → Model Garden) on ImageNet-1k", fontsize=11)
    axes.tick_params(axis="y", labelsize=8)
    apply_axes_style(axes, "x")
    figure.tight_layout()
    save_figure(figure, path)


def plot_family_points(axes: plt.Axes, summary: pd.DataFrame, cost_column: str) -> None:
    """Scatter every run on the axes, one color + marker per family.

    Args:
        axes: Target axes.
        summary: Results table.
        cost_column: x-axis column.
    """
    for family in FAMILY_ORDER:
        family_runs = summary[summary["family"] == family]
        axes.scatter(family_runs[cost_column], family_runs["top1"], s=46, color=FAMILY_COLORS[family],
                     marker=FAMILY_MARKERS[family], edgecolor="white", linewidth=1, label=f"MobileNet{family}",
                     zorder=3)


def format_model_name(family: str, architecture: str) -> str:
    """Model name without width / checkpoint / resolution, e.g. "V1", "V3 Large", "V4 ConvSmall".

    Args:
        family: "V1".."V4".
        architecture: "MobileNet" (V1 / V2), "Large", "Small-min", "ConvSmall", ...

    Returns:
        Display name of the architecture.
    """
    return family if architecture == "MobileNet" else f"{family} {architecture}"


def label_representatives(axes: plt.Axes, summary: pd.DataFrame, cost_column: str) -> None:
    """Write the model name of each representative run next to its point.

    Args:
        axes: Target axes.
        summary: Results table.
        cost_column: x-axis column.
    """
    for _, row in summary[summary["run"].isin(REPRESENTATIVE_RUNS)].iterrows():
        label_offset = LABEL_OFFSETS[cost_column].get(row["run"], (6, 4))
        axes.annotate(format_model_name(row["family"], row["architecture"]), (row[cost_column], row["top1"]),
                      xytext=label_offset,
                      textcoords="offset points", fontsize=8, color=TEXT_COLOR,
                      ha="right" if label_offset[0] < 0 else "left", va="center")


def plot_top1_vs_cost(summary: pd.DataFrame, cost_column: str, xlabel: str, title: str, path: Path) -> None:
    """Plot top-1 against a cost (GMACs or params) of the representative runs with their Pareto front, log x axis.

    Args:
        summary: Results table (only the `REPRESENTATIVE_RUNS` rows are drawn).
        cost_column: "gmacs" or "params_m".
        xlabel: x-axis label.
        title: Figure title.
        path: Output .png path.
    """
    representatives = summary[summary["run"].isin(REPRESENTATIVE_RUNS)]
    figure, axes = plt.subplots(figsize=(10, 6))
    pareto_front = find_pareto_front(representatives, cost_column)
    axes.plot(pareto_front[cost_column], pareto_front["top1"], color="#bbbbbb", linewidth=1.5, linestyle="--",
              label="Pareto front", zorder=2)
    plot_family_points(axes, representatives, cost_column)
    label_representatives(axes, representatives, cost_column)
    axes.set_xscale("log")
    axes.set_xlabel(xlabel)
    axes.set_ylabel("ImageNet-1k top-1 (%)")
    axes.set_title(title, fontsize=11)
    axes.legend(frameon=False, loc="lower right", fontsize=9)
    apply_axes_style(axes, "both")
    figure.tight_layout()
    save_figure(figure, path)


def plot_top1_vs_latency(summary: pd.DataFrame, path: Path) -> None:
    """Plot top-1 against batch-1 GPU and CPU latency (two panels).

    Args:
        summary: Results table.
        path: Output .png path.
    """
    figure, (gpu_axes, cpu_axes) = plt.subplots(1, 2, figsize=(14, 5.6))
    for axes, column, device in [(gpu_axes, "latency_gpu_ms", "GPU"), (cpu_axes, "latency_cpu_ms", "CPU")]:
        plot_family_points(axes, summary, column)
        axes.set_xscale("log")
        axes.set_xlabel(f"Batch-1 {device} latency, median (ms, log scale)")
        axes.set_ylabel("ImageNet-1k top-1 (%)")
        axes.set_title(f"Top-1 vs {device} latency", fontsize=11)
        apply_axes_style(axes, "both")
    gpu_axes.legend(frameon=False, loc="upper left", fontsize=9)
    gpu_name = summary["gpu_name"].dropna().iloc[0] if summary["gpu_name"].notna().any() else "GPU"
    add_figure_note(figure, f"{gpu_name}. Batch-1 GPU latency is dominated by kernel-launch overhead and noisy "
                            "between runs; compare models by GMACs. CPU latency measured in --device auto mode.")
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    save_figure(figure, path)


def plot_representatives(summary: pd.DataFrame, path: Path) -> None:
    """Plot top-1, GMACs and params of one representative run per architecture (three panels).

    Args:
        summary: Results table.
        path: Output .png path.
    """
    representatives = summary.set_index("run").loc[
        [run for run in REPRESENTATIVE_RUNS if run in set(summary["run"])]].reset_index()
    bar_colors = [FAMILY_COLORS[family] for family in representatives["family"]]
    model_names = [format_model_name(family, architecture)
                   for family, architecture in zip(representatives["family"], representatives["architecture"])]
    figure, axes_row = plt.subplots(1, 3, figsize=(16, 5.4))
    for axes, column, ylabel, value_format in [(axes_row[0], "top1", "Top-1 (%)", "%.1f"),
                                               (axes_row[1], "gmacs", "GMACs", "%.2f"),
                                               (axes_row[2], "params_m", "Params (M)", "%.1f")]:
        bars = axes.bar(range(len(representatives)), representatives[column], color=bar_colors, width=0.7)
        axes.bar_label(bars, fmt=value_format, fontsize=7.5, padding=2, color=TEXT_COLOR)
        axes.set_xticks(range(len(representatives)), model_names, fontsize=7.5, rotation=40, ha="right",
                        rotation_mode="anchor")
        axes.set_ylabel(ylabel)
        axes.set_title(ylabel, fontsize=11)
        apply_axes_style(axes)
    axes_row[0].set_ylim(0, 100)
    legend_handles = [plt.Rectangle((0, 0), 1, 1, color=FAMILY_COLORS[family]) for family in FAMILY_ORDER]
    figure.legend(legend_handles, [f"MobileNet{family}" for family in FAMILY_ORDER], loc="upper center",
                  ncols=4, frameon=False, fontsize=9)
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    save_figure(figure, path)


def main() -> None:
    """Load the classification results, draw every figure and write the summary tables."""
    args = parse_args()
    output_dir = args.output_dir / "classification"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = load_classification_results(args.results_root, args.output_dir)
    print(f"Loaded {len(summary)} classification runs: "
          + ", ".join(f"{family} {count}" for family, count in summary["family"].value_counts()[FAMILY_ORDER].items()))

    plot_width_resolution_family(summary[summary["family"] == "V1"], "V1", "Blues", output_dir / "family_v1.png")
    plot_width_resolution_family(summary[summary["family"] == "V2"], "V2", "Oranges", output_dir / "family_v2.png")
    plot_v3_family(summary[summary["family"] == "V3"], output_dir / "family_v3.png")
    plot_v4_family(summary[summary["family"] == "V4"], output_dir / "family_v4.png")
    plot_top1_vs_cost(summary, "gmacs", "GMACs per image (log scale)",
                      "ImageNet-1k top-1 vs compute: MobileNet V1-V4", output_dir / "compare_top1_vs_gmacs.png")
    plot_top1_vs_cost(summary, "params_m", "Parameters (M, log scale)",
                      "ImageNet-1k top-1 vs model size: MobileNet V1-V4", output_dir / "compare_top1_vs_params.png")
    plot_top1_vs_latency(summary, output_dir / "compare_top1_vs_latency.png")
    plot_representatives(summary, output_dir / "compare_representatives.png")

    table_columns = ["run", "family", "architecture", "width", "recipe", "resolution", "top1", "top5", "params_m",
                     "gmacs", "latency_gpu_ms", "latency_cpu_ms", "num_samples"]
    write_summary_tables(summary[table_columns], output_dir, "ImageNet-1k classification: MobileNet V1-V4")


if __name__ == "__main__":
    main()
