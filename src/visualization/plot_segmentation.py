"""Plot the PASCAL VOC 2012 segmentation results of the MobileNet V1-V4 + LR-ASPP models.

Run from the project root:
    conda run -n ml_final python -m src.visualization.plot_segmentation
    conda run -n ml_final python -m src.visualization.plot_segmentation --results_root outputs \
        --output_dir outputs/visualization --recompute_cost

Reads, anywhere under --results_root, every seg_<model>/ run folder holding:
- eval.json       val mIoU, pixel accuracy and per-class IoU (src/segmentation/evaluate.py; newest by date);
- train_log.csv   loss and learning rate per epoch (Keras CSVLogger of src/segmentation/train.py);
- config.yaml     the model section, used to compute params / GMACs when benchmark.json is missing;
- benchmark.json  (optional) params, GMACs and latency from src/segmentation/benchmark.py.
Missing params / GMACs are computed once on the CPU (random weights, same TF profiler count as
benchmark.py, no latency) and cached in <output_dir>/segmentation/seg_cost.csv.
The ImageNet top-1 of each backbone comes from the classification eval_*.json files.

Writes to <output_dir>/segmentation/:
- seg_miou.png             mIoU and pixel accuracy of every model;
- seg_class_iou.png        IoU per VOC class x model heatmap;
- seg_training_curves.png  training loss and learning-rate schedule per epoch;
- seg_miou_vs_cost.png     mIoU vs GMACs and vs params;
- seg_vs_imagenet.png      VOC mIoU vs ImageNet top-1 of the backbone;
- summary.csv, summary.md, class_iou.csv, seg_cost.csv.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.utils.device import configure_device
from src.visualization.common import (FAMILY_COLORS, FAMILY_MARKERS, FAMILY_ORDER, MUTED_TEXT_COLOR,
                                      TEXT_COLOR, add_figure_note, apply_axes_style, find_result_files,
                                      save_figure, write_summary_tables)
from src.visualization.plot_classification import load_classification_results

VARIANT_LINE_STYLES = ["-", "--", ":"]   # within one family, ordered by GMACs
# Label offsets (points, x / y) per scatter x axis; a negative x offset right-aligns the label.
# Models not listed use (7, 0).
LABEL_OFFSETS = {
    "gmacs": {},
    "params_m": {},
    "backbone_top1": {},
}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments (results root, output folder, cost cache)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results_root", type=Path, default=Path("outputs"),
                        help="Folder searched recursively for seg_*/eval.json and classification results")
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/visualization"),
                        help="Plots go to <output_dir>/segmentation/")
    parser.add_argument("--recompute_cost", action="store_true",
                        help="Ignore seg_cost.csv and recount params / GMACs of runs without benchmark.json")
    return parser.parse_args()


def format_model_label(run_name: str) -> tuple[str, str]:
    """Turn a run folder name into its family and short display label.

    Args:
        run_name: e.g. "seg_mobilenet_v1", "seg_mobilenet_v3_large", "seg_mobilenet_v4_hybrid_medium".

    Returns:
        (family, label), e.g. ("V4", "V4 HybridMedium").
    """
    name_parts = run_name.removeprefix("seg_mobilenet_").split("_")   # ["v4", "hybrid", "medium"]
    family = name_parts[0].upper()
    if len(name_parts) == 1:
        return family, family
    if family == "V3":
        return family, f"V3 {name_parts[1].capitalize()}"
    return family, family + " " + "".join(part.capitalize() for part in name_parts[1:])


def find_backbone_run(model_config: dict) -> str:
    """Name the classification run of the ImageNet checkpoint a segmentation backbone was initialized from.

    Args:
        model_config: The `model` section of the segmentation config.

    Returns:
        Run-name prefix, e.g. "keras_mobilenet_v3_large_1.0_224" or
        "garden_mobilenetv4_conv_small.e2400_r224_in1k_" (V4 runs end with the eval resolution).
    """
    if model_config["backbone"] == "mobilenet_v4":
        return f"garden_{Path(model_config['checkpoint_dir']).name}_"
    return f"keras_{model_config['backbone']}_{float(model_config.get('alpha', 1.0))}_224"


def count_model_cost(model_config: dict) -> dict:
    """Count params and GMACs of a randomly initialized segmentation model (same profiler as benchmark.py).

    Args:
        model_config: The `model` section of the segmentation config.

    Returns:
        {"params_total": ..., "gmacs": ...} at the config's input size, batch 1.
    """
    from src.models.segmentation_model import build_segmentation_model
    from src.segmentation.benchmark import count_flops

    model = build_segmentation_model(model_config, pretrained=False)
    return {"params_total": int(model.count_params()),
            "gmacs": count_flops(model, model_config["input_size"]) / 2e9}


def load_model_costs(run_dirs: dict[str, Path], cache_path: Path, recompute_cost: bool) -> pd.DataFrame:
    """Get params / GMACs (and latency if benchmarked) of every run: benchmark.json, then cache, then count.

    Args:
        run_dirs: Run name -> run folder.
        cache_path: seg_cost.csv cache of counted costs.
        recompute_cost: True ignores the cache.

    Returns:
        One row per run: run, params_m, gmacs, latency_gpu_ms, latency_cpu_ms, cost_source.
    """
    cached_costs = (pd.read_csv(cache_path).set_index("run")
                    if cache_path.exists() and not recompute_cost else pd.DataFrame())
    rows, counted_rows = [], []
    for run_name, run_dir in run_dirs.items():
        benchmark_path = run_dir / "benchmark.json"
        if benchmark_path.exists():
            benchmark = json.loads(benchmark_path.read_text())
            rows.append({"run": run_name, "params_m": benchmark["params_total"] / 1e6, "gmacs": benchmark["gmacs"],
                         "latency_gpu_ms": benchmark.get("latency_gpu", {}).get("median_ms", np.nan),
                         "latency_cpu_ms": benchmark.get("latency_cpu", {}).get("median_ms", np.nan),
                         "cost_source": "benchmark.json"})
            continue
        if run_name in cached_costs.index:
            cost = cached_costs.loc[run_name]
        else:
            print(f"Counting params / GMACs of {run_name} (random weights, CPU) ...")
            model_config = yaml.safe_load((run_dir / "config.yaml").read_text())["model"]
            counted = count_model_cost(model_config)
            cost = {"params_m": counted["params_total"] / 1e6, "gmacs": counted["gmacs"]}
        counted_rows.append({"run": run_name, "params_m": cost["params_m"], "gmacs": cost["gmacs"]})
        rows.append({**counted_rows[-1], "latency_gpu_ms": np.nan, "latency_cpu_ms": np.nan,
                     "cost_source": "counted"})
    if counted_rows:
        pd.DataFrame(counted_rows).to_csv(cache_path, index=False)
    return pd.DataFrame(rows)


def load_segmentation_results(results_root: Path, excluded_dir: Path, cache_path: Path,
                              recompute_cost: bool) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Collect eval metrics, costs, backbone top-1 and training logs of every segmentation run.

    Args:
        results_root: Folder searched recursively.
        excluded_dir: Plot output folder (ignored).
        cache_path: seg_cost.csv cache.
        recompute_cost: True recounts costs.

    Returns:
        summary: one row per run, sorted by family then GMACs;
        class_iou: [21 classes, runs] IoU table (%), columns in summary order;
        train_logs: run name -> per-epoch DataFrame (epoch, learning_rate, loss).
    """
    newest_evals, run_dirs = {}, {}
    for eval_path in find_result_files(results_root, "eval.json", excluded_dir):
        run_name = eval_path.parent.name
        eval_result = json.loads(eval_path.read_text())
        if run_name.startswith("seg_") and (run_name not in newest_evals
                                            or eval_result["date"] > newest_evals[run_name]["date"]):
            newest_evals[run_name] = eval_result
            run_dirs[run_name] = eval_path.parent

    classification = load_classification_results(results_root, excluded_dir)
    costs = load_model_costs(run_dirs, cache_path, recompute_cost).set_index("run")
    rows, train_logs = [], {}
    for run_name, eval_result in newest_evals.items():
        model_config = yaml.safe_load((run_dirs[run_name] / "config.yaml").read_text())["model"]
        backbone_run = find_backbone_run(model_config)
        backbone_matches = classification[classification["run"].str.startswith(backbone_run)]
        train_logs[run_name] = pd.read_csv(run_dirs[run_name] / "train_log.csv")
        family, label = format_model_label(run_name)
        rows.append({
            "run": run_name,
            "label": label,
            "family": family,
            "backbone_run": backbone_matches["run"].iloc[0] if len(backbone_matches) else "",
            "backbone_top1": backbone_matches["top1"].iloc[0] if len(backbone_matches) else np.nan,
            **costs.loc[run_name].to_dict(),
            "miou": eval_result["miou"],
            "pixel_accuracy": eval_result["pixel_accuracy"],
            "final_loss": train_logs[run_name]["loss"].iloc[-1],
            "epochs": len(train_logs[run_name]),
            "num_images": eval_result["num_images"],
            "input_size": eval_result["input_size"],
        })
    summary = pd.DataFrame(rows)
    summary["family_rank"] = summary["family"].map(FAMILY_ORDER.index)
    summary = summary.sort_values(["family_rank", "gmacs"]).drop(columns="family_rank").reset_index(drop=True)
    class_iou = pd.DataFrame({run_name: newest_evals[run_name]["class_iou"] for run_name in summary["run"]})
    return summary, class_iou, train_logs


def plot_miou_bars(summary: pd.DataFrame, path: Path) -> None:
    """Plot horizontal bars of mIoU and pixel accuracy per model, sorted by mIoU (two panels).

    Args:
        summary: Segmentation results table.
        path: Output .png path.
    """
    ranked = summary.sort_values("miou")
    bar_colors = [FAMILY_COLORS[family] for family in ranked["family"]]
    figure, (miou_axes, accuracy_axes) = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for axes, column, title in [(miou_axes, "miou", "Mean IoU (%)"),
                                (accuracy_axes, "pixel_accuracy", "Pixel accuracy (%)")]:
        bars = axes.barh(ranked["label"], ranked[column], color=bar_colors, height=0.68)
        axes.bar_label(bars, fmt="%.2f", fontsize=8.5, padding=3, color=TEXT_COLOR)
        axes.set_xlim(0, 105)
        axes.set_title(title, fontsize=11)
        apply_axes_style(axes, "x")
    legend_handles = [plt.Rectangle((0, 0), 1, 1, color=FAMILY_COLORS[family]) for family in FAMILY_ORDER
                      if family in set(summary["family"])]
    figure.legend(legend_handles, [f"MobileNet{family}" for family in FAMILY_ORDER if family in set(summary["family"])],
                  loc="upper center", ncols=4, frameon=False, fontsize=9)
    add_figure_note(figure, f"PASCAL VOC 2012 val ({summary['num_images'].iloc[0]} images), LR-ASPP head, "
                            f"output stride 16, {summary['input_size'].iloc[0]} × {summary['input_size'].iloc[0]} input.")
    figure.tight_layout(rect=(0, 0.04, 1, 0.92))
    save_figure(figure, path)


def plot_class_iou_heatmap(summary: pd.DataFrame, class_iou: pd.DataFrame, path: Path) -> None:
    """Plot the IoU of every VOC class (rows) for every model (columns, sorted by mIoU), plus an mIoU row.

    Args:
        summary: Segmentation results table.
        class_iou: [21 classes, runs] IoU table (%).
        path: Output .png path.
    """
    ranked = summary.sort_values("miou")
    iou_table = class_iou[ranked["run"]]                                         # [21, M]
    iou_table = pd.concat([iou_table, pd.DataFrame([ranked["miou"].values], index=["mIoU"],
                                                   columns=ranked["run"])])     # [22, M]
    figure, axes = plt.subplots(figsize=(1.25 * len(ranked) + 3, 9.5))
    image = axes.imshow(iou_table.values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for row_index in range(iou_table.shape[0]):
        for column_index in range(iou_table.shape[1]):
            iou = iou_table.iat[row_index, column_index]
            axes.text(column_index, row_index, f"{iou:.1f}", ha="center", va="center", fontsize=8,
                      fontweight="bold" if row_index == iou_table.shape[0] - 1 else "normal",
                      color="white" if iou > 60 else TEXT_COLOR)
    axes.axhline(iou_table.shape[0] - 1.5, color="white", linewidth=3)
    axes.set_xticks(range(len(ranked)), ranked["label"], rotation=30, ha="right", rotation_mode="anchor", fontsize=9)
    axes.set_yticks(range(iou_table.shape[0]), iou_table.index, fontsize=9)
    axes.tick_params(length=0, labelcolor=TEXT_COLOR)
    for side in axes.spines.values():
        side.set_visible(False)
    axes.set_title("IoU per PASCAL VOC class (%), models ordered by mIoU", fontsize=11, color=TEXT_COLOR)
    figure.colorbar(image, ax=axes, fraction=0.04, pad=0.02).outline.set_visible(False)
    figure.tight_layout()
    save_figure(figure, path)


def plot_training_curves(summary: pd.DataFrame, train_logs: dict[str, pd.DataFrame], path: Path) -> None:
    """Plot the training loss per epoch of every model and the shared learning-rate schedule.

    Args:
        summary: Segmentation results table (family / GMACs order sets the line styles).
        train_logs: Run name -> per-epoch DataFrame with epoch, learning_rate, loss.
        path: Output .png path.
    """
    figure, (loss_axes, lr_axes) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.6, 1]})
    for family in FAMILY_ORDER:
        family_runs = summary[summary["family"] == family]
        for line_style, (_, row) in zip(VARIANT_LINE_STYLES, family_runs.iterrows()):
            train_log = train_logs[row["run"]]
            loss_axes.plot(train_log["epoch"] + 1, train_log["loss"], color=FAMILY_COLORS[family],
                           linestyle=line_style, linewidth=2, label=row["label"])
    loss_axes.set_yscale("log")
    loss_axes.set_xlabel("Epoch (1000 steps, batch 16)")
    loss_axes.set_ylabel("Training loss (log scale)")
    loss_axes.set_title("Training loss (cross-entropy + weight decay)", fontsize=11)
    loss_axes.legend(frameon=False, fontsize=9, ncols=2)
    apply_axes_style(loss_axes, "both")

    first_log = train_logs[summary["run"].iloc[0]]
    lr_axes.plot(first_log["epoch"] + 1, first_log["learning_rate"], color=MUTED_TEXT_COLOR, linewidth=2,
                 marker="o", markersize=3)
    lr_axes.set_xlabel("Epoch")
    lr_axes.set_ylabel("Learning rate at epoch end")
    lr_axes.set_title("Learning rate at epoch end (all models; warmup = first 1000 steps)", fontsize=11)
    apply_axes_style(lr_axes, "both")
    figure.tight_layout()
    save_figure(figure, path)


def plot_labeled_scatter(axes: plt.Axes, summary: pd.DataFrame, x_column: str) -> None:
    """Scatter mIoU against one column, one color + marker per family, every model labeled.

    Args:
        axes: Target axes.
        summary: Segmentation results table.
        x_column: x-axis column.
    """
    for family in FAMILY_ORDER:
        family_runs = summary[summary["family"] == family]
        axes.scatter(family_runs[x_column], family_runs["miou"], s=70, color=FAMILY_COLORS[family],
                     marker=FAMILY_MARKERS[family], edgecolor="white", linewidth=1, zorder=3,
                     label=f"MobileNet{family}")
    for _, row in summary.iterrows():
        label_offset = LABEL_OFFSETS[x_column].get(row["run"], (7, 0))
        axes.annotate(row["label"], (row[x_column], row["miou"]), xytext=label_offset, textcoords="offset points",
                      fontsize=8.5, color=TEXT_COLOR, va="center", ha="right" if label_offset[0] < 0 else "left")
    axes.set_ylabel("VOC val mIoU (%)")
    apply_axes_style(axes, "both")


def plot_miou_vs_cost(summary: pd.DataFrame, path: Path) -> None:
    """Plot mIoU against GMACs and against params (two panels, log x).

    Args:
        summary: Segmentation results table.
        path: Output .png path.
    """
    figure, (gmacs_axes, params_axes) = plt.subplots(1, 2, figsize=(14, 5.4))
    for axes, column, xlabel in [(gmacs_axes, "gmacs", "GMACs per image (log scale)"),
                                 (params_axes, "params_m", "Parameters (M, log scale)")]:
        plot_labeled_scatter(axes, summary, column)
        axes.set_xscale("log")
        axes.set_xlabel(xlabel)
        x_low, x_high = summary[column].min(), summary[column].max()
        axes.set_xlim(x_low / 1.3, x_high * 2.2)
    gmacs_axes.set_title("mIoU vs compute", fontsize=11)
    params_axes.set_title("mIoU vs model size", fontsize=11)
    gmacs_axes.legend(frameon=False, loc="lower right", fontsize=9)
    input_size = summary["input_size"].iloc[0]
    add_figure_note(figure, f"Whole model (backbone + LR-ASPP + upsampling) at {input_size} × {input_size}, batch 1. "
                            "Costs from benchmark.json when present, else counted with random weights.")
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    save_figure(figure, path)


def plot_miou_vs_imagenet(summary: pd.DataFrame, path: Path) -> None:
    """Plot VOC mIoU against the ImageNet-1k top-1 of the backbone checkpoint each model started from.

    Args:
        summary: Segmentation results table.
        path: Output .png path.
    """
    figure, axes = plt.subplots(figsize=(8.5, 5.4))
    plot_labeled_scatter(axes, summary, "backbone_top1")
    axes.set_xlim(summary["backbone_top1"].min() - 1.5, summary["backbone_top1"].max() + 3.5)
    axes.set_xlabel("ImageNet-1k top-1 of the backbone checkpoint (%)")
    axes.set_title("Does a better ImageNet backbone give better segmentation?", fontsize=11)
    axes.legend(frameon=False, loc="lower right", fontsize=9)
    correlation = np.corrcoef(summary["backbone_top1"], summary["miou"])[0, 1]
    add_figure_note(figure, f"Pearson r = {correlation:.2f} over {len(summary)} models.")
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    save_figure(figure, path)


def main() -> None:
    """Load the segmentation results, draw every figure and write the summary tables."""
    args = parse_args()
    configure_device("cpu")   # costs of runs without benchmark.json are counted on the CPU
    output_dir = args.output_dir / "segmentation"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary, class_iou, train_logs = load_segmentation_results(args.results_root, args.output_dir,
                                                               output_dir / "seg_cost.csv", args.recompute_cost)
    print(f"Loaded {len(summary)} segmentation runs: {', '.join(summary['label'])}")

    plot_miou_bars(summary, output_dir / "seg_miou.png")
    plot_class_iou_heatmap(summary, class_iou, output_dir / "seg_class_iou.png")
    plot_training_curves(summary, train_logs, output_dir / "seg_training_curves.png")
    plot_miou_vs_cost(summary, output_dir / "seg_miou_vs_cost.png")
    plot_miou_vs_imagenet(summary, output_dir / "seg_vs_imagenet.png")

    class_iou.set_axis(summary["label"], axis=1).to_csv(output_dir / "class_iou.csv", index_label="class")
    table_columns = ["run", "label", "family", "backbone_run", "backbone_top1", "params_m", "gmacs", "miou",
                     "pixel_accuracy", "final_loss", "epochs", "latency_gpu_ms", "latency_cpu_ms", "cost_source"]
    write_summary_tables(summary[table_columns], output_dir, "PASCAL VOC 2012 segmentation: MobileNet V1-V4 + LR-ASPP")


if __name__ == "__main__":
    main()
