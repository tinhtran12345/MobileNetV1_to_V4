"""Shared helpers of the result plots: result-file discovery, the V1-V4 palette, axis style, tables."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# One fixed hue + marker per MobileNet family (marker = secondary encoding for color-vision deficiency)
FAMILY_COLORS = {"V1": "#257de0", "V2": "#f47230", "V3": "#00b894", "V4": "#6a4ce2"}
FAMILY_MARKERS = {"V1": "o", "V2": "s", "V3": "^", "V4": "D"}
FAMILY_ORDER = ["V1", "V2", "V3", "V4"]
TEXT_COLOR = "#191919"
MUTED_TEXT_COLOR = "#666666"
GRID_COLOR = "#e5e5e5"
SUSPECT_COLOR = "#9c9c9c"


def find_result_files(results_root: Path, file_pattern: str, excluded_dir: Path) -> list[Path]:
    """List result files under the results root, skipping the plot output folder and training backups.

    Args:
        results_root: Folder searched recursively, e.g. outputs/.
        file_pattern: File name glob, e.g. "eval_*.json" or "benchmark.json".
        excluded_dir: Folder whose files are ignored (where the plots are written).

    Returns:
        Matching file paths, sorted.
    """
    excluded_dir = excluded_dir.resolve()
    return sorted(path for path in results_root.rglob(file_pattern)
                  if excluded_dir not in path.resolve().parents and "backup" not in path.parts)


def apply_axes_style(axes: plt.Axes, grid_axis: str = "y") -> None:
    """Apply the shared recessive style: light grid on one axis, no top/right spines, muted ticks.

    Args:
        axes: Matplotlib axes to style.
        grid_axis: "x", "y" or "both".
    """
    axes.grid(axis=grid_axis, color=GRID_COLOR, linewidth=0.8)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color("#bbbbbb")
    axes.tick_params(colors=MUTED_TEXT_COLOR, labelcolor=TEXT_COLOR, labelsize=9)
    axes.xaxis.label.set_color(TEXT_COLOR)
    axes.yaxis.label.set_color(TEXT_COLOR)
    axes.title.set_color(TEXT_COLOR)


def add_figure_note(figure: plt.Figure, note: str) -> None:
    """Write a small muted note in the bottom-left corner of a figure.

    Args:
        figure: Figure to annotate.
        note: Note text.
    """
    figure.text(0.01, 0.01, note, fontsize=8, color=MUTED_TEXT_COLOR, ha="left", va="bottom")


def save_figure(figure: plt.Figure, path: Path) -> None:
    """Save a figure as a 150-dpi PNG and close it.

    Args:
        figure: Figure to save.
        path: Output .png path.
    """
    figure.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"Saved {path}")


def convert_table_to_markdown(table: pd.DataFrame, float_digits: int = 2) -> str:
    """Format a DataFrame as a GitHub Markdown table (no tabulate dependency).

    Args:
        table: Table to format.
        float_digits: Decimals shown for float columns.

    Returns:
        Markdown table text.
    """
    def format_cell(value) -> str:
        if isinstance(value, float):
            return "" if pd.isna(value) else f"{value:.{float_digits}f}"
        return str(value)

    header = "| " + " | ".join(table.columns) + " |"
    separator = "|" + "|".join("---" for _ in table.columns) + "|"
    rows = ["| " + " | ".join(format_cell(value) for value in row) + " |" for row in table.itertuples(index=False)]
    return "\n".join([header, separator, *rows]) + "\n"


def write_summary_tables(table: pd.DataFrame, output_dir: Path, title: str) -> None:
    """Write a results table as summary.csv and summary.md.

    Args:
        table: Results table, one row per run.
        output_dir: Folder of the two files.
        title: Markdown heading.
    """
    table.to_csv(output_dir / "summary.csv", index=False)
    (output_dir / "summary.md").write_text(f"# {title}\n\n" + convert_table_to_markdown(table))
    print(f"Saved {output_dir / 'summary.csv'} and summary.md")
