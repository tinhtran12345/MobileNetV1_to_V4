"""Show the ImageNet-1k predictions of the MobileNet V1-V4 classifiers on a few sample images.

Run from the project root:
    conda run -n ml_final python -m src.visualization.visualize_classification_images
    conda run -n ml_final python -m src.visualization.visualize_classification_images --class_indices 207 281 \
        --device cpu

Models: the seven deployed classifiers of `src/deploy/model_zoo.py` (keras.applications V1 / V2 / V3-Small /
V3-Large 1.0 @224, timm MobileNetV4 ConvSmall / ConvMedium / HybridMedium converted to Model Garden), each with
its ImageNet eval preprocessing (center crop). Sample images: the first ImageNet val image of each class in
--class_indices. The ImageNet top-1 of each model is read from its newest eval_*.json under --results_root.

Writes to <output_dir>/classification/:
- cls_samples.png  one row per image: the cropped image with its true class, then the top-3 classes and
                   probabilities of each model (top-1 bar green with a check mark if correct, red with a cross if not);
- cls_samples.csv  the top-3 predictions of every model on every image.
"""

import argparse
import gc
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.deploy.model_zoo import CLASSIFICATION_MODELS, IMAGENET_LABELS_PATH, describe_classification_model
from src.deploy.preprocess import preprocess_classification
from src.utils.device import configure_device
from src.visualization.common import GRID_COLOR, MUTED_TEXT_COLOR, TEXT_COLOR, find_result_files, save_figure

IMAGENET_VAL_DIR = Path("data/imagenet/val")
DEFAULT_CLASS_INDICES = (207, 281, 409, 817)   # golden retriever, tabby, analog clock, sports car
SHORT_LABELS = {"v1": "V1", "v2": "V2", "v3_small": "V3-Small", "v3_large": "V3-Large",
                "v4_conv_small": "V4-ConvSmall", "v4_conv_medium": "V4-ConvMedium",
                "v4_hybrid_medium": "V4-HybridMedium"}
TOP_K = 3
CORRECT_COLOR, WRONG_COLOR, OTHER_COLOR = "#2e9e5b", "#d64541", "#c8c8c8"


def parse_args() -> argparse.Namespace:
    """Parse the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--class_indices", type=int, nargs="+", default=list(DEFAULT_CLASS_INDICES),
                        help="ImageNet class indices (0-999); the first val image of each class is shown")
    parser.add_argument("--results_root", type=Path, default=Path("outputs"),
                        help="folder searched recursively for the eval_*.json files")
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/visualization"),
                        help="the figure goes to <output_dir>/classification/")
    parser.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto")
    return parser.parse_args()


def read_class_names() -> list[str]:
    """Read the 1000 ImageNet class names (first synonym) in model output order.

    Returns:
        1000 class names, index i = output i of the 1000-class models.
    """
    lines = IMAGENET_LABELS_PATH.read_text().splitlines()[1:]                 # line 0 is "0:background"
    return [line.split(":", 1)[1].split(",")[0].strip() for line in lines]


def find_sample_images(class_indices: list[int]) -> list[Path]:
    """Pick the first ImageNet val image (sorted by file name) of each class.

    Args:
        class_indices: ImageNet class indices in [0, 999] (sorted-synset order).

    Returns:
        One JPEG path per class index.
    """
    synsets = sorted(path.name for path in IMAGENET_VAL_DIR.iterdir())
    return [sorted((IMAGENET_VAL_DIR / synsets[class_index]).glob("*.JPEG"))[0] for class_index in class_indices]


def find_eval_run_name(settings: dict) -> str:
    """Name of the outputs/<run>/ folder holding the ImageNet eval of a deployed classifier.

    Args:
        settings: `describe_classification_model` output.

    Returns:
        e.g. "keras_mobilenet_v3_small_1.0_224" or "garden_mobilenetv4_conv_small.e2400_r224_in1k_224".
    """
    if settings["source"] == "keras":
        return f"keras_{settings['architecture']}_{settings['alpha']:.1f}_{settings['input_size']}"
    return f"garden_{settings['timm_name']}_{settings['input_size']}"


def load_imagenet_top1(results_root: Path, excluded_dir: Path, run_name: str) -> float:
    """Read the ImageNet top-1 of a run from its newest eval_*.json.

    Args:
        results_root: Folder searched recursively.
        excluded_dir: Folder ignored by the search (the plot outputs).
        run_name: Run folder name.

    Returns:
        Top-1 accuracy in percent.
    """
    eval_files = [path for path in find_result_files(results_root, "eval_*.json", excluded_dir)
                  if path.parent.name == run_name]
    eval_results = [json.loads(path.read_text()) for path in eval_files]
    return max(eval_results, key=lambda result: result["timestamp"])["top1"]


def predict_top_k(name: str, images: list[Image.Image]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Run one classifier on the sample images and keep its top-k classes.

    Args:
        name: Key of `CLASSIFICATION_MODELS`.
        images: N RGB sample images.

    Returns:
        (top_classes, top_probabilities, crops, settings): class indices [N, K] int, probabilities [N, K]
        in [0, 1], the center-cropped model inputs [N, S, S, 3] uint8, and the model settings.
    """
    from src.deploy.model_zoo import build_classification_model

    import tensorflow as tf

    model, settings = build_classification_model(name)
    crops = np.concatenate([preprocess_classification(image, settings["input_size"], settings["crop_pct"],
                                                      settings["interpolation"]) for image in images])  # [N, S, S, 3]
    scores = np.asarray(model(crops / 127.5 - 1.0, training=False))                                       # [N, 1000]
    probabilities = np.asarray(tf.nn.softmax(scores)) if settings["outputs_logits"] else scores
    top_classes = np.argsort(-probabilities, axis=1)[:, :TOP_K]                                           # [N, K]
    top_probabilities = np.take_along_axis(probabilities, top_classes, axis=1)                            # [N, K]
    del model
    gc.collect()
    return top_classes, top_probabilities, crops.astype(np.uint8), settings


def draw_top_k_bars(axes: plt.Axes, top_classes: np.ndarray, top_probabilities: np.ndarray, true_class: int,
                    class_names: list[str]) -> None:
    """Draw the top-k predictions of one model on one image as horizontal bars.

    Args:
        axes: Cell of the figure.
        top_classes: Predicted class indices [K], best first.
        top_probabilities: Their probabilities [K] in [0, 1].
        true_class: Ground-truth class index.
        class_names: The 1000 class names.
    """
    is_correct = top_classes[0] == true_class
    bar_colors = [CORRECT_COLOR if is_correct else WRONG_COLOR] + [OTHER_COLOR] * (len(top_classes) - 1)
    positions = np.arange(len(top_classes))[::-1]                     # best class on top
    axes.barh(positions, top_probabilities, height=0.7, color=bar_colors)
    for position, class_index, probability in zip(positions, top_classes, top_probabilities):
        text_weight = "bold" if class_index == true_class else "normal"
        axes.text(0.02, position, f"{class_names[class_index][:20]}  {probability:.2f}", va="center", ha="left",
                  fontsize=7.5, color=TEXT_COLOR, fontweight=text_weight)
    mark = "✓ correct" if is_correct else "✗ wrong"
    axes.set_title(mark, fontsize=8, color=CORRECT_COLOR if is_correct else WRONG_COLOR, pad=2)
    axes.set_xlim(0, 1)
    axes.set_ylim(-0.6, len(top_classes) - 0.4)
    axes.set_yticks([])
    axes.set_xticks([0, 0.5, 1])
    axes.tick_params(labelsize=6.5, colors=MUTED_TEXT_COLOR)
    axes.grid(axis="x", color=GRID_COLOR, linewidth=0.6)
    axes.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color("#bbbbbb")


def plot_sample_predictions(predictions: dict, display_crops: np.ndarray, true_classes: list[int],
                            class_names: list[str], path: Path) -> None:
    """Draw the [image | model 1 .. model M] grid, one row per sample image.

    Args:
        predictions: Model name -> {"top_classes" [N, K], "top_probabilities" [N, K], "top1" (ImageNet %)}.
        display_crops: Center crops shown in the first column [N, 224, 224, 3] uint8.
        true_classes: N ground-truth class indices.
        class_names: The 1000 class names.
        path: Output .png path.
    """
    model_names = list(predictions)
    num_rows, num_columns = len(true_classes), len(model_names) + 1
    figure, axes_grid = plt.subplots(num_rows, num_columns, figsize=(2.0 * num_columns, 1.9 * num_rows),
                                     gridspec_kw={"width_ratios": [1.15] + [1.0] * len(model_names)},
                                     squeeze=False)
    for row, true_class in enumerate(true_classes):
        image_axes = axes_grid[row, 0]
        image_axes.imshow(display_crops[row])
        image_axes.set_xticks([])
        image_axes.set_yticks([])
        image_axes.set_xlabel(f"GT: {class_names[true_class]}", fontsize=8.5, color=TEXT_COLOR, fontweight="bold")
        for column, name in enumerate(model_names, start=1):
            draw_top_k_bars(axes_grid[row, column], predictions[name]["top_classes"][row],
                            predictions[name]["top_probabilities"][row], true_class, class_names)
    axes_grid[0, 0].set_title("Input (center crop)", fontsize=9, color=TEXT_COLOR, pad=14)
    for column, name in enumerate(model_names, start=1):
        axes_grid[0, column].annotate(f"{SHORT_LABELS[name]}\nImageNet top-1 {predictions[name]['top1']:.1f}%",
                                      xy=(0.5, 1.0), xycoords="axes fraction", xytext=(0, 14),
                                      textcoords="offset points", ha="center", va="bottom", fontsize=9,
                                      color=TEXT_COLOR, fontweight="bold")
    figure.suptitle(f"ImageNet-1k sample predictions (top-{TOP_K} probabilities; bold = true class)",
                    fontsize=11, color=TEXT_COLOR, y=1.0)
    figure.tight_layout(h_pad=1.2, w_pad=0.6)
    save_figure(figure, path)


def main() -> None:
    """Classify the sample images with the seven deployed models and draw the prediction grid."""
    args = parse_args()
    device = configure_device(args.device)
    output_dir = args.output_dir / "classification"
    output_dir.mkdir(parents=True, exist_ok=True)
    class_names = read_class_names()
    image_paths = find_sample_images(args.class_indices)
    images = [Image.open(path).convert("RGB") for path in image_paths]
    print(f"Classifying {len(images)} sample images on {device}")

    predictions, display_crops, table_rows = {}, None, []
    for name in CLASSIFICATION_MODELS:
        top_classes, top_probabilities, crops, settings = predict_top_k(name, images)
        top1 = load_imagenet_top1(args.results_root, args.output_dir, find_eval_run_name(settings))
        predictions[name] = {"top_classes": top_classes, "top_probabilities": top_probabilities, "top1": top1}
        if display_crops is None:                       # V1 @224 crop shown in the first column
            display_crops = crops
        for image_path, true_class, classes, probabilities in zip(image_paths, args.class_indices, top_classes,
                                                                    top_probabilities):
            row = {"image": image_path.name, "true_class": class_names[true_class], "model": settings["label"],
                   "correct": bool(classes[0] == true_class)}
            for rank, (class_index, probability) in enumerate(zip(classes, probabilities), start=1):
                row[f"top{rank}_class"], row[f"top{rank}_prob"] = class_names[class_index], round(float(probability), 4)
            table_rows.append(row)
        print(f"  {SHORT_LABELS[name]:16s} correct {sum(classes[0] == true for classes, true in zip(top_classes, args.class_indices))}"
              f"/{len(images)}")

    plot_sample_predictions(predictions, display_crops, args.class_indices, class_names,
                            output_dir / "cls_samples.png")
    pd.DataFrame(table_rows).to_csv(output_dir / "cls_samples.csv", index=False)
    print(f"Saved {output_dir / 'cls_samples.csv'}")


if __name__ == "__main__":
    main()
