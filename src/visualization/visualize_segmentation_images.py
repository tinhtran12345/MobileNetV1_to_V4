"""Show the PASCAL VOC 2012 masks of the MobileNet V1-V4 + LR-ASPP models on a few sample val images.

Run from the project root:
    conda run -n ml_final python -m src.visualization.visualize_segmentation_images
    conda run -n ml_final python -m src.visualization.visualize_segmentation_images --image_ids 2007_003711 \
        --device cpu

Models: the eight trained LR-ASPP models of `REPORT_SEGMENTATION_MODELS` in `src/deploy/model_zoo.py` (the
seven deployed ones + V4 ConvLarge), loaded from
<seg_runs_dir>/seg_<run>/final.weights.h5 (the checkpoints behind each seg_<run>/eval.json). Each image is
segmented at its own resolution, gray-padded at the bottom / right to the 512 x 512 input as in the VOC
evaluation, and the predicted class map is cropped back to the image.

Writes to <output_dir>/segmentation/:
- seg_samples.png  one row per image: input, ground truth, then the mask of each model blended over the image,
                   titled with the model's mIoU on that image (VOC val mIoU of the model in the column header);
- seg_samples.csv  per-image mIoU and pixel accuracy of every model.
"""

import argparse
import gc
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from PIL import Image

from src.deploy.model_zoo import DEFAULT_SEG_RUNS_DIR, REPORT_SEGMENTATION_MODELS
from src.deploy.preprocess import VOC_CLASS_NAMES, build_voc_palette, preprocess_segmentation
from src.utils.device import configure_device
from src.visualization.common import MUTED_TEXT_COLOR, TEXT_COLOR, save_figure

VOC_IMAGE_DIR = Path("data/pascal_voc/VOCdevkit/VOC2012/JPEGImages")
VOC_LABEL_DIR = Path("data/pascal_voc/SegmentationClassAug")
DEFAULT_IMAGE_IDS = ("2007_003711", "2007_009084", "2007_001430", "2007_005547")
SHORT_LABELS = {"v1": "V1", "v2": "V2", "v3_small": "V3-Small", "v3_large": "V3-Large",
                "v4_conv_small": "V4-ConvSmall", "v4_conv_medium": "V4-ConvMedium",
                "v4_hybrid_medium": "V4-HybridMedium", "v4_conv_large": "V4-ConvLarge"}
NUM_CLASSES = len(VOC_CLASS_NAMES)
IGNORE_LABEL = 255
IGNORE_COLOR = (224, 224, 224)          # object borders / difficult pixels of the ground truth
MASK_ALPHA = 0.6


def parse_args() -> argparse.Namespace:
    """Parse the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image_ids", nargs="+", default=list(DEFAULT_IMAGE_IDS), help="VOC 2012 val image ids")
    parser.add_argument("--seg_runs_dir", type=Path, default=DEFAULT_SEG_RUNS_DIR,
                        help="folder of the seg_<run>/ training outputs (final.weights.h5, eval.json)")
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/visualization"),
                        help="the figure goes to <output_dir>/segmentation/")
    parser.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto")
    return parser.parse_args()


def predict_class_maps(name: str, images: list[Image.Image], seg_runs_dir: Path) -> tuple[list[np.ndarray], dict]:
    """Segment the sample images with one trained LR-ASPP model.

    Args:
        name: Key of `REPORT_SEGMENTATION_MODELS`.
        images: N RGB images, each side <= the model input size (VOC images are <= 500 px).
        seg_runs_dir: Folder of the seg_<run>/final.weights.h5 checkpoints.

    Returns:
        (class_maps, settings): N predicted class maps [h_i, w_i] int in [0, 20], and the model settings.
    """
    from src.deploy.model_zoo import build_segmentation_model

    model, settings = build_segmentation_model(name, seg_runs_dir)
    class_maps = []
    for image in images:
        model_input, fitted_image = preprocess_segmentation(image, settings["input_size"])  # [1, S, S, 3]
        logits = np.asarray(model(model_input / 127.5 - 1.0, training=False))               # [1, S, S, 21]
        class_map = logits[0].argmax(axis=-1)                                                # [S, S]
        class_maps.append(class_map[:fitted_image.height, :fitted_image.width])             # [h, w]
    del model
    gc.collect()
    return class_maps, settings


def compute_image_scores(class_map: np.ndarray, label_map: np.ndarray) -> tuple[float, float]:
    """Compute the mIoU and pixel accuracy of one predicted mask, ignoring the 255 pixels.

    The mIoU averages the classes present in the ground truth or the prediction of this image.

    Args:
        class_map: Predicted classes [h, w] int in [0, 20].
        label_map: Ground-truth classes [h, w] uint8 in [0, 20] or 255 (ignored).

    Returns:
        (mIoU, pixel accuracy), both in percent.
    """
    valid = label_map != IGNORE_LABEL                                            # [h, w]
    predicted, target = class_map[valid], label_map[valid].astype(np.int64)       # [P]
    confusion = np.bincount(target * NUM_CLASSES + predicted, minlength=NUM_CLASSES ** 2)
    confusion = confusion.reshape(NUM_CLASSES, NUM_CLASSES)                       # [21, 21] rows = ground truth
    intersection = np.diag(confusion)
    union = confusion.sum(axis=0) + confusion.sum(axis=1) - intersection
    present = union > 0
    return 100.0 * float(np.mean(intersection[present] / union[present])), 100.0 * float(np.mean(predicted == target))


def blend_class_map(image: Image.Image, class_map: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """Blend the colored mask over the image; background stays as the image, ignored pixels are light gray.

    Args:
        image: RGB image of size (w, h).
        class_map: Classes [h, w] in [0, 20], or 255 for ignored ground-truth pixels.
        palette: VOC colors [21, 3] uint8.

    Returns:
        Blended image [h, w, 3] uint8.
    """
    image_pixels = np.asarray(image, dtype=np.float32)                            # [h, w, 3]
    full_palette = np.zeros((256, 3), dtype=np.float32)
    full_palette[:NUM_CLASSES] = palette
    full_palette[IGNORE_LABEL] = IGNORE_COLOR
    color_pixels = full_palette[class_map]                                        # [h, w, 3]
    foreground = ((class_map > 0) & (class_map != IGNORE_LABEL))[..., None]       # [h, w, 1]
    blended = np.where(foreground, (1 - MASK_ALPHA) * image_pixels + MASK_ALPHA * color_pixels, image_pixels)
    blended = np.where((class_map == IGNORE_LABEL)[..., None], color_pixels, blended)
    return blended.round().astype(np.uint8)


def plot_sample_masks(images: list[Image.Image], label_maps: list[np.ndarray], predictions: dict,
                      image_ids: list[str], path: Path) -> None:
    """Draw the [input | ground truth | model 1 .. model M] grid, one row per sample image.

    Args:
        images: N RGB images.
        label_maps: N ground-truth maps [h_i, w_i] (255 = ignored).
        predictions: Model name -> {"class_maps": N maps [h_i, w_i], "scores": N (mIoU, pixel acc),
            "val_miou": VOC val mIoU of the model}.
        image_ids: N VOC image ids.
        path: Output .png path.
    """
    palette = build_voc_palette()
    model_names = list(predictions)
    num_rows, num_columns = len(images), len(model_names) + 2
    figure, axes_grid = plt.subplots(num_rows, num_columns, figsize=(1.85 * num_columns, 1.75 * num_rows + 0.9),
                                     squeeze=False)
    shown_classes = set()
    for row, (image, label_map, image_id) in enumerate(zip(images, label_maps, image_ids)):
        cells = [(np.asarray(image), image_id), (blend_class_map(image, label_map, palette), "Ground truth")]
        shown_classes.update(np.unique(label_map[label_map != IGNORE_LABEL]).tolist())
        for name in model_names:
            class_map = predictions[name]["class_maps"][row]
            image_miou, _ = predictions[name]["scores"][row]
            cells.append((blend_class_map(image, class_map, palette), f"mIoU {image_miou:.1f}"))
            shown_classes.update(np.unique(class_map).tolist())
        for column, (cell_pixels, cell_title) in enumerate(cells):
            axes = axes_grid[row, column]
            axes.imshow(cell_pixels)
            axes.set_title(cell_title, fontsize=8, color=TEXT_COLOR if column < 2 else MUTED_TEXT_COLOR, pad=2)
            axes.axis("off")

    column_headers = ["Input", "Ground truth"] + [f"{SHORT_LABELS[name]}\nval mIoU {predictions[name]['val_miou']:.1f}"
                                                  for name in model_names]
    for column, header in enumerate(column_headers):
        axes_grid[0, column].annotate(header, xy=(0.5, 1.0), xycoords="axes fraction", xytext=(0, 13),
                                      textcoords="offset points", ha="center", va="bottom", fontsize=9,
                                      color=TEXT_COLOR, fontweight="bold")
    legend_handles = [Patch(facecolor=palette[class_id] / 255.0, edgecolor="#888888", linewidth=0.5,
                            label=VOC_CLASS_NAMES[class_id]) for class_id in sorted(shown_classes) if class_id > 0]
    legend_handles.append(Patch(facecolor=np.array(IGNORE_COLOR) / 255.0, edgecolor="#888888", linewidth=0.5,
                                label="ignore (255)"))
    figure.legend(handles=legend_handles, loc="lower center", ncol=min(len(legend_handles), 10), fontsize=8,
                  frameon=False, bbox_to_anchor=(0.5, 0.0))
    figure.suptitle("PASCAL VOC 2012 val sample masks (MobileNet backbone + LR-ASPP; cell title = mIoU on that image)",
                    fontsize=11, color=TEXT_COLOR, y=1.0)
    figure.tight_layout(rect=(0, 0.05, 1, 0.97), h_pad=1.6, w_pad=0.3)
    save_figure(figure, path)


def main() -> None:
    """Segment the sample images with the eight trained models and draw the mask grid."""
    args = parse_args()
    device = configure_device(args.device)
    output_dir = args.output_dir / "segmentation"
    output_dir.mkdir(parents=True, exist_ok=True)
    images = [Image.open(VOC_IMAGE_DIR / f"{image_id}.jpg").convert("RGB") for image_id in args.image_ids]
    label_maps = [np.asarray(Image.open(VOC_LABEL_DIR / f"{image_id}.png")) for image_id in args.image_ids]
    print(f"Segmenting {len(images)} sample images on {device}")

    predictions, table_rows = {}, []
    for name in REPORT_SEGMENTATION_MODELS:
        class_maps, settings = predict_class_maps(name, images, args.seg_runs_dir)
        eval_result = json.loads((args.seg_runs_dir / f"seg_{settings['run']}" / "eval.json").read_text())
        scores = [compute_image_scores(class_map, label_map) for class_map, label_map in zip(class_maps, label_maps)]
        predictions[name] = {"class_maps": class_maps, "scores": scores, "val_miou": eval_result["miou"]}
        for image_id, (image_miou, pixel_accuracy) in zip(args.image_ids, scores):
            table_rows.append({"image_id": image_id, "model": settings["label"], "image_miou": round(image_miou, 2),
                               "pixel_accuracy": round(pixel_accuracy, 2)})
        print(f"  {SHORT_LABELS[name]:16s} image mIoU " + " ".join(f"{score[0]:5.1f}" for score in scores))

    plot_sample_masks(images, label_maps, predictions, args.image_ids, output_dir / "seg_samples.png")
    pd.DataFrame(table_rows).to_csv(output_dir / "seg_samples.csv", index=False)
    print(f"Saved {output_dir / 'seg_samples.csv'}")


if __name__ == "__main__":
    main()
