"""Evaluate a trained MobileNet + LR-ASPP model on PASCAL VOC 2012 val semantic segmentation (mIoU, pixel accuracy).

Run from the project root:
    conda run -n ml_final python -m src.segmentation.evaluate --config configs/seg_mobilenet_v3_large.yaml
    conda run -n ml_final python -m src.segmentation.evaluate --config configs/seg_mobilenet_v3_large.yaml \
        --weights outputs/seg_mobilenet_v3_large/latest.weights.h5 --max_batches 10

Each val image (at most 500 x 500) is evaluated at its original resolution: image and mask are padded at the
bottom / right to model.input_size, and the argmax of the logits is compared with the padded mask, whose
void / boundary and padding pixels (label 255) are ignored. mIoU averages the per-class IoU over the classes
present in the ground truth or the predictions (21 VOC classes incl. background).

Results go to <output_dir>/eval.json (whole split) or eval_max<N>batches.json (with --max_batches).
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf
from tqdm import tqdm

from src.data.voc_dataset import IGNORE_LABEL, VocSegmentationDataset
from src.models.segmentation_model import build_segmentation_model
from src.segmentation.common import add_common_arguments, load_segmentation_config
from src.utils.device import configure_device
from src.utils.metrics import MeanIoU


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments (config, device, path overrides, weights, batch limit)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser)
    parser.add_argument("--weights", type=Path, default=None,
                        help="Trained weights (default: <output_dir>/final.weights.h5)")
    parser.add_argument("--max_batches", type=int, default=None, help="Evaluate only the first N batches")
    parser.add_argument("--batch_size", type=int, default=None, help="Override data.eval_batch_size")
    return parser.parse_args()


def main() -> None:
    """Evaluate one trained segmentation model and save the metrics as JSON."""
    args = parse_args()
    device_name = configure_device(args.device)
    config = load_segmentation_config(args)
    model_config, data_config = config["model"], config["data"]
    output_dir = Path(config["output_dir"])
    weights_path = args.weights or output_dir / "final.weights.h5"
    batch_size = args.batch_size or data_config["eval_batch_size"]
    print(f"Running on {device_name}; weights: {weights_path}")

    model = build_segmentation_model(model_config, pretrained=False)
    model.load_weights(str(weights_path))
    predict_classes = tf.function(
        lambda images: tf.argmax(model(images, training=False), axis=-1, output_type=tf.int32))  # [B, S, S]

    eval_dataset = VocSegmentationDataset(data_config["voc_dir"], data_config["eval_split"],
                                          model_config["input_size"], batch_size)
    num_batches = -(-len(eval_dataset) // batch_size)
    if args.max_batches:
        num_batches = min(num_batches, args.max_batches)

    metric = MeanIoU(model_config["num_classes"], ignore_label=IGNORE_LABEL)
    num_images = 0
    for images, masks in tqdm(eval_dataset.build().take(num_batches), total=num_batches, desc="Evaluating"):
        predictions = predict_classes(images)                                   # [B, S, S] int32
        metric.update(predictions.numpy(), masks.numpy())                       # masks [B, S, S], 255 ignored
        num_images += images.shape[0]

    class_iou = metric.compute_class_iou()
    results = {
        "config": str(args.config),
        "backbone": model_config["backbone"],
        "checkpoint_dir": model_config.get("checkpoint_dir"),
        "weights": str(weights_path),
        "device": device_name,
        "split": data_config["eval_split"],
        "input_size": model_config["input_size"],
        "num_images": num_images,
        **metric.compute(),
        "class_iou": {name: (None if np.isnan(iou) else 100.0 * float(iou))
                      for name, iou in zip(eval_dataset.class_names, class_iou)},
        "date": datetime.now().isoformat(timespec="seconds"),
    }
    print(f"mIoU {results['miou']:.2f}%  pixel accuracy {results['pixel_accuracy']:.2f}%  ({num_images} images)")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_name = f"eval_max{args.max_batches}batches.json" if args.max_batches else "eval.json"
    (output_dir / output_name).write_text(json.dumps(results, indent=2))
    print(f"Saved {output_dir / output_name}")


if __name__ == "__main__":
    main()
