"""Pretrained MobileNet V1 / V2 / V3 models directly from `keras.applications` (ImageNet weights).

Provides a single factory for both:
- ImageNet evaluation (`include_top=True`, 1000 classes -> use `label_offset=1` in `ImageNetValDataset`).
- Detection / Segmentation backbones (`include_top=False`, feature map `[B, H/32, W/32, C]`).

All models expect inputs in `[-1, 1]` (for V3, `include_preprocessing=False` disables Keras's
internal `[0, 255] -> [-1, 1]` Rescaling layer so inputs match `src/data/preprocessing.py`).

Run ImageNet validation directly from the project root:
    conda run -n ml_final python -m src.models.keras_mobilenet --model mobilenet_v2 --alpha 1.0 --input_size 224
    conda run -n ml_final python -m src.models.keras_mobilenet --model mobilenet_v3_large --max_batches 10
"""

import argparse
from datetime import datetime
import json
from pathlib import Path

import keras

from src.data.datasets import ImageNetValDataset
from src.eval.evaluate import evaluate_model

SUPPORTED_MODELS = (
    "mobilenet_v1",
    "mobilenet_v2",
    "mobilenet_v3_large",
    "mobilenet_v3_small",
    "mobilenet_v3_large_minimalistic",
    "mobilenet_v3_small_minimalistic",
)


def build_keras_mobilenet(model_name: str, input_size: int = 224, alpha: float = 1.0,
                          weights: str | None = "imagenet", include_top: bool = True) -> keras.Model:
    """Build a MobileNet V1, V2 or V3 model from `keras.applications`.

    Args:
        model_name: One of `SUPPORTED_MODELS`.
        input_size: Square input resolution (e.g. 224, 192, 160, 128).
        alpha: Width multiplier (V1: 0.25..1.0; V2: 0.35..1.4; V3: 0.75, 1.0).
        weights: `"imagenet"` for pretrained ImageNet weights, or None for random init.
        include_top: True for the 1000-class ImageNet classifier; False for a backbone
            returning feature maps `[B, input_size/32, input_size/32, C]`.

    Returns:
        Keras model mapping RGB images `[B, input_size, input_size, 3]` in `[-1, 1]`
        to `[B, 1000]` probabilities (`include_top=True`) or `[B, S/32, S/32, C]` features
        (`include_top=False`).
    """
    input_shape = (input_size, input_size, 3)
    if model_name == "mobilenet_v1":
        return keras.applications.MobileNet(
            input_shape=input_shape, alpha=alpha, include_top=include_top, weights=weights
        )
    if model_name == "mobilenet_v2":
        return keras.applications.MobileNetV2(
            input_shape=input_shape, alpha=alpha, include_top=include_top, weights=weights
        )
    minimalistic = model_name.endswith("_minimalistic")
    if model_name.startswith("mobilenet_v3_large"):
        return keras.applications.MobileNetV3Large(
            input_shape=input_shape, alpha=alpha, minimalistic=minimalistic,
            include_top=include_top, weights=weights, include_preprocessing=False
        )
    return keras.applications.MobileNetV3Small(
        input_shape=input_shape, alpha=alpha, minimalistic=minimalistic,
        include_top=include_top, weights=weights, include_preprocessing=False
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for ImageNet evaluation.

    Returns:
        Namespace with model, alpha, input_size, source, data directories, batch_size,
        max_batches and output_dir.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=SUPPORTED_MODELS, required=True, help="MobileNet variant to evaluate")
    parser.add_argument("--alpha", type=float, default=1.0, help="Width multiplier")
    parser.add_argument("--input_size", type=int, default=224, help="Square input resolution")
    parser.add_argument("--source", choices=["tfrecord", "jpeg"], default="tfrecord", help="ImageNet val source")
    parser.add_argument("--tfrecord_dir", type=str, default="data/imagenet/tfrecord", help="TFRecord shard directory")
    parser.add_argument("--jpeg_dir", type=str, default="data/imagenet/val", help="JPEG synset folder directory")
    parser.add_argument("--batch_size", type=int, default=64, help="Evaluation batch size")
    parser.add_argument("--max_batches", type=int, default=None, help="Evaluate only the first N batches")
    parser.add_argument("--output_dir", type=Path, default=None, help="Override output directory for JSON results")
    return parser.parse_args()


def main() -> None:
    """Load a pretrained `keras.applications` MobileNet, evaluate on ImageNet val, and save JSON results."""
    args = parse_args()
    model = build_keras_mobilenet(args.model, input_size=args.input_size, alpha=args.alpha,
                                  weights="imagenet", include_top=True)
    dataset = ImageNetValDataset(
        source=args.source, tfrecord_dir=args.tfrecord_dir, jpeg_dir=args.jpeg_dir,
        image_size=args.input_size, batch_size=args.batch_size, label_offset=1,
    )
    results = evaluate_model(model, dataset, args.max_batches)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    results.update(model=f"keras_{args.model}_{args.alpha}_{args.input_size}",
                   source=args.source, weights="keras_imagenet", timestamp=timestamp)

    print(f"{results['model']} [{args.source}] top1={results['top1']:.2f}% top5={results['top5']:.2f}% "
          f"on {results['num_samples']} images ({results['images_per_second']:.0f} img/s)")
    output_dir = args.output_dir or Path("outputs") / f"keras_{args.model}_{args.alpha}_{args.input_size}"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"eval_{args.source}_{timestamp}.json"
    output_path.write_text(json.dumps(results, indent=2))
    print(f"Saved results to {output_path}")


if __name__ == "__main__":
    main()
