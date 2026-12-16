"""Evaluate pretrained `keras.applications` MobileNet V1 / V2 / V3 on the ImageNet validation set.

The models come from `src/models/keras_mobilenet.py` (1000 classes, inputs in `[-1, 1]`), so the
dataset uses `label_offset=1`. Top-1 / Top-5 are computed by `evaluate_model` in `src/eval/evaluate.py`.

Run ImageNet validation from the project root:
    conda run -n ml_final python -m src.eval.evaluate_keras_mobilenet --model mobilenet_v2 --alpha 1.0 --input_size 224
    conda run -n ml_final python -m src.eval.evaluate_keras_mobilenet --model mobilenet_v3_large --max_batches 10
    conda run -n ml_final python -m src.eval.evaluate_keras_mobilenet --model mobilenet_v1 --device cpu --max_batches 2

Results are printed and saved to outputs/keras_<model>_<alpha>_<input_size>/eval_<source>_<YYYY-MM-DD_HH-MM>.json.
"""

import argparse
from datetime import datetime
import json
from pathlib import Path

from src.data.datasets import ImageNetValDataset
from src.eval.evaluate import evaluate_model
from src.models.keras_mobilenet import SUPPORTED_MODELS, build_keras_mobilenet
from src.utils.device import DEVICE_CHOICES, configure_device


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for ImageNet evaluation.

    Returns:
        Namespace with model, alpha, input_size, source, data directories, batch_size,
        max_batches, device and output_dir.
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
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto",
                        help="auto: GPU if available; gpu: require a GPU; cpu: hide all GPUs")
    parser.add_argument("--output_dir", type=Path, default=None, help="Override output directory for JSON results")
    return parser.parse_args()


def main() -> None:
    """Load a pretrained `keras.applications` MobileNet, evaluate on ImageNet val, and save JSON results."""
    args = parse_args()
    device_name = configure_device(args.device)
    print(f"Running on {device_name}")
    model = build_keras_mobilenet(args.model, input_size=args.input_size, alpha=args.alpha,
                                  weights="imagenet", include_top=True)
    dataset = ImageNetValDataset(
        source=args.source, tfrecord_dir=args.tfrecord_dir, jpeg_dir=args.jpeg_dir,
        image_size=args.input_size, batch_size=args.batch_size, label_offset=1,
    )
    results = evaluate_model(model, dataset, args.max_batches)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    results.update(model=f"keras_{args.model}_{args.alpha}_{args.input_size}",
                   source=args.source, weights="keras_imagenet", device=device_name, timestamp=timestamp)

    print(f"{results['model']} [{args.source}] top1={results['top1']:.2f}% top5={results['top5']:.2f}% "
          f"on {results['num_samples']} images ({results['images_per_second']:.0f} img/s)")
    output_dir = args.output_dir or Path("outputs") / f"keras_{args.model}_{args.alpha}_{args.input_size}"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"eval_{args.source}_{timestamp}.json"
    output_path.write_text(json.dumps(results, indent=2))
    print(f"Saved results to {output_path}")


if __name__ == "__main__":
    main()
