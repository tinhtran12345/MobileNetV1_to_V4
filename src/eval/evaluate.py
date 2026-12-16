"""Evaluate a MobileNet model on the ImageNet validation set: Top-1 / Top-5 accuracy.

Follows slim's eval_image_classifier.py: inception eval preprocessing, single central crop,
slim's metrics Accuracy (argmax == label) and Recall_5 (tf.nn.in_top_k, k=5) against the slim
label minus labels_offset (see src/utils/metrics.py).
https://github.com/tensorflow/models/blob/bdd08ddf6f23b0ee43f18dc3c531b0ca3daff9cd/research/slim/eval_image_classifier.py

Run (from the project root):
    conda run -n ml_final python -m src.eval.evaluate --config configs/mobilenet_v2.yaml --weights <file>.weights.h5
    conda run -n ml_final python -m src.eval.evaluate --config configs/mobilenet_v1.yaml --source jpeg --max_batches 10

Results are printed and saved to <output_dir>/eval_<source>_<YYYY-MM-DD_HH-MM>.json.
"""

import argparse
from datetime import datetime
import json
import time
from pathlib import Path

import yaml
from tqdm import tqdm

from src.data.datasets import ImageNetValDataset
from src.models.build_model import build_model
from src.utils.checkpoint import load_model_weights
from src.utils.device import DEVICE_CHOICES, configure_device
from src.utils.metrics import SlimClassificationMetrics


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Namespace with config, weights, source, max_batches and device.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="Experiment YAML in configs/")
    parser.add_argument("--weights", type=Path, default=None,
                        help="Weights file (.weights.h5 or TF-Slim .ckpt); overrides eval.weights in the config")
    parser.add_argument("--source", choices=["tfrecord", "jpeg"], default=None,
                        help="Dataset source; overrides data.source in the config")
    parser.add_argument("--max_batches", type=int, default=None, help="Evaluate only the first N batches (quick check)")
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto",
                        help="auto: GPU if available; gpu: require a GPU; cpu: hide all GPUs")
    return parser.parse_args()


def evaluate_model(model, dataset: ImageNetValDataset, max_batches: int | None) -> dict[str, float]:
    """Run the model over the dataset and accumulate Top-1 / Top-5 accuracy.

    Args:
        model: Keras model mapping images [B, S, S, 3] in [-1, 1] to logits [B, num_classes].
        dataset: ImageNet validation dataset.
        max_batches: Stop after this many batches; None evaluates all 50,000 images.

    Returns:
        Dict with top1, top5 (percent), num_samples and images_per_second.
    """
    batches = dataset.build()
    if max_batches is not None:
        batches = batches.take(max_batches)
    total_batches = max_batches or -(-len(dataset) // dataset.batch_size)

    metrics = SlimClassificationMetrics(recall_k=5)
    start_time = time.perf_counter()
    for images, labels in tqdm(batches, total=total_batches, desc="eval"):
        logits = model(images, training=False)                                   # [B, num_classes]
        metrics.update(logits.numpy(), labels.numpy())
    elapsed_seconds = time.perf_counter() - start_time

    results = metrics.compute()
    results["images_per_second"] = results["num_samples"] / elapsed_seconds
    return results


def main() -> None:
    """Build the model and dataset from the config, evaluate, print and save the results."""
    args = parse_args()
    device_name = configure_device(args.device)
    print(f"Running on {device_name}")
    config = yaml.safe_load(args.config.read_text())
    data_config = config["data"]
    source = args.source or data_config["source"]
    weights_path = args.weights or config["eval"]["weights"]

    model = build_model(config["model"])
    if weights_path:
        load_model_weights(model, weights_path)

    dataset = ImageNetValDataset(source=source, tfrecord_dir=data_config["tfrecord_dir"],
                                 jpeg_dir=data_config["jpeg_dir"], image_size=config["model"]["input_size"],
                                 batch_size=data_config["batch_size"], label_offset=data_config["label_offset"])
    results = evaluate_model(model, dataset, args.max_batches)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    results.update(model=model.name, source=source, weights=str(weights_path), device=device_name,
                   timestamp=timestamp)

    print(f"{model.name} [{source}] top1={results['top1']:.2f}% top5={results['top5']:.2f}% "
          f"on {results['num_samples']} images ({results['images_per_second']:.0f} img/s)")
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"eval_{source}_{timestamp}.json"
    output_path.write_text(json.dumps(results, indent=2))
    print(f"Saved results to {output_path}")


if __name__ == "__main__":
    main()
