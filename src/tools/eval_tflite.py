"""Evaluate a TFLite MobileNet model (float32 or uint8/int8 quantized) on ImageNet validation.

Matches Google's official TFLite validation reported in `mobilenet_v1.md`:
- Input images come from `ImageNetValDataset` (`[-1, 1]` float32, slim 87.5% central crop).
- For quantized TFLite models (`uint8` / `int8`), inputs are quantized with the model's
  `(scale, zero_point)` parameters and outputs are dequantized back to float32 scores.

Run (from the project root):
    conda run -n ml_final python -m src.tools.eval_tflite \
        --model checkpoints/google/mobilenet_v1/mobilenet_v1_1.0_224_quant/mobilenet_v1_1.0_224_quant.tflite
    conda run -n ml_final python -m src.tools.eval_tflite \
        --model checkpoints/google/mobilenet_v1/mobilenet_v1_1.0_224_quant/mobilenet_v1_1.0_224_quant.tflite \
        --source jpeg --max_batches 5
"""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import time

from ai_edge_litert.interpreter import Interpreter
import numpy as np
from tqdm import tqdm

from src.data.datasets import ImageNetValDataset
from src.utils.metrics import SlimClassificationMetrics


def quantize_input_batch(images: np.ndarray, input_detail: dict) -> np.ndarray:
    """Convert float32 images in [-1, 1] to the TFLite input tensor dtype.

    Args:
        images: Preprocessed RGB batch, shape [B, S, S, 3], float32 in [-1, 1].
        input_detail: Single entry from `Interpreter.get_input_details()`.

    Returns:
        Array matching `input_detail["dtype"]`, shape [B, S, S, 3].
    """
    dtype = input_detail["dtype"]
    if dtype == np.float32:
        return images.astype(np.float32)
    scale, zero_point = input_detail["quantization"]
    quantized = np.round(images / scale + zero_point)
    dtype_info = np.iinfo(dtype)
    return np.clip(quantized, dtype_info.min, dtype_info.max).astype(dtype)


def dequantize_output_batch(raw_outputs: np.ndarray, output_detail: dict) -> np.ndarray:
    """Convert TFLite output tensor to float32 classification scores.

    Args:
        raw_outputs: Raw output batch from TFLite, shape [B, num_classes].
        output_detail: Single entry from `Interpreter.get_output_details()`.

    Returns:
        Float32 scores, shape [B, num_classes].
    """
    if output_detail["dtype"] == np.float32:
        return raw_outputs.astype(np.float32)
    scale, zero_point = output_detail["quantization"]
    return (raw_outputs.astype(np.float32) - zero_point) * scale


def evaluate_tflite_model(model_path: Path, source: str, tfrecord_dir: str, jpeg_dir: str,
                          batch_size: int, label_offset: int, max_batches: int | None,
                          num_threads: int) -> dict[str, float]:
    """Run TFLite inference over ImageNet validation and compute Top-1 / Top-5 accuracy.

    Args:
        model_path: Path to `.tflite` flatbuffer model.
        source: `"tfrecord"` or `"jpeg"`.
        tfrecord_dir: Directory containing `validation-*-of-*` TFRecords.
        jpeg_dir: Directory containing `<synset>/*.JPEG` folders.
        batch_size: Images per batch.
        label_offset: Label offset (0 for 1001-class Google models, 1 for 1000-class models).
        max_batches: Optional batch limit for quick verification.
        num_threads: CPU threads for the TFLite interpreter.

    Returns:
        Dict with `top1`, `top5`, `num_samples`, `images_per_second`, `input_size`, `input_dtype`.
    """
    interpreter = Interpreter(model_path=str(model_path), num_threads=num_threads)
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    image_size = int(input_detail["shape"][1])

    dataset = ImageNetValDataset(source=source, tfrecord_dir=tfrecord_dir, jpeg_dir=jpeg_dir,
                                 image_size=image_size, batch_size=batch_size, label_offset=label_offset)
    batches = dataset.build()
    if max_batches is not None:
        batches = batches.take(max_batches)
    total_batches = max_batches or -(-len(dataset) // batch_size)

    metrics = SlimClassificationMetrics(recall_k=5)
    start_time = time.perf_counter()
    for images, labels in tqdm(batches, total=total_batches, desc="eval_tflite"):
        quantized_batch = quantize_input_batch(images.numpy(), input_detail)     # [B, S, S, 3]
        batch_outputs = []
        for sample in quantized_batch:
            interpreter.set_tensor(input_detail["index"], sample[None, ...])     # [1, S, S, 3]
            interpreter.invoke()
            batch_outputs.append(interpreter.get_tensor(output_detail["index"])[0])  # [num_classes]
        scores = dequantize_output_batch(np.stack(batch_outputs, axis=0), output_detail)  # [B, num_classes]
        metrics.update(scores, labels.numpy())
    elapsed_seconds = time.perf_counter() - start_time

    results = metrics.compute()
    results["images_per_second"] = results["num_samples"] / elapsed_seconds
    results["input_size"] = image_size
    results["input_dtype"] = np.dtype(input_detail["dtype"]).name
    return results


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for TFLite ImageNet evaluation.

    Returns:
        Namespace with model, source, dataset dirs, batch_size, label_offset, max_batches,
        num_threads and output_dir.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="Path to .tflite model file")
    parser.add_argument("--source", choices=["tfrecord", "jpeg"], default="tfrecord", help="ImageNet val source")
    parser.add_argument("--tfrecord_dir", type=str, default="data/imagenet/tfrecord", help="TFRecord shard directory")
    parser.add_argument("--jpeg_dir", type=str, default="data/imagenet/val", help="JPEG synset folder directory")
    parser.add_argument("--batch_size", type=int, default=64, help="Evaluation batch size")
    parser.add_argument("--label_offset", type=int, default=0, help="0 for 1001-class Google models, 1 for 1000-class")
    parser.add_argument("--max_batches", type=int, default=None, help="Evaluate only the first N batches")
    parser.add_argument("--num_threads", type=int, default=os.cpu_count() or 4, help="CPU threads for TFLite")
    parser.add_argument("--output_dir", type=Path, default=None, help="Override output directory for JSON results")
    return parser.parse_args()


def main() -> None:
    """Evaluate a `.tflite` model on ImageNet validation, print summary, and save timestamped JSON."""
    args = parse_args()
    results = evaluate_tflite_model(
        model_path=args.model, source=args.source, tfrecord_dir=args.tfrecord_dir, jpeg_dir=args.jpeg_dir,
        batch_size=args.batch_size, label_offset=args.label_offset, max_batches=args.max_batches,
        num_threads=args.num_threads,
    )
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    model_name = args.model.stem
    results.update(model=model_name, source=args.source, weights=str(args.model), timestamp=timestamp)

    print(f"{model_name} ({results['input_dtype']}) [{args.source}] "
          f"top1={results['top1']:.2f}% top5={results['top5']:.2f}% "
          f"on {results['num_samples']} images ({results['images_per_second']:.0f} img/s)")
    output_dir = args.output_dir or Path("outputs") / model_name
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"eval_{args.source}_{timestamp}.json"
    output_path.write_text(json.dumps(results, indent=2))
    print(f"Saved results to {output_path}")


if __name__ == "__main__":
    main()
