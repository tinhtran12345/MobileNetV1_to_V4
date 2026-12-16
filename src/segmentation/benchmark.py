"""Measure size, compute and latency of a MobileNet + LR-ASPP segmentation model (no trained weights needed).

Run from the project root:
    conda run -n ml_final python -m src.segmentation.benchmark --config configs/seg_mobilenet_v3_large.yaml
    conda run -n ml_final python -m src.segmentation.benchmark --config configs/seg_mobilenet_v3_large.yaml --device cpu

Reports, at the config's input size (batch 1, float32):
- parameters: total, backbone (feature extractor) and LR-ASPP head;
- FLOPs from TensorFlow's graph profiler on the frozen inference graph (multiply and add counted
  separately, so MACs = FLOPs / 2; resize and other non-arithmetic ops are not counted);
- latency: median / p90 wall time of a compiled forward pass + argmax (class map [1, S, S], so only
  1 MB, not the [1, S, S, K] float logits, is copied back) after warm-up, on the GPU (if visible) and on
  the CPU (`--device auto`), or on the requested device only.

Results go to <output_dir>/benchmark.json.
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf
import tf_keras
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

from src.models.segmentation_model import build_segmentation_model
from src.segmentation.common import add_common_arguments, load_segmentation_config
from src.utils.device import configure_device


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments (config, device, path overrides, timing runs)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser)
    parser.add_argument("--warmup_runs", type=int, default=20, help="Untimed forward passes before timing")
    parser.add_argument("--timed_runs", type=int, default=100, help="Timed forward passes per device")
    return parser.parse_args()


def count_flops(model: tf_keras.Model, input_size: int) -> int:
    """Count the floating-point operations of one forward pass with TF's graph profiler.

    Args:
        model: Segmentation model taking [1, S, S, 3] images.
        input_size: Square input resolution S.

    Returns:
        Total float operations (2 per multiply-accumulate) of the frozen inference graph.
    """
    forward = tf.function(lambda images: model(images, training=False))
    concrete_forward = forward.get_concrete_function(tf.TensorSpec([1, input_size, input_size, 3], tf.float32))
    frozen_forward = convert_variables_to_constants_v2(concrete_forward)
    profile = tf.compat.v1.profiler.profile(
        graph=frozen_forward.graph,
        run_meta=tf.compat.v1.RunMetadata(),
        cmd="op",
        options=tf.compat.v1.profiler.ProfileOptionBuilder(
            tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()).with_empty_output().build(),
    )
    return int(profile.total_float_ops)


def measure_latency(model: tf_keras.Model, input_size: int, device: str, warmup_runs: int,
                    timed_runs: int) -> dict[str, float]:
    """Time batch-1 forward passes (+ argmax to the class map) of a compiled model on one device.

    Args:
        model: Segmentation model taking [1, S, S, 3] images.
        input_size: Square input resolution S.
        device: TensorFlow device string, e.g. "/GPU:0" or "/CPU:0".
        warmup_runs: Untimed passes (graph tracing, cuDNN autotuning, caches).
        timed_runs: Timed passes.

    Returns:
        {"median_ms": ..., "p90_ms": ..., "mean_ms": ...}.
    """
    with tf.device(device):
        images = tf.random.uniform([1, input_size, input_size, 3], -1.0, 1.0)   # [1, S, S, 3]
        forward = tf.function(lambda batch: tf.argmax(model(batch, training=False), axis=-1,
                                                      output_type=tf.int32))   # [1, S, S]
        for _ in range(warmup_runs):
            forward(images).numpy()                                             # .numpy() waits for the device
        run_times_ms = []
        for _ in range(timed_runs):
            start_time = time.perf_counter()
            forward(images).numpy()
            run_times_ms.append(1000.0 * (time.perf_counter() - start_time))
    return {"median_ms": float(np.median(run_times_ms)), "p90_ms": float(np.percentile(run_times_ms, 90)),
            "mean_ms": float(np.mean(run_times_ms))}


def main() -> None:
    """Benchmark one segmentation model and save the results as JSON."""
    args = parse_args()
    device_name = configure_device(args.device)
    config = load_segmentation_config(args)
    model_config = config["model"]
    input_size = model_config["input_size"]

    model = build_segmentation_model(model_config, pretrained=False)
    feature_extractor = model.get_layer(index=1)
    head = model.get_layer("lraspp_head")
    results = {
        "config": str(args.config),
        "backbone": model_config["backbone"],
        "checkpoint_dir": model_config.get("checkpoint_dir"),
        "input_size": input_size,
        "params_total": int(model.count_params()),
        "params_backbone": int(feature_extractor.count_params()),
        "params_head": int(head.count_params()),
        "flops": count_flops(model, input_size),
    }
    results["gmacs"] = results["flops"] / 2e9

    devices = ["/CPU:0"] if device_name == "CPU" else ["/GPU:0"]
    if args.device == "auto" and device_name != "CPU":
        devices.append("/CPU:0")
    for device in devices:
        device_key = "gpu" if "GPU" in device else "cpu"
        results[f"latency_{device_key}"] = measure_latency(model, input_size, device, args.warmup_runs,
                                                          args.timed_runs)
    results["gpu_name"] = (tf.config.experimental.get_device_details(tf.config.list_physical_devices("GPU")[0])
                           .get("device_name") if device_name != "CPU" else None)
    results["date"] = datetime.now().isoformat(timespec="seconds")
    print(json.dumps(results, indent=2))

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "benchmark.json").write_text(json.dumps(results, indent=2))
    print(f"Saved {output_dir / 'benchmark.json'}")


if __name__ == "__main__":
    main()
