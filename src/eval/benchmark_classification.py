"""Measure parameter count, FLOPs/GMACs, and single-image GPU/CPU latency of MobileNet V1-V4 classifiers.

Supports every ImageNet classification model in the project (no pretrained weight download needed):
- `keras.applications` MobileNet V1 / V2 / V3 (`--model`, `--alpha`, `--input_size`);
- TF Model Garden MobileNetV4 from a converted timm config (`--converted_dir`) or direct ID (`--model_id`).

Run from the project root:
    conda run -n ml_final python -m src.eval.benchmark_classification --model mobilenet_v2 --alpha 1.0 --input_size 224
    conda run -n ml_final python -m src.eval.benchmark_classification \
        --converted_dir checkpoints/garden/mobilenet_v4/mobilenetv4_conv_small.e2400_r224_in1k
    conda run -n ml_final python -m src.eval.benchmark_classification --model_id MobileNetV4ConvMedium --device cpu

Reports at batch size 1 (`float32`, input `[1, S, S, 3]` in `[-1, 1]`):
- `params_total`: total model parameters;
- `flops` and `gmacs`: frozen inference graph float operations (`MACs = FLOPs / 2`);
- `latency_gpu` / `latency_cpu`: `median_ms`, `p90_ms`, `mean_ms` of compiled `@tf.function` forward passes.

Results are saved to `outputs/<model_run_name>/benchmark.json` alongside `eval_*.json`.
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import tensorflow as tf
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

from src.models.garden_mobilenet_v4 import (
    INPUT_NORMALIZATIONS,
    MNV4_CONFIGS,
    SUPPORTED_MODEL_IDS,
    build_garden_mobilenet_v4,
)
from src.models.keras_mobilenet import SUPPORTED_MODELS, build_keras_mobilenet
from src.utils.device import DEVICE_CHOICES, configure_device


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for MobileNet V1-V4 classification benchmarking.

    Returns:
        Namespace with model selector (`model` | `converted_dir` | `model_id`), resolution/width flags,
        device, warmup/timed iteration counts, and optional output directory override.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    model_group = parser.add_mutually_exclusive_group(required=True)
    model_group.add_argument("--model", choices=SUPPORTED_MODELS, default=None,
                             help="keras.applications MobileNet V1/V2/V3 variant")
    model_group.add_argument("--converted_dir", type=Path, default=None,
                             help="Converted MobileNetV4 directory containing config.json")
    model_group.add_argument("--model_id", choices=SUPPORTED_MODEL_IDS, default=None,
                             help="Model Garden MobileNetV4 architecture ID")

    parser.add_argument("--alpha", type=float, default=1.0, help="Width multiplier for --model (V1/V2/V3)")
    parser.add_argument("--input_size", type=int, default=None,
                        help="Square input resolution S (default: 224 for V1-V3, config size for V4)")
    parser.add_argument("--num_classes", type=int, default=1000,
                        help="Number of output classes when using --model_id (default: 1000)")
    parser.add_argument("--input_normalization", choices=INPUT_NORMALIZATIONS, default="imagenet_mean_std",
                        help="Input normalization mode when using --model_id")
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto",
                        help="auto: benchmark GPU (if visible) and CPU; gpu: GPU only; cpu: CPU only")
    parser.add_argument("--warmup_runs", type=int, default=20, help="Untimed warmup passes before timing")
    parser.add_argument("--timed_runs", type=int, default=100, help="Timed forward passes per device")
    parser.add_argument("--output_dir", type=Path, default=None,
                        help="Override output folder (default: outputs/<model_run_name>)")
    return parser.parse_args()


def resolve_classifier_spec(args: argparse.Namespace) -> dict[str, Any]:
    """Resolve model family, architecture settings, input resolution, and canonical run name.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Specification dict consumed by `build_classifier_model`.
    """
    if args.model:
        input_size = args.input_size or 224
        return {
            "backend": "keras_applications",
            "architecture": args.model,
            "alpha": args.alpha,
            "input_size": input_size,
            "num_classes": 1000,
            "run_name": f"keras_{args.model}_{args.alpha}_{input_size}",
        }
    if args.converted_dir:
        converted_config = json.loads((args.converted_dir / "config.json").read_text())
        input_size = args.input_size or converted_config["input_size"]
        return {
            "backend": "garden_mobilenet_v4",
            "architecture": converted_config["timm_name"],
            "model_id": converted_config["model_id"],
            "filter_size_scale": converted_config["filter_size_scale"],
            "num_classes": converted_config["num_classes"],
            "norm_epsilon": converted_config["norm_epsilon"],
            "symmetric_padding": converted_config["symmetric_padding"],
            "input_normalization": converted_config["input_normalization"],
            "input_size": input_size,
            "run_name": f"garden_{converted_config['timm_name']}_{input_size}",
        }
    input_size = args.input_size or MNV4_CONFIGS[args.model_id]["input_size"]
    return {
        "backend": "garden_mobilenet_v4",
        "architecture": args.model_id,
        "model_id": args.model_id,
        "filter_size_scale": 1.0,
        "num_classes": args.num_classes,
        "norm_epsilon": None,
        "symmetric_padding": False,
        "input_normalization": args.input_normalization,
        "input_size": input_size,
        "run_name": f"garden_{args.model_id}_{input_size}",
    }


def build_classifier_model(spec: dict[str, Any]) -> Any:
    """Instantiate a randomly initialized MobileNet V1-V4 classifier matching `spec`.

    Args:
        spec: Classifier specification from `resolve_classifier_spec`.

    Returns:
        Built classifier (`keras.Model` for V1-V3 or `GardenMobileNetV4` for V4) mapping
        `[B, S, S, 3]` float32 images in `[-1, 1]` to `[B, num_classes]` scores.
    """
    if spec["backend"] == "keras_applications":
        return build_keras_mobilenet(
            spec["architecture"],
            input_size=spec["input_size"],
            alpha=spec["alpha"],
            weights=None,
            include_top=True,
        )
    return build_garden_mobilenet_v4(
        spec["model_id"],
        input_size=spec["input_size"],
        num_classes=spec["num_classes"],
        filter_size_scale=spec["filter_size_scale"],
        input_normalization=spec["input_normalization"],
        norm_epsilon=spec["norm_epsilon"],
        symmetric_padding=spec["symmetric_padding"],
    )


def count_inference_flops(model: Any, input_size: int) -> int:
    """Count total floating-point operations of one batch-1 forward pass on the frozen inference graph.

    Args:
        model: Built MobileNet V1-V4 classifier taking `[1, S, S, 3]` float32 inputs.
        input_size: Square input resolution S.

    Returns:
        Total float operations (multiply and add counted separately; `MACs = FLOPs / 2`).
    """
    forward = tf.function(lambda images: model(images, training=False))
    concrete_forward = forward.get_concrete_function(
        tf.TensorSpec([1, input_size, input_size, 3], tf.float32)               # [1, S, S, 3]
    )
    frozen_forward = convert_variables_to_constants_v2(concrete_forward)
    profile = tf.compat.v1.profiler.profile(
        graph=frozen_forward.graph,
        run_meta=tf.compat.v1.RunMetadata(),
        cmd="op",
        options=tf.compat.v1.profiler.ProfileOptionBuilder(
            tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
        ).with_empty_output().build(),
    )
    return int(profile.total_float_ops)


def measure_single_image_latency(model: Any, input_size: int, device: str, warmup_runs: int,
                                 timed_runs: int) -> dict[str, float]:
    """Measure batch-1 inference latency (ms) of a compiled classifier on `device`.

    Args:
        model: Built MobileNet V1-V4 classifier taking `[1, S, S, 3]` float32 inputs in `[-1, 1]`.
        input_size: Square input resolution S.
        device: TensorFlow device string (`"/GPU:0"` or `"/CPU:0"`).
        warmup_runs: Number of untimed warmup passes for graph tracing and kernel autotuning.
        timed_runs: Number of timed forward passes.

    Returns:
        Dict with `median_ms`, `p90_ms`, and `mean_ms`.
    """
    with tf.device(device):
        images = tf.random.uniform([1, input_size, input_size, 3], -1.0, 1.0)   # [1, S, S, 3] in [-1, 1]
        forward = tf.function(lambda batch: model(batch, training=False))       # [1, num_classes]
        for _ in range(warmup_runs):
            forward(images).numpy()                                             # synchronize device execution
        run_times_ms: list[float] = []
        for _ in range(timed_runs):
            start_time = time.perf_counter()
            forward(images).numpy()
            run_times_ms.append(1000.0 * (time.perf_counter() - start_time))
    return {
        "median_ms": float(np.median(run_times_ms)),
        "p90_ms": float(np.percentile(run_times_ms, 90)),
        "mean_ms": float(np.mean(run_times_ms)),
    }


def main() -> None:
    """Benchmark one MobileNet V1-V4 classifier and save `benchmark.json` in its output folder."""
    args = parse_args()
    device_name = configure_device(args.device)
    spec = resolve_classifier_spec(args)
    input_size = spec["input_size"]

    model = build_classifier_model(spec)
    flops = count_inference_flops(model, input_size)
    results: dict[str, Any] = {
        "model": spec["run_name"],
        "backend": spec["backend"],
        "architecture": spec["architecture"],
        "alpha": spec.get("alpha", spec.get("filter_size_scale", 1.0)),
        "input_size": input_size,
        "num_classes": spec["num_classes"],
        "params_total": int(model.count_params()),
        "flops": flops,
        "gmacs": flops / 2e9,
    }

    devices = ["/CPU:0"] if device_name == "CPU" else ["/GPU:0"]
    if args.device == "auto" and device_name != "CPU":
        devices.append("/CPU:0")
    for device in devices:
        device_key = "gpu" if "GPU" in device else "cpu"
        results[f"latency_{device_key}"] = measure_single_image_latency(
            model, input_size, device, args.warmup_runs, args.timed_runs
        )

    results["gpu_name"] = (
        tf.config.experimental.get_device_details(tf.config.list_physical_devices("GPU")[0]).get("device_name")
        if device_name != "CPU" else None
    )
    results["date"] = datetime.now().isoformat(timespec="seconds")

    gpu_ms = results.get("latency_gpu", {}).get("median_ms")
    cpu_ms = results.get("latency_cpu", {}).get("median_ms")
    gpu_str = f"{gpu_ms:.2f} ms" if gpu_ms else "n/a"
    cpu_str = f"{cpu_ms:.2f} ms" if cpu_ms else "n/a"
    print(f"{spec['run_name']}: params={results['params_total'] / 1e6:.2f}M, "
          f"GMACs={results['gmacs']:.3f}, GPU={gpu_str}, CPU={cpu_str}")

    output_dir = args.output_dir or Path("outputs") / spec["run_name"]
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "benchmark.json"
    output_path.write_text(json.dumps(results, indent=2))
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
