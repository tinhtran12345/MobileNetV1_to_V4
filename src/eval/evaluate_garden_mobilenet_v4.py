"""Evaluate Model Garden (`tf-models-official`) MobileNetV4 on the ImageNet validation set: Top-1 / Top-5.

The model comes from `src/models/garden_mobilenet_v4.py`. Two ways to choose it:
- `--converted_dir checkpoints/garden/mobilenet_v4/<timm_name>`: timm ImageNet weights converted by
  `src/tools/convert_timm_mobilenet_v4.py`. Its `config.json` sets the model (1000 classes -> `label_offset=1`,
  BN epsilon 1e-5, symmetric padding) and timm's eval preprocessing (input size, crop_pct, bicubic resize).
- `--model_id MobileNetV4ConvSmall [--weights <Model Garden ckpt or .h5>]`: Model Garden's own build
  (1001 classes -> `label_offset=0`, slim preprocessing). Google publishes no such weights, so without
  `--weights` the model is randomly initialized (about 0.1% top-1).

Images are decoded and preprocessed into `[-1, 1]` ("timm" or "slim" eval crop, `src/data/preprocessing.py`);
`--input_normalization imagenet_mean_std` converts them to the mean / std normalization inside the model.
Top-1 / Top-5 are computed by `evaluate_model` in `src/eval/evaluate.py`.

Run from the project root:
    conda run -n ml_final python -m src.eval.evaluate_garden_mobilenet_v4 --converted_dir checkpoints/garden/mobilenet_v4/mobilenetv4_conv_small.e2400_r224_in1k
    conda run -n ml_final python -m src.eval.evaluate_garden_mobilenet_v4 --model_id MobileNetV4ConvMedium --max_batches 10

Results are printed and saved to outputs/<model name>/eval_<source>_<YYYY-MM-DD_HH-MM>.json.
"""

import argparse
from datetime import datetime
import json
from pathlib import Path

from src.data.datasets import ImageNetValDataset
from src.eval.evaluate import evaluate_model
from src.models.garden_mobilenet_v4 import (
    INPUT_NORMALIZATIONS,
    MNV4_CONFIGS,
    SUPPORTED_MODEL_IDS,
    build_garden_mobilenet_v4,
    load_garden_weights,
)
from src.utils.device import DEVICE_CHOICES, configure_device


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for ImageNet evaluation.

    Returns:
        Namespace with converted_dir / model_id, weights, input_size, num_classes, input_normalization,
        preprocessing, crop_pct, source, data directories, batch_size, max_batches, device and output_dir.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    model_group = parser.add_mutually_exclusive_group(required=True)
    model_group.add_argument("--converted_dir", type=Path, default=None,
                             help="Folder from convert_timm_mobilenet_v4 (config.json + model.weights.h5)")
    model_group.add_argument("--model_id", choices=SUPPORTED_MODEL_IDS, default=None,
                             help="Model Garden MobileNetV4 variant (random init unless --weights)")
    parser.add_argument("--weights", type=Path, default=None,
                        help="With --model_id: Model Garden checkpoint dir / prefix, or a tf_keras .h5 weights file")
    parser.add_argument("--input_size", type=int, default=None,
                        help="Square input resolution (default: converted config, else Model Garden training size)")
    parser.add_argument("--num_classes", type=int, default=1001,
                        help="With --model_id: 1001 (with background, label_offset=0) or 1000 (label_offset=1)")
    parser.add_argument("--input_normalization", choices=INPUT_NORMALIZATIONS, default="imagenet_mean_std",
                        help="With --model_id: imagenet_mean_std (Model Garden-trained) or none ([-1, 1]-trained)")
    parser.add_argument("--preprocessing", choices=["timm", "slim"], default=None,
                        help="Eval crop (default: timm for --converted_dir, slim for --model_id)")
    parser.add_argument("--crop_pct", type=float, default=None,
                        help="timm crop fraction (default: converted config's crop_pct, else 0.875)")
    parser.add_argument("--source", choices=["tfrecord", "jpeg"], default="tfrecord", help="ImageNet val source")
    parser.add_argument("--tfrecord_dir", type=str, default="data/imagenet/tfrecord", help="TFRecord shard directory")
    parser.add_argument("--jpeg_dir", type=str, default="data/imagenet/val", help="JPEG synset folder directory")
    parser.add_argument("--batch_size", type=int, default=64, help="Evaluation batch size")
    parser.add_argument("--max_batches", type=int, default=None, help="Evaluate only the first N batches")
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto",
                        help="auto: GPU if available; gpu: require a GPU; cpu: hide all GPUs")
    parser.add_argument("--output_dir", type=Path, default=None, help="Override output directory for JSON results")
    return parser.parse_args()


def resolve_model_settings(args: argparse.Namespace) -> dict:
    """Collect the model and preprocessing settings from a converted config or from the CLI.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Dict with model_id, filter_size_scale, num_classes, norm_epsilon, symmetric_padding,
        input_normalization, input_size, preprocessing, crop_pct, interpolation, weights and name.
    """
    if args.converted_dir:
        converted_config = json.loads((args.converted_dir / "config.json").read_text())
        input_size = args.input_size or converted_config["input_size"]
        return {
            "model_id": converted_config["model_id"],
            "filter_size_scale": converted_config["filter_size_scale"],
            "num_classes": converted_config["num_classes"],
            "norm_epsilon": converted_config["norm_epsilon"],
            "symmetric_padding": converted_config["symmetric_padding"],
            "input_normalization": converted_config["input_normalization"],
            "input_size": input_size,
            "preprocessing": args.preprocessing or "timm",
            "crop_pct": args.crop_pct or converted_config["crop_pct"],
            "interpolation": converted_config["interpolation"],
            "weights": args.converted_dir / "model.weights.h5",
            "name": f"garden_{converted_config['timm_name']}_{input_size}",
        }
    input_size = args.input_size or MNV4_CONFIGS[args.model_id]["input_size"]
    return {
        "model_id": args.model_id,
        "filter_size_scale": 1.0,
        "num_classes": args.num_classes,
        "norm_epsilon": None,
        "symmetric_padding": False,
        "input_normalization": args.input_normalization,
        "input_size": input_size,
        "preprocessing": args.preprocessing or "slim",
        "crop_pct": args.crop_pct or 0.875,
        "interpolation": "bicubic",
        "weights": args.weights,
        "name": f"garden_{args.model_id}_{input_size}",
    }


def main() -> None:
    """Build a Model Garden MobileNetV4, load its weights, evaluate on ImageNet val, and save JSON results."""
    args = parse_args()
    device_name = configure_device(args.device)
    print(f"Running on {device_name}")
    settings = resolve_model_settings(args)
    model = build_garden_mobilenet_v4(
        settings["model_id"], input_size=settings["input_size"], num_classes=settings["num_classes"],
        filter_size_scale=settings["filter_size_scale"], input_normalization=settings["input_normalization"],
        norm_epsilon=settings["norm_epsilon"], symmetric_padding=settings["symmetric_padding"],
    )
    if settings["weights"]:
        load_garden_weights(model, settings["weights"])

    label_offset = 0 if settings["num_classes"] == 1001 else 1
    dataset = ImageNetValDataset(
        source=args.source, tfrecord_dir=args.tfrecord_dir, jpeg_dir=args.jpeg_dir,
        image_size=settings["input_size"], batch_size=args.batch_size, label_offset=label_offset,
        preprocessing=settings["preprocessing"], crop_pct=settings["crop_pct"],
        interpolation=settings["interpolation"],
    )
    results = evaluate_model(model, dataset, args.max_batches)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    results.update(model=settings["name"], source=args.source, weights=str(settings["weights"]),
                   input_size=settings["input_size"], preprocessing=settings["preprocessing"],
                   crop_pct=settings["crop_pct"], input_normalization=settings["input_normalization"],
                   num_params=model.count_params(), device=device_name, timestamp=timestamp)

    print(f"{settings['name']} [{args.source}, {settings['preprocessing']}] top1={results['top1']:.2f}% "
          f"top5={results['top5']:.2f}% on {results['num_samples']} images ({results['images_per_second']:.0f} img/s)")
    output_dir = args.output_dir or Path("outputs") / settings["name"]
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"eval_{args.source}_{timestamp}.json"
    output_path.write_text(json.dumps(results, indent=2))
    print(f"Saved results to {output_path}")


if __name__ == "__main__":
    main()
