"""Config loading and command-line overrides shared by the segmentation train / evaluate / benchmark scripts."""

import argparse
from pathlib import Path

import yaml

from src.utils.device import DEVICE_CHOICES


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the arguments every segmentation script accepts (config, device, path overrides).

    Args:
        parser: Parser of the calling script; modified in place.
    """
    parser.add_argument("--config", type=Path, required=True, help="configs/seg_<backbone>.yaml")
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto", help="auto | gpu | cpu")
    parser.add_argument("--data_root", type=Path, default=None,
                        help="PASCAL VOC root from download_pascal_voc.py (overrides data.voc_dir)")
    parser.add_argument("--checkpoint_dir", type=Path, default=None,
                        help="Converted MobileNetV4 folder (overrides model.checkpoint_dir, V4 only)")
    parser.add_argument("--output_dir", type=Path, default=None, help="Run folder (overrides output_dir)")


def load_segmentation_config(args: argparse.Namespace) -> dict:
    """Read the YAML config and apply the command-line path overrides.

    Args:
        args: Parsed arguments from a parser set up with `add_common_arguments`.

    Returns:
        Config dict with sections `model`, `data`, `train`, `eval` and key `output_dir`; paths are strings.
    """
    config = yaml.safe_load(args.config.read_text())
    if args.data_root:
        config["data"]["voc_dir"] = str(args.data_root)
    if args.checkpoint_dir:
        config["model"]["checkpoint_dir"] = str(args.checkpoint_dir)
    if args.output_dir:
        config["output_dir"] = str(args.output_dir)
    return config
