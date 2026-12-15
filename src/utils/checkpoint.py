"""Checkpoint loading utilities for Keras 3 MobileNet models and Google TF-Slim checkpoints."""

from pathlib import Path
from typing import Any

import keras
import numpy as np
import tensorflow as tf

SLIM_BN_SLOTS = ("gamma", "beta", "moving_mean", "moving_variance")


def read_slim_tensor(reader: Any, tensor_name: str, use_ema: bool) -> np.ndarray:
    """Read one tensor from a TF-Slim checkpoint, preferring EMA weights when available.

    Args:
        reader: Open TF1 CheckpointReader.
        tensor_name: Base slim variable name (e.g. `"MobilenetV1/Conv2d_0/weights"`).
        use_ema: When True, load `<tensor_name>/ExponentialMovingAverage` if present.

    Returns:
        NumPy array of the requested tensor.
    """
    ema_name = f"{tensor_name}/ExponentialMovingAverage"
    if use_ema and reader.has_tensor(ema_name):
        return reader.get_tensor(ema_name)
    return reader.get_tensor(tensor_name)


def map_mobilenet_v1_layer_scope(layer_name: str) -> str:
    """Map a Keras MobileNetV1 layer name back to its Google TF-Slim variable scope.

    Args:
        layer_name: Keras layer name from `src/models/mobilenet_v1.py`, e.g.
            `"Conv2d_0"`, `"Conv2d_1_depthwise_BatchNorm"`, or `"Logits_Conv2d_1c_1x1"`.

    Returns:
        TF-Slim variable scope prefix, e.g. `"MobilenetV1/Conv2d_1_depthwise/BatchNorm"`.
    """
    if layer_name == "Logits_Conv2d_1c_1x1":
        return "MobilenetV1/Logits/Conv2d_1c_1x1"
    if layer_name.endswith("_BatchNorm"):
        base_name = layer_name[: -len("_BatchNorm")]
        return f"MobilenetV1/{base_name}/BatchNorm"
    return f"MobilenetV1/{layer_name}"


def load_mobilenet_v1_slim_ckpt(model: keras.Model, ckpt_path: Path | str, use_ema: bool = True) -> None:
    """Load Google's original TF-Slim MobileNetV1 `.ckpt` weights into a Keras 3 `build_mobilenet_v1` model.

    Args:
        model: Keras 3 MobileNetV1 model created by `src.models.mobilenet_v1.build_mobilenet_v1`.
        ckpt_path: Checkpoint prefix path (e.g. `.../mobilenet_v1_1.0_224.ckpt`).
        use_ema: Prefer `/ExponentialMovingAverage` weights (used by Google's official eval).
    """
    reader = tf.train.load_checkpoint(str(ckpt_path))
    for layer in model.layers:
        if not layer.weights:
            continue
        scope = map_mobilenet_v1_layer_scope(layer.name)
        if layer.name.endswith("_BatchNorm"):
            values = [read_slim_tensor(reader, f"{scope}/{slot}", use_ema) for slot in SLIM_BN_SLOTS]
        elif layer.name.endswith("_depthwise"):
            values = [read_slim_tensor(reader, f"{scope}/depthwise_weights", use_ema)]
        elif layer.name == "Logits_Conv2d_1c_1x1":
            values = [
                read_slim_tensor(reader, f"{scope}/weights", use_ema),
                read_slim_tensor(reader, f"{scope}/biases", use_ema),
            ]
        else:
            values = [read_slim_tensor(reader, f"{scope}/weights", use_ema)]
        layer.set_weights(values)


def load_model_weights(model: keras.Model, weights_path: Path | str) -> None:
    """Load either a Keras `.weights.h5` file or a Google TF-Slim `.ckpt` into `model`.

    Args:
        model: Keras 3 model built by `src.models.build_model`.
        weights_path: Path to `.weights.h5` or TF-Slim `.ckpt` prefix.
    """
    path = Path(weights_path)
    if path.suffix == ".ckpt" or Path(f"{path}.index").exists():
        load_mobilenet_v1_slim_ckpt(model, path)
    else:
        model.load_weights(path)
