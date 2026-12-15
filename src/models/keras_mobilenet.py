"""Pretrained MobileNet V1 / V2 / V3 models directly from `keras.applications` (ImageNet weights).

Provides a single factory for both:
- ImageNet evaluation (`include_top=True`, 1000 classes -> use `label_offset=1` in `ImageNetValDataset`).
- Detection / Segmentation backbones (`include_top=False`, feature map `[B, H/32, W/32, C]`).

All models expect inputs in `[-1, 1]` (for V3, `include_preprocessing=False` disables Keras's
internal `[0, 255] -> [-1, 1]` Rescaling layer so inputs match `src/data/preprocessing.py`).

ImageNet evaluation of these models lives in `src/eval/evaluate_keras_mobilenet.py`.
"""

import keras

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
