"""MobileNetV4 (Qin et al., 2024) built from TF Model Garden (`tf-models-official`).

Uses Google's official implementation `official.vision.modeling.backbones.mobilenet.MobileNet`
(block specs `MobileNetV4*`) plus `official.vision.modeling.classification_model.ClassificationModel`
(global average pool -> dropout -> dense logits), exactly as Model Garden's ImageNet experiments build it.

Notes:
- Model Garden code is Keras 2 (`tf_keras`), not Keras 3: these models cannot be mixed into a Keras 3
  `keras.Model`, but they are called the same way (`model(images, training=False)`).
- Google publishes no ImageNet weights for these models; without a checkpoint the model is randomly
  initialized. `load_garden_weights` restores a Model Garden training checkpoint (tf.train.Checkpoint
  with key `model`, as written by `official/vision/train.py`) or a `tf_keras` `.h5` / `.weights.h5` file.
- Model Garden's ImageNet pipeline normalizes RGB in [0, 255] with ImageNet mean / std, while this
  project's pipeline (`src/data/preprocessing.py`) outputs [-1, 1]. `GardenMobileNetV4` takes [-1, 1]
  inputs and converts them when `input_normalization="imagenet_mean_std"` (for Model Garden-trained
  checkpoints); use `"none"` for models trained on the project's [-1, 1] inputs.
- timm's MobileNetV4 ImageNet weights (PyTorch) can be converted to this model with
  `src/tools/convert_timm_mobilenet_v4.py`. timm uses BN epsilon 1e-5 and PyTorch-style symmetric zero
  padding in strided convs (Model Garden uses TF "same" padding, which pads 0 before / 1 after for a
  3x3 stride-2 conv), so converted weights are built with `norm_epsilon=1e-5, symmetric_padding=True`.

ImageNet evaluation of these models lives in `src/eval/evaluate_garden_mobilenet_v4.py`.
"""

from pathlib import Path

import tensorflow as tf
import tf_keras
from official.vision.modeling import classification_model
from official.vision.modeling.backbones import mobilenet
from official.vision.ops import preprocess_ops

# Per-model ImageNet settings from Model Garden's experiment configs
# official/vision/configs/experiments/image_classification/imagenet_mobilenetv4_*_tpu.yaml
# (input_size = training resolution; BN epsilon / momentum and head dropout as trained;
# top1 = accuracy reported in the config header).
MNV4_CONFIGS = {
    "MobileNetV4ConvSmall":     {"input_size": 224, "norm_epsilon": 1e-6, "norm_momentum": 0.95,  "dropout_rate": 0.3, "top1": 73.8},
    "MobileNetV4ConvMedium":    {"input_size": 256, "norm_epsilon": 1e-3, "norm_momentum": 0.997, "dropout_rate": 0.2, "top1": 79.9},
    "MobileNetV4ConvLarge":     {"input_size": 384, "norm_epsilon": 1e-3, "norm_momentum": 0.997, "dropout_rate": 0.2, "top1": 82.92},
    "MobileNetV4HybridMedium":  {"input_size": 256, "norm_epsilon": 1e-3, "norm_momentum": 0.997, "dropout_rate": 0.2, "top1": 80.7},
    "MobileNetV4HybridLarge":   {"input_size": 384, "norm_epsilon": 1e-3, "norm_momentum": 0.997, "dropout_rate": 0.2, "top1": 83.7},
    "MobileNetV4ConvMediumSeg": {"input_size": 256, "norm_epsilon": 1e-3, "norm_momentum": 0.997, "dropout_rate": 0.2, "top1": 77.15},
}
SUPPORTED_MODEL_IDS = tuple(MNV4_CONFIGS)
INPUT_NORMALIZATIONS = ("imagenet_mean_std", "none")


def build_mnv4_backbone(model_id: str, input_size: int | None = None, filter_size_scale: float = 1.0,
                        norm_epsilon: float | None = None, symmetric_padding: bool = False,
                        output_stride: int | None = None) -> tf_keras.Model:
    """Build a Model Garden MobileNetV4 backbone (no classifier head).

    Args:
        model_id: One of `SUPPORTED_MODEL_IDS`, e.g. `"MobileNetV4ConvMedium"`.
        input_size: Square input resolution; None uses the model's ImageNet training resolution.
        filter_size_scale: Width multiplier applied to every block's filters.
        norm_epsilon: Batch-norm epsilon of every layer; None uses the Model Garden config value
            (`MNV4_CONFIGS[model_id]["norm_epsilon"]`), 1e-5 matches timm weights. Model Garden does not
            pass the epsilon to the key / value norms of its KV-downsampling attention layers, so a given
            value is also written to every batch-norm layer after construction.
        symmetric_padding: True applies `apply_symmetric_padding` (needed for timm-converted weights).
        output_stride: None (= 32) or 8 / 16: later strided blocks use stride 1 and atrous (dilated)
            convolutions instead, keeping feature maps at S / output_stride (for segmentation).
            Variables are unchanged, so ImageNet weights still load.

    Returns:
        `tf_keras` model mapping images `[B, S, S, 3]` to a dict of feature maps keyed by level:
        `"2"`..`"5"` are strides 4..32 (e.g. `endpoints["5"]` is `[B, S/32, S/32, C]`, C = 128 for ConvSmall),
        `"6"` is the globally pooled 1280-d head feature `[B, 1, 1, 1280]` used by the classifier.
    """
    model_config = MNV4_CONFIGS[model_id]
    input_size = input_size or model_config["input_size"]
    input_specs = tf_keras.layers.InputSpec(shape=[None, input_size, input_size, 3])
    backbone = mobilenet.MobileNet(
        model_id=model_id,
        filter_size_scale=filter_size_scale,
        input_specs=input_specs,
        norm_momentum=model_config["norm_momentum"],
        norm_epsilon=norm_epsilon or model_config["norm_epsilon"],
        output_stride=output_stride,
    )
    if norm_epsilon:
        for layer in backbone.submodules:
            if isinstance(layer, tf_keras.layers.BatchNormalization):
                layer.epsilon = norm_epsilon
    if symmetric_padding:
        apply_symmetric_padding(backbone)
    return backbone


def apply_symmetric_padding(model: tf_keras.Model) -> int:
    """Switch every strided "same"-padded conv of a model to PyTorch-style symmetric zero padding.

    timm pads a stride-s, kernel-k conv by `((s - 1) + dilation * (k - 1)) // 2` pixels on every side
    (1 for a 3x3 stride-2 conv), while TF "same" padding puts the extra pixel only after the image
    (0 before, 1 after), which shifts every strided conv's sampling grid by one pixel. The output size
    is unchanged (`ceil(H / s)`), so the patch keeps the model graph and its variables as they are.

    Args:
        model: Built `tf_keras` model; its `Conv2D` / `DepthwiseConv2D` layers are patched in place.

    Returns:
        Number of patched conv layers.
    """
    num_patched = 0
    for layer in model.submodules:
        is_conv = isinstance(layer, (tf_keras.layers.Conv2D, tf_keras.layers.DepthwiseConv2D))
        if not (is_conv and layer.padding == "same" and max(layer.strides) > 1):
            continue
        pad = ((layer.strides[0] - 1) + layer.dilation_rate[0] * (layer.kernel_size[0] - 1)) // 2
        padding_spec = [[0, 0], [pad, pad], [pad, pad], [0, 0]]

        def call_with_symmetric_padding(inputs, *args, original_call=layer.call, padding_spec=padding_spec, **kwargs):
            padded_inputs = tf.pad(inputs, padding_spec)                     # [B, H + 2p, W + 2p, C]
            return original_call(padded_inputs, *args, **kwargs)            # [B, ceil(H / s), ceil(W / s), C']

        layer.padding = "valid"
        layer.call = call_with_symmetric_padding
        num_patched += 1
    return num_patched


def convert_to_garden_input(images: tf.Tensor) -> tf.Tensor:
    """Convert project-normalized images to Model Garden's ImageNet normalization.

    Args:
        images: RGB images `[B, S, S, 3]` in `[-1, 1]` (output of `src/data/preprocessing.py`).

    Returns:
        Images `[B, S, S, 3]` as `(x_255 - MEAN_RGB) / STDDEV_RGB`, with `x_255` the same pixels in `[0, 255]`.
    """
    images_255 = (images + 1.0) * 127.5                                       # [B, S, S, 3] in [0, 255]
    mean_rgb = tf.constant(preprocess_ops.MEAN_RGB, dtype=images.dtype)       # [3]
    stddev_rgb = tf.constant(preprocess_ops.STDDEV_RGB, dtype=images.dtype)   # [3]
    return (images_255 - mean_rgb) / stddev_rgb


class GardenMobileNetV4(tf_keras.Model):
    """Model Garden MobileNetV4 classifier that takes the project's `[-1, 1]` images.

    Args:
        classifier: Model Garden `ClassificationModel` (backbone + pooled dense head);
            its variables are what Model Garden checkpoints store under the key `model`.
        input_normalization: `"imagenet_mean_std"` to convert `[-1, 1]` inputs with
            `convert_to_garden_input` before the classifier, or `"none"` to pass them unchanged.
        **kwargs: Passed to `tf_keras.Model` (e.g. `name`).
    """

    def __init__(self, classifier: classification_model.ClassificationModel, input_normalization: str, **kwargs):
        super().__init__(**kwargs)
        self.classifier = classifier
        self.input_normalization = input_normalization

    @property
    def backbone(self) -> tf_keras.Model:
        """Model Garden MobileNetV4 backbone shared with the classifier (for detection / segmentation)."""
        return self.classifier.backbone

    def call(self, images: tf.Tensor, training: bool = False) -> tf.Tensor:
        """Classify a batch of images.

        Args:
            images: RGB images `[B, S, S, 3]` in `[-1, 1]`.
            training: True enables dropout and batch-norm statistic updates.

        Returns:
            Logits `[B, num_classes]`.
        """
        if self.input_normalization == "imagenet_mean_std":
            images = convert_to_garden_input(images)
        return self.classifier(images, training=training)                   # [B, num_classes]


def build_garden_mobilenet_v4(model_id: str, input_size: int | None = None, num_classes: int = 1001,
                              filter_size_scale: float = 1.0,
                              input_normalization: str = "imagenet_mean_std",
                              norm_epsilon: float | None = None,
                              symmetric_padding: bool = False,
                              output_stride: int | None = None) -> GardenMobileNetV4:
    """Build a Model Garden MobileNetV4 ImageNet classifier.

    Args:
        model_id: One of `SUPPORTED_MODEL_IDS`, e.g. `"MobileNetV4ConvSmall"`.
        input_size: Square input resolution; None uses the model's ImageNet training resolution
            (`MNV4_CONFIGS[model_id]["input_size"]`).
        num_classes: Number of logits; 1001 (1000 ImageNet classes + background) matches Model Garden's
            ImageNet configs and the slim TFRecord labels (use `label_offset=0`).
        filter_size_scale: Width multiplier applied to every block's filters.
        input_normalization: One of `INPUT_NORMALIZATIONS` (see `GardenMobileNetV4`).
        norm_epsilon: Batch-norm epsilon; None uses the Model Garden config value, 1e-5 for timm weights.
        symmetric_padding: True applies `apply_symmetric_padding` (needed for timm-converted weights).
        output_stride: None (= 32) or 8 / 16, see `build_mnv4_backbone`.

    Returns:
        `GardenMobileNetV4` mapping images `[B, S, S, 3]` in `[-1, 1]` to logits `[B, num_classes]`,
        randomly initialized until `load_garden_weights` is called.
    """
    model_config = MNV4_CONFIGS[model_id]
    input_size = input_size or model_config["input_size"]
    input_specs = tf_keras.layers.InputSpec(shape=[None, input_size, input_size, 3])
    backbone = build_mnv4_backbone(model_id, input_size, filter_size_scale, norm_epsilon, symmetric_padding,
                                   output_stride)
    classifier = classification_model.ClassificationModel(
        backbone=backbone,
        num_classes=num_classes,
        input_specs=input_specs,
        dropout_rate=model_config["dropout_rate"],
        norm_momentum=model_config["norm_momentum"],
        norm_epsilon=norm_epsilon or model_config["norm_epsilon"],
    )
    model = GardenMobileNetV4(classifier, input_normalization, name=f"garden_{model_id}_{input_size}")
    model(tf.zeros([1, input_size, input_size, 3]), training=False)          # create variables: [1, num_classes]
    return model


def load_garden_weights(model: GardenMobileNetV4, weights_path: Path | str) -> None:
    """Restore classifier weights from a Model Garden checkpoint or a `tf_keras` weights file.

    Args:
        model: Classifier from `build_garden_mobilenet_v4` (same model_id / num_classes as the weights).
        weights_path: One of
            - a Model Garden training directory or checkpoint prefix (e.g. `.../ckpt-625500`),
              restored with `tf.train.Checkpoint(model=classifier)` like `init_checkpoint_modules: all`;
            - a `.h5` / `.weights.h5` file saved with `model.classifier.save_weights(...)`.
    """
    weights_path = str(weights_path)
    if weights_path.endswith(".h5"):
        model.classifier.load_weights(weights_path)
        return
    if tf.io.gfile.isdir(weights_path):
        weights_path = tf.train.latest_checkpoint(weights_path)
    checkpoint = tf.train.Checkpoint(model=model.classifier)
    checkpoint.read(weights_path).expect_partial().assert_existing_objects_matched()
