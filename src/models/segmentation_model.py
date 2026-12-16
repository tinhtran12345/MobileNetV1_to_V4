"""MobileNet V1 / V2 / V3 / V4 semantic segmentation models with a shared LR-ASPP head (tf_keras).

All backbones are `tf_keras` models so one head and one training loop serve every MobileNet family:
- V1 / V2 / V3: `tf_keras.applications` with ImageNet weights (inputs in [-1, 1];
  V3 is built with `include_preprocessing=False`).
- V4: Model Garden `MobileNet` backbone (`src/models/garden_mobilenet_v4.py`) with timm ImageNet weights
  converted by `src/tools/convert_timm_mobilenet_v4.py`; the model converts [-1, 1] inputs to the
  ImageNet mean / std normalization these weights expect.

Every backbone runs at output stride 16, as in the MobileNetV3 paper's segmentation setup: the last
stride-2 conv becomes stride 1 and the spatial convolutions after it use dilation 2. Variables
(and therefore ImageNet weights) are unchanged. For V4, Model Garden's `output_stride=16` also dilates the
transition block's convs up to the formerly strided one; `restore_transition_dilation` sets them back to 1 so the stride-16
network computes exactly the ImageNet network's stride-32 features (at even positions) before fine-tuning. The head reads two feature maps:
- low:  last block output at stride 8,  [B, S/8,  S/8,  C_low]
- high: last backbone layer at stride 16 (including the final 1x1 expansion conv), [B, S/16, S/16, C_high]

LR-ASPP (Howard et al., "Searching for MobileNetV3", 2019, Sec. 6.4; same layout as torchvision's
`LRASPPHead`): high -> 1x1 conv-BN-ReLU, gated by a global-average-pooled 1x1 conv + sigmoid, upsampled
to stride 8 and classified; low is classified by a 1x1 conv; the two logit maps are summed and
upsampled bilinearly to the input size.
"""

import json
from pathlib import Path

import tensorflow as tf
import tf_keras

from src.models.garden_mobilenet_v4 import (
    build_garden_mobilenet_v4,
    build_mnv4_backbone,
    convert_to_garden_input,
    load_garden_weights,
)

# Stride-8 feature layer of each tf_keras.applications backbone: the last block output before the
# stride-16 downsampling (layer names checked on tf_keras 2.22 at 512 x 512).
KERAS_LOW_LEVEL_LAYERS = {
    "mobilenet_v1": "conv_pw_5_relu",           # [B, S/8, S/8, 256 * alpha]
    "mobilenet_v2": "block_5_add",              # [B, S/8, S/8, 32 * alpha]
    "mobilenet_v3_large": "expanded_conv_5/Add",  # [B, S/8, S/8, 40 * alpha]
    "mobilenet_v3_small": "expanded_conv_2/Add",  # [B, S/8, S/8, 24 * alpha]
}
SUPPORTED_BACKBONES = (*KERAS_LOW_LEVEL_LAYERS, "mobilenet_v4")


def build_keras_backbone(backbone_name: str, input_size: int, alpha: float, pretrained: bool) -> tf_keras.Model:
    """Build a tf_keras.applications MobileNet V1 / V2 / V3 feature extractor without the classifier.

    Args:
        backbone_name: One of the keys of `KERAS_LOW_LEVEL_LAYERS`.
        input_size: Square input resolution S.
        alpha: Width multiplier.
        pretrained: True loads ImageNet weights (downloaded once by tf_keras into ~/.keras/models).

    Returns:
        Model mapping images [B, S, S, 3] in [-1, 1] to features [B, S/32, S/32, C_high].
    """
    input_shape = (input_size, input_size, 3)
    weights = "imagenet" if pretrained else None
    if backbone_name == "mobilenet_v1":
        return tf_keras.applications.MobileNet(input_shape=input_shape, alpha=alpha, include_top=False,
                                               weights=weights)
    if backbone_name == "mobilenet_v2":
        return tf_keras.applications.MobileNetV2(input_shape=input_shape, alpha=alpha, include_top=False,
                                                 weights=weights)
    if backbone_name == "mobilenet_v3_large":
        return tf_keras.applications.MobileNetV3Large(input_shape=input_shape, alpha=alpha, include_top=False,
                                                      weights=weights, include_preprocessing=False)
    return tf_keras.applications.MobileNetV3Small(input_shape=input_shape, alpha=alpha, include_top=False,
                                                  weights=weights, include_preprocessing=False)


def find_inbound_layer(model: tf_keras.Model, layer: tf_keras.layers.Layer) -> tf_keras.layers.Layer:
    """Return the layer that feeds `layer` in a functional model (single-input layers only)."""
    inbound_tensor = layer.input
    return next(candidate for candidate in model.layers if candidate.output is inbound_tensor)


def convert_to_output_stride_16(backbone: tf_keras.Model) -> tf_keras.Model:
    """Rebuild a stride-32 tf_keras.applications MobileNet so its last stage runs at stride 16.

    The stride-2 depthwise conv entering the stride-32 stage gets stride 1 ("same" padding, its explicit
    `ZeroPadding2D` set to 0), and every later depthwise conv gets dilation 2 (atrous convolution), as in
    DeepLab / MobileNetV3 segmentation. Variable shapes do not change, so the weights are copied over.

    Args:
        backbone: Functional model from `build_keras_backbone`, input [B, S, S, 3], output [B, S/32, S/32, C].

    Returns:
        Model with the same layers and weights, output [B, S/16, S/16, C].
    """
    stride_32_size = backbone.output_shape[1]                                   # S / 32
    transition_conv = next(
        layer for layer in backbone.layers
        if isinstance(layer, tf_keras.layers.DepthwiseConv2D) and layer.strides == (2, 2)
        and layer.output_shape[1] == stride_32_size
    )
    transition_padding = find_inbound_layer(backbone, transition_conv)
    layer_names = [layer.name for layer in backbone.layers]
    dilated_convs = {
        layer.name for layer in backbone.layers[layer_names.index(transition_conv.name) + 1:]
        if isinstance(layer, tf_keras.layers.DepthwiseConv2D)
    }

    def clone_with_output_stride_16(layer: tf_keras.layers.Layer) -> tf_keras.layers.Layer:
        layer_config = layer.get_config()
        if layer.name == transition_conv.name:
            layer_config.update(strides=(1, 1), padding="same")
        elif layer.name in dilated_convs:
            layer_config.update(dilation_rate=(2, 2))
        elif layer.name == transition_padding.name and isinstance(layer, tf_keras.layers.ZeroPadding2D):
            layer_config.update(padding=((0, 0), (0, 0)))
        return layer.__class__.from_config(layer_config)

    dilated_backbone = tf_keras.models.clone_model(backbone, clone_function=clone_with_output_stride_16)
    dilated_backbone.set_weights(backbone.get_weights())
    return dilated_backbone


def build_keras_feature_extractor(backbone_name: str, input_size: int, alpha: float,
                                  pretrained: bool) -> tf_keras.Model:
    """Build a V1 / V2 / V3 feature extractor returning the stride-8 and stride-16 feature maps.

    Args:
        backbone_name: One of the keys of `KERAS_LOW_LEVEL_LAYERS`.
        input_size: Square input resolution S.
        alpha: Width multiplier.
        pretrained: True loads ImageNet weights.

    Returns:
        Model mapping images [B, S, S, 3] in [-1, 1] to (low [B, S/8, S/8, C_low], high [B, S/16, S/16, C_high]).
    """
    backbone = build_keras_backbone(backbone_name, input_size, alpha, pretrained)
    backbone = convert_to_output_stride_16(backbone)
    low_features = backbone.get_layer(KERAS_LOW_LEVEL_LAYERS[backbone_name]).output    # [B, S/8, S/8, C_low]
    high_features = backbone.output                                                     # [B, S/16, S/16, C_high]
    return tf_keras.Model(backbone.input, [low_features, high_features], name=f"{backbone_name}_features")


def collect_spatial_convs(block: tf_keras.layers.Layer) -> list[tf_keras.layers.Layer]:
    """Return a block's Conv2D / DepthwiseConv2D sublayers with a kernel larger than 1x1, in creation order."""
    return [layer for layer in block._flatten_layers(include_self=True)
            if isinstance(layer, (tf_keras.layers.Conv2D, tf_keras.layers.DepthwiseConv2D))
            and max(layer.kernel_size) > 1]


def restore_transition_dilation(dilated_backbone: tf_keras.Model, reference_backbone: tf_keras.Model) -> str:
    """Reset the transition block of a Model Garden output-stride-16 backbone to atrous-equivalent dilations.

    Model Garden builds the first block past the target output stride with stride 1 and passes the *next*
    atrous rate (2) to all its spatial convs. Atrous equivalence needs dilation 1 for the convs up to and
    including the one that had stride 2 (e.g. a UIB block's start depthwise conv and its formerly strided
    middle depthwise conv); only convs that run after the removed stride keep dilation 2. The conv layers
    read `dilation_rate` when called, so changing it after construction takes effect; output shapes are
    unchanged ("same" padding).

    Args:
        dilated_backbone: Backbone built with `output_stride=16`.
        reference_backbone: Same architecture built without `output_stride` (stride 32); not modified.

    Returns:
        Name of the block whose strided conv was reset.
    """
    for dilated_block, reference_block in zip(dilated_backbone.layers, reference_backbone.layers):
        reference_convs = collect_spatial_convs(reference_block)
        dilated_convs = collect_spatial_convs(dilated_block)
        is_transition = (any(conv.strides == (2, 2) for conv in reference_convs)
                         and all(conv.strides == (1, 1) for conv in dilated_convs))
        if not is_transition:
            continue
        for dilated_conv, reference_conv in zip(dilated_convs, reference_convs):
            dilated_conv.dilation_rate = (1, 1)
            if reference_conv.strides == (2, 2):
                break
        return dilated_block.name
    raise ValueError("No stride-2 block was turned into a stride-1 block")


def build_garden_feature_extractor(checkpoint_dir: Path, input_size: int, pretrained: bool) -> tf_keras.Model:
    """Build a Model Garden MobileNetV4 feature extractor returning the stride-8 and stride-16 feature maps.

    Args:
        checkpoint_dir: Folder from `convert_timm_mobilenet_v4.py` (`config.json` + `model.weights.h5`);
            `config.json` sets the architecture (model_id, BN epsilon, padding, input normalization).
        input_size: Square input resolution S.
        pretrained: True loads the converted ImageNet weights from `model.weights.h5`.

    Returns:
        Model mapping images [B, S, S, 3] in [-1, 1] to (low [B, S/8, S/8, C_low], high [B, S/16, S/16, C_high]).
        The high features are the output of the final 1x1 expansion conv (960 channels for ConvSmall /
        ConvMedium / HybridMedium), i.e. the last layer before the classifier's global pooling.
    """
    converted_config = json.loads((checkpoint_dir / "config.json").read_text())
    classifier = build_garden_mobilenet_v4(
        converted_config["model_id"],
        input_size=input_size,
        num_classes=converted_config["num_classes"],
        filter_size_scale=converted_config["filter_size_scale"],
        input_normalization=converted_config["input_normalization"],
        norm_epsilon=converted_config["norm_epsilon"],
        symmetric_padding=converted_config["symmetric_padding"],
        output_stride=16,
    )
    if pretrained:
        load_garden_weights(classifier, checkpoint_dir / "model.weights.h5")
    backbone = classifier.backbone
    reference_backbone = build_mnv4_backbone(
        converted_config["model_id"], input_size, converted_config["filter_size_scale"],
        converted_config["norm_epsilon"], converted_config["symmetric_padding"])
    restore_transition_dilation(backbone, reference_backbone)
    pooling_index = next(index for index, layer in enumerate(backbone.layers)
                         if isinstance(layer, tf_keras.layers.GlobalAveragePooling2D))
    high_features = backbone.layers[pooling_index - 1].output                  # [B, S/16, S/16, C_high]
    low_features = backbone.output["3"]                                         # [B, S/8, S/8, C_low]

    images = tf_keras.Input(shape=(input_size, input_size, 3), name="images")  # [B, S, S, 3] in [-1, 1]
    backbone_inputs = images
    if converted_config["input_normalization"] == "imagenet_mean_std":
        backbone_inputs = tf_keras.layers.Lambda(convert_to_garden_input, name="imagenet_mean_std")(images)
    feature_model = tf_keras.Model(backbone.inputs, [low_features, high_features])
    low_output, high_output = feature_model(backbone_inputs)
    return tf_keras.Model(images, [low_output, high_output], name=f"{converted_config['model_id']}_features")


class LRASPPHead(tf_keras.layers.Layer):
    """Lite Reduced Atrous Spatial Pyramid Pooling segmentation head (MobileNetV3 paper, Sec. 6.4).

    Args:
        num_classes: Number of output classes K.
        head_channels: Channels of the high-level branch (128 in the paper).
        **kwargs: Passed to `tf_keras.layers.Layer` (e.g. `name`).
    """

    def __init__(self, num_classes: int, head_channels: int = 128, **kwargs):
        super().__init__(**kwargs)
        self.num_classes = num_classes
        self.head_channels = head_channels
        self.high_conv = tf_keras.layers.Conv2D(head_channels, 1, use_bias=False, name="high_conv")
        self.high_bn = tf_keras.layers.BatchNormalization(name="high_bn")
        self.gate_conv = tf_keras.layers.Conv2D(head_channels, 1, name="gate_conv")
        # Small classifier init: the raw stride-8 block outputs are unnormalized (mean |x| up to ~7 for V3),
        # and the default Glorot init then gave initial losses of 5-14 instead of ln(K) (measured with K = 81).
        self.low_classifier = tf_keras.layers.Conv2D(
            num_classes, 1, kernel_initializer=tf_keras.initializers.RandomNormal(stddev=0.01), name="low_classifier")
        self.high_classifier = tf_keras.layers.Conv2D(
            num_classes, 1, kernel_initializer=tf_keras.initializers.RandomNormal(stddev=0.01), name="high_classifier")

    def call(self, low_features: tf.Tensor, high_features: tf.Tensor, training: bool = False) -> tf.Tensor:
        """Predict stride-8 class logits.

        Args:
            low_features: Stride-8 backbone features, shape [B, H/8, W/8, C_low].
            high_features: Stride-16 backbone features, shape [B, H/16, W/16, C_high].
            training: True updates the batch-norm statistics.

        Returns:
            Logits, shape [B, H/8, W/8, K].
        """
        high = self.high_conv(high_features)                                    # [B, H/16, W/16, 128]
        high = tf.nn.relu(self.high_bn(high, training=training))                # [B, H/16, W/16, 128]
        pooled = tf.reduce_mean(high_features, axis=[1, 2], keepdims=True)      # [B, 1, 1, C_high]
        gate = tf.sigmoid(self.gate_conv(pooled))                               # [B, 1, 1, 128]
        high = high * gate                                                      # [B, H/16, W/16, 128]
        low_size = tf.shape(low_features)[1:3]
        high = tf.image.resize(high, low_size, method="bilinear")               # [B, H/8, W/8, 128]
        high = tf.cast(high, low_features.dtype)
        return self.low_classifier(low_features) + self.high_classifier(high)  # [B, H/8, W/8, K]

    def get_config(self) -> dict:
        """Return the layer config for serialization."""
        return {**super().get_config(), "num_classes": self.num_classes, "head_channels": self.head_channels}


def build_segmentation_model(model_config: dict, pretrained: bool = True) -> tf_keras.Model:
    """Build a MobileNet + LR-ASPP semantic segmentation model from the config's `model` section.

    Args:
        model_config: Keys
            - `backbone`: one of `SUPPORTED_BACKBONES`;
            - `input_size`: square input resolution S;
            - `num_classes`: number of classes K (21 for PASCAL VOC);
            - `head_channels`: LR-ASPP high-branch channels (default 128);
            - `alpha`: width multiplier (V1 / V2 / V3, default 1.0);
            - `checkpoint_dir`: converted MobileNetV4 folder (V4 only).
        pretrained: True initializes the backbone with ImageNet weights (training); False leaves it random
            (evaluation / benchmarking, where trained weights are loaded afterwards).

    Returns:
        Model mapping images [B, S, S, 3] in [-1, 1] to float32 logits [B, S, S, K].
    """
    backbone_name = model_config["backbone"]
    input_size = model_config["input_size"]
    if backbone_name == "mobilenet_v4":
        feature_extractor = build_garden_feature_extractor(Path(model_config["checkpoint_dir"]), input_size,
                                                           pretrained)
    else:
        feature_extractor = build_keras_feature_extractor(backbone_name, input_size,
                                                          model_config.get("alpha", 1.0), pretrained)
    head = LRASPPHead(model_config["num_classes"], model_config.get("head_channels", 128), name="lraspp_head")

    images = tf_keras.Input(shape=(input_size, input_size, 3), name="images")  # [B, S, S, 3] in [-1, 1]
    low_features, high_features = feature_extractor(images)                     # [B, S/8, S/8, C_low], [B, S/16, S/16, C_high]
    stride_8_logits = head(low_features, high_features)                        # [B, S/8, S/8, K]
    logits = tf_keras.layers.Resizing(input_size, input_size, interpolation="bilinear", dtype="float32",
                                      name="upsample_logits")(stride_8_logits)  # [B, S, S, K] float32
    return tf_keras.Model(images, logits, name=f"seg_{backbone_name}_lraspp")
