"""MobileNetV1 in Keras 3, ported from Google's original TF-slim implementation.

Paper: "MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications",
       Howard et al., 2017. https://arxiv.org/abs/1704.04861

Original code (tensorflow/models, commit bdd08dd):
- Source file:           https://github.com/tensorflow/models/blob/bdd08ddf6f23b0ee43f18dc3c531b0ca3daff9cd/research/slim/nets/mobilenet_v1.py
- MOBILENETV1_CONV_DEFS: https://github.com/tensorflow/models/blob/bdd08ddf6f23b0ee43f18dc3c531b0ca3daff9cd/research/slim/nets/mobilenet_v1.py#L123-L138
- mobilenet_v1_base:     https://github.com/tensorflow/models/blob/bdd08ddf6f23b0ee43f18dc3c531b0ca3daff9cd/research/slim/nets/mobilenet_v1.py#L169-L301
- mobilenet_v1 (head):   https://github.com/tensorflow/models/blob/bdd08ddf6f23b0ee43f18dc3c531b0ca3daff9cd/research/slim/nets/mobilenet_v1.py#L304-L390
- mobilenet_v1_arg_scope: https://github.com/tensorflow/models/blob/bdd08ddf6f23b0ee43f18dc3c531b0ca3daff9cd/research/slim/nets/mobilenet_v1.py#L428-L479
- Pretrained checkpoints: https://github.com/tensorflow/models/blob/master/research/slim/nets/mobilenet_v1.md

Architecture: one 3x3 conv followed by 13 depthwise-separable blocks
(3x3 depthwise -> BN -> ReLU6 -> 1x1 pointwise -> BN -> ReLU6).
Width multiplier: channels = max(int(depth * depth_multiplier), min_depth).
Resolution multiplier: the input size (224, 192, 160, 128).

Differences from the slim code:
- Pooling before the logits is global average pooling (slim global_pool=True). For the
  standard input sizes (<= 224) this equals slim's 7x7 VALID AvgPool_1a.
- output_stride / atrous convolution and use_explicit_padding are not ported.
"""

import keras

from src.models.conv_blocks import ConvSettings, build_classification_head, conv_bn_act, depthwise_bn_act

# (layer type, kernel, stride, depth) — same order and values as MOBILENETV1_CONV_DEFS.
MOBILENETV1_CONV_DEFS = [
    ("Conv", 3, 2, 32),
    ("DepthSepConv", 3, 1, 64),
    ("DepthSepConv", 3, 2, 128),
    ("DepthSepConv", 3, 1, 128),
    ("DepthSepConv", 3, 2, 256),
    ("DepthSepConv", 3, 1, 256),
    ("DepthSepConv", 3, 2, 512),
    ("DepthSepConv", 3, 1, 512),
    ("DepthSepConv", 3, 1, 512),
    ("DepthSepConv", 3, 1, 512),
    ("DepthSepConv", 3, 1, 512),
    ("DepthSepConv", 3, 1, 512),
    ("DepthSepConv", 3, 2, 1024),
    ("DepthSepConv", 3, 1, 1024),
]

# mobilenet_v1_arg_scope defaults; dropout keep_prob 0.999 from mobilenet_v1().
MOBILENET_V1_SETTINGS = ConvSettings(weight_stddev=0.09, weight_decay=0.00004, bn_momentum=0.9997, bn_epsilon=0.001)
MOBILENET_V1_DROPOUT_RATE = 0.001


def build_mobilenet_v1_features(inputs: keras.KerasTensor, depth_multiplier: float = 1.0, min_depth: int = 8,
                                settings: ConvSettings = MOBILENET_V1_SETTINGS) -> keras.KerasTensor:
    """Build the MobileNetV1 backbone up to Conv2d_13_pointwise (mobilenet_v1_base).

    Args:
        inputs: Images, shape [B, H, W, 3], values in [-1, 1].
        depth_multiplier: Width multiplier alpha (1.0, 0.75, 0.5, 0.25).
        min_depth: Minimum channels per layer when depth_multiplier < 1.
        settings: Conv / batch-norm settings.

    Returns:
        Feature map of Conv2d_13_pointwise, shape [B, H/32, W/32, int(1024 * depth_multiplier)].
    """
    x = inputs
    for layer_index, (layer_type, kernel_size, stride, depth) in enumerate(MOBILENETV1_CONV_DEFS):
        num_channels = max(int(depth * depth_multiplier), min_depth)
        if layer_type == "Conv":
            x = conv_bn_act(x, num_channels, kernel_size, stride, "relu6", f"Conv2d_{layer_index}", settings)
        else:
            x = depthwise_bn_act(x, kernel_size, stride, "relu6", f"Conv2d_{layer_index}_depthwise", settings)
            x = conv_bn_act(x, num_channels, 1, 1, "relu6", f"Conv2d_{layer_index}_pointwise", settings)
    return x


def build_mobilenet_v1(input_size: int = 224, depth_multiplier: float = 1.0, num_classes: int = 1001,
                       min_depth: int = 8, dropout_rate: float = MOBILENET_V1_DROPOUT_RATE) -> keras.Model:
    """Build the MobileNetV1 classifier (mobilenet_v1).

    Args:
        input_size: Square input resolution (224, 192, 160, 128 in the paper).
        depth_multiplier: Width multiplier alpha (1.0, 0.75, 0.5, 0.25).
        num_classes: Number of logits; 1001 matches Google's checkpoints (index 0 = background).
        min_depth: Minimum channels per layer when depth_multiplier < 1.
        dropout_rate: Dropout before the logits (slim keep_prob 0.999 -> rate 0.001).

    Returns:
        Keras model mapping images [B, input_size, input_size, 3] in [-1, 1] to logits [B, num_classes].
    """
    inputs = keras.Input(shape=(input_size, input_size, 3), name="input")
    features = build_mobilenet_v1_features(inputs, depth_multiplier, min_depth)   # [B, S/32, S/32, C]
    logits = build_classification_head(features, num_classes, dropout_rate, MOBILENET_V1_SETTINGS)
    model_name = f"MobilenetV1_{depth_multiplier}_{input_size}"
    return keras.Model(inputs, logits, name=model_name)
