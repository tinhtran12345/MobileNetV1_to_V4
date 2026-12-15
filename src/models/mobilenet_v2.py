"""MobileNetV2 in Keras 3, ported from Google's original TF-slim implementation.

Paper: "MobileNetV2: Inverted Residuals and Linear Bottlenecks", Sandler et al., 2018.
       https://arxiv.org/abs/1801.04381

Original code (tensorflow/models, commit bdd08dd):
- Source file:      https://github.com/tensorflow/models/blob/bdd08ddf6f23b0ee43f18dc3c531b0ca3daff9cd/research/slim/nets/mobilenet/mobilenet_v2.py
- V2_DEF:           https://github.com/tensorflow/models/blob/bdd08ddf6f23b0ee43f18dc3c531b0ca3daff9cd/research/slim/nets/mobilenet/mobilenet_v2.py#L42-L81
- mobilenet():      https://github.com/tensorflow/models/blob/bdd08ddf6f23b0ee43f18dc3c531b0ca3daff9cd/research/slim/nets/mobilenet/mobilenet_v2.py#L104
- expanded_conv:    https://github.com/tensorflow/models/blob/bdd08ddf6f23b0ee43f18dc3c531b0ca3daff9cd/research/slim/nets/mobilenet/conv_blocks.py#L207-L402
- Network builder:  https://github.com/tensorflow/models/blob/bdd08ddf6f23b0ee43f18dc3c531b0ca3daff9cd/research/slim/nets/mobilenet/mobilenet.py#L313-L397
- Pretrained checkpoints: https://github.com/tensorflow/models/blob/master/research/slim/nets/mobilenet/README.md

Architecture: 3x3 conv (32) -> 17 inverted residual blocks (expansion 6, ReLU6,
linear bottleneck) -> 1x1 conv (1280) -> global pool -> logits.
Width multiplier: channels = make_divisible(depth * depth_multiplier, 8).
finegrain_classification_mode keeps the last conv at 1280 channels when depth_multiplier < 1
(used by the released 0.5 and 0.35 models: mobilenet_v2_050 / mobilenet_v2_035).
"""

import keras

from src.models.conv_blocks import (ConvSettings, build_classification_head, conv_bn_act, expanded_conv,
                                    make_divisible)

# (expansion factor, output channels, stride) for each expanded_conv in V2_DEF['spec'].
# The first block uses expand_input(1, divisible_by=1), i.e. no expansion conv.
V2_BLOCK_DEFS = [
    (1, 16, 1),
    (6, 24, 2), (6, 24, 1),
    (6, 32, 2), (6, 32, 1), (6, 32, 1),
    (6, 64, 2), (6, 64, 1), (6, 64, 1), (6, 64, 1),
    (6, 96, 1), (6, 96, 1), (6, 96, 1),
    (6, 160, 2), (6, 160, 1), (6, 160, 1),
    (6, 320, 1),
]
V2_STEM_CHANNELS = 32
V2_LAST_CONV_CHANNELS = 1280

# mobilenet.training_scope defaults (stddev 0.09, weight decay 4e-5, bn decay 0.997, keep_prob 0.8).
MOBILENET_V2_SETTINGS = ConvSettings(weight_stddev=0.09, weight_decay=0.00004, bn_momentum=0.997, bn_epsilon=0.001)
MOBILENET_V2_DROPOUT_RATE = 0.2


def build_mobilenet_v2_features(inputs: keras.KerasTensor, depth_multiplier: float = 1.0,
                                finegrain_classification_mode: bool = False,
                                settings: ConvSettings = MOBILENET_V2_SETTINGS) -> keras.KerasTensor:
    """Build the MobileNetV2 backbone up to the last 1x1 conv ("Conv_1").

    Args:
        inputs: Images, shape [B, H, W, 3], values in [-1, 1].
        depth_multiplier: Width multiplier (1.4, 1.3, 1.0, 0.75, 0.5, 0.35).
        finegrain_classification_mode: Keep the last conv at 1280 channels when depth_multiplier < 1.
        settings: Conv / batch-norm settings.

    Returns:
        Feature map of Conv_1, shape [B, H/32, W/32, C_last] (C_last = 1280 at depth_multiplier 1.0).
    """
    stem_channels = make_divisible(V2_STEM_CHANNELS * depth_multiplier, 8)
    x = conv_bn_act(inputs, stem_channels, 3, 2, "relu6", "Conv", settings)          # [B, H/2, W/2, 32]

    for block_index, (expansion_factor, depth, stride) in enumerate(V2_BLOCK_DEFS):
        input_channels = x.shape[-1]
        expansion_divisor = 1 if block_index == 0 else 8
        expansion_size = make_divisible(input_channels * expansion_factor, expansion_divisor)
        num_outputs = make_divisible(depth * depth_multiplier, 8)
        block_name = "expanded_conv" if block_index == 0 else f"expanded_conv_{block_index}"
        x = expanded_conv(x, num_outputs, expansion_size, stride, kernel_size=3, activation="relu6",
                          use_squeeze_excite=False, name=block_name, settings=settings)

    keep_last_conv_large = finegrain_classification_mode and depth_multiplier < 1
    last_conv_multiplier = 1.0 if keep_last_conv_large else depth_multiplier
    last_channels = make_divisible(V2_LAST_CONV_CHANNELS * last_conv_multiplier, 8)
    return conv_bn_act(x, last_channels, 1, 1, "relu6", "Conv_1", settings)          # [B, H/32, W/32, 1280]


def build_mobilenet_v2(input_size: int = 224, depth_multiplier: float = 1.0, num_classes: int = 1001,
                       finegrain_classification_mode: bool = False,
                       dropout_rate: float = MOBILENET_V2_DROPOUT_RATE) -> keras.Model:
    """Build the MobileNetV2 classifier (mobilenet_v2.mobilenet).

    Args:
        input_size: Square input resolution (224, 192, 160, 128, 96).
        depth_multiplier: Width multiplier (1.4, 1.3, 1.0, 0.75, 0.5, 0.35).
        num_classes: Number of logits; 1001 matches Google's checkpoints (index 0 = background).
        finegrain_classification_mode: Keep the last conv at 1280 channels when depth_multiplier < 1.
        dropout_rate: Dropout before the logits (slim keep_prob 0.8 -> rate 0.2).

    Returns:
        Keras model mapping images [B, input_size, input_size, 3] in [-1, 1] to logits [B, num_classes].
    """
    inputs = keras.Input(shape=(input_size, input_size, 3), name="input")
    features = build_mobilenet_v2_features(inputs, depth_multiplier, finegrain_classification_mode)
    logits = build_classification_head(features, num_classes, dropout_rate, MOBILENET_V2_SETTINGS)
    model_name = f"MobilenetV2_{depth_multiplier}_{input_size}"
    return keras.Model(inputs, logits, name=model_name)
