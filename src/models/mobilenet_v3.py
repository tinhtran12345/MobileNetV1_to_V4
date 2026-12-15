"""MobileNetV3 (Large / Small / minimalistic) in Keras 3, ported from Google's original TF-slim implementation.

Paper: "Searching for MobileNetV3", Howard et al., 2019. https://arxiv.org/abs/1905.02244

Original code (tensorflow/models, commit bdd08dd):
- Source file:           https://github.com/tensorflow/models/blob/bdd08ddf6f23b0ee43f18dc3c531b0ca3daff9cd/research/slim/nets/mobilenet/mobilenet_v3.py
- squeeze_excite / hard_swish / mbv3_op: https://github.com/tensorflow/models/blob/bdd08ddf6f23b0ee43f18dc3c531b0ca3daff9cd/research/slim/nets/mobilenet/mobilenet_v3.py#L365-L444
- DEFAULTS:              https://github.com/tensorflow/models/blob/bdd08ddf6f23b0ee43f18dc3c531b0ca3daff9cd/research/slim/nets/mobilenet/mobilenet_v3.py#L447-L460
- V3_LARGE:              https://github.com/tensorflow/models/blob/bdd08ddf6f23b0ee43f18dc3c531b0ca3daff9cd/research/slim/nets/mobilenet/mobilenet_v3.py#L473-L499
- V3_LARGE_MINIMALISTIC: https://github.com/tensorflow/models/blob/bdd08ddf6f23b0ee43f18dc3c531b0ca3daff9cd/research/slim/nets/mobilenet/mobilenet_v3.py#L502-L529
- V3_SMALL:              https://github.com/tensorflow/models/blob/bdd08ddf6f23b0ee43f18dc3c531b0ca3daff9cd/research/slim/nets/mobilenet/mobilenet_v3.py#L532-L554
- V3_SMALL_MINIMALISTIC: https://github.com/tensorflow/models/blob/bdd08ddf6f23b0ee43f18dc3c531b0ca3daff9cd/research/slim/nets/mobilenet/mobilenet_v3.py#L557-L580
- mobilenet():           https://github.com/tensorflow/models/blob/bdd08ddf6f23b0ee43f18dc3c531b0ca3daff9cd/research/slim/nets/mobilenet/mobilenet_v3.py#L616-L684
- Pretrained checkpoints: https://github.com/tensorflow/models/blob/master/research/slim/nets/mobilenet/README.md

Architecture: inverted residual blocks (from V2) + squeeze-and-excite (hard-sigmoid gate),
hard-swish activations and some 5x5 depthwise kernels, found by NAS.
Head: 1x1 conv (BN) -> average pool to 1x1 -> 1x1 conv without BN (with bias) -> dropout -> logits.
The minimalistic variants drop squeeze-and-excite, hard-swish and 5x5 kernels (ReLU, 3x3 only).
"""

import keras
from keras import layers

from src.models.conv_blocks import (ConvSettings, build_classification_head, conv_bn_act, expanded_conv,
                                    make_divisible)

# Each block: (expansion factor, output channels, kernel size, stride, activation, squeeze-excite)
# = mbv3_op(ef, n, k, s, act) / mbv3_op_se(...) in the slim spec.
V3_LARGE_BLOCKS = [
    (1, 16, 3, 1, "relu", False),
    (4, 24, 3, 2, "relu", False),
    (3, 24, 3, 1, "relu", False),
    (3, 40, 5, 2, "relu", True),
    (3, 40, 5, 1, "relu", True),
    (3, 40, 5, 1, "relu", True),
    (6, 80, 3, 2, "hard_swish", False),
    (2.5, 80, 3, 1, "hard_swish", False),
    (184 / 80., 80, 3, 1, "hard_swish", False),
    (184 / 80., 80, 3, 1, "hard_swish", False),
    (6, 112, 3, 1, "hard_swish", True),
    (6, 112, 3, 1, "hard_swish", True),
    (6, 160, 5, 2, "hard_swish", True),
    (6, 160, 5, 1, "hard_swish", True),
    (6, 160, 5, 1, "hard_swish", True),
]
V3_LARGE_MINIMALISTIC_BLOCKS = [
    (1, 16, 3, 1, "relu", False),
    (4, 24, 3, 2, "relu", False),
    (3, 24, 3, 1, "relu", False),
    (3, 40, 3, 2, "relu", False),
    (3, 40, 3, 1, "relu", False),
    (3, 40, 3, 1, "relu", False),
    (6, 80, 3, 2, "relu", False),
    (2.5, 80, 3, 1, "relu", False),
    (184 / 80., 80, 3, 1, "relu", False),
    (184 / 80., 80, 3, 1, "relu", False),
    (6, 112, 3, 1, "relu", False),
    (6, 112, 3, 1, "relu", False),
    (6, 160, 3, 2, "relu", False),
    (6, 160, 3, 1, "relu", False),
    (6, 160, 3, 1, "relu", False),
]
V3_SMALL_BLOCKS = [
    (1, 16, 3, 2, "relu", True),
    (72. / 16, 24, 3, 2, "relu", False),
    (88. / 24, 24, 3, 1, "relu", False),
    (4, 40, 5, 2, "hard_swish", True),
    (6, 40, 5, 1, "hard_swish", True),
    (6, 40, 5, 1, "hard_swish", True),
    (3, 48, 5, 1, "hard_swish", True),
    (3, 48, 5, 1, "hard_swish", True),
    (6, 96, 5, 2, "hard_swish", True),
    (6, 96, 5, 1, "hard_swish", True),
    (6, 96, 5, 1, "hard_swish", True),
]
V3_SMALL_MINIMALISTIC_BLOCKS = [
    (1, 16, 3, 2, "relu", False),
    (72. / 16, 24, 3, 2, "relu", False),
    (88. / 24, 24, 3, 1, "relu", False),
    (4, 40, 3, 2, "relu", False),
    (6, 40, 3, 1, "relu", False),
    (6, 40, 3, 1, "relu", False),
    (3, 48, 3, 1, "relu", False),
    (3, 48, 3, 1, "relu", False),
    (6, 96, 3, 2, "relu", False),
    (6, 96, 3, 1, "relu", False),
    (6, 96, 3, 1, "relu", False),
]

# variant -> blocks, stem/head activation, last BN conv channels, last (no-BN) conv channels.
V3_VARIANTS = {
    "large": dict(blocks=V3_LARGE_BLOCKS, activation="hard_swish", head_channels=960, last_channels=1280),
    "large_minimalistic": dict(blocks=V3_LARGE_MINIMALISTIC_BLOCKS, activation="relu", head_channels=960,
                               last_channels=1280),
    "small": dict(blocks=V3_SMALL_BLOCKS, activation="hard_swish", head_channels=576, last_channels=1024),
    "small_minimalistic": dict(blocks=V3_SMALL_MINIMALISTIC_BLOCKS, activation="relu", head_channels=576,
                               last_channels=1024),
}
V3_STEM_CHANNELS = 16

# mobilenet.training_scope defaults (stddev 0.09, weight decay 4e-5, bn decay 0.997, keep_prob 0.8).
# Note: the README training recipe for V3 uses weight_decay 1e-5; override it in the config when training.
MOBILENET_V3_SETTINGS = ConvSettings(weight_stddev=0.09, weight_decay=0.00004, bn_momentum=0.997, bn_epsilon=0.001)
MOBILENET_V3_DROPOUT_RATE = 0.2


def build_mobilenet_v3_features(inputs: keras.KerasTensor, variant: str = "large", depth_multiplier: float = 1.0,
                                finegrain_classification_mode: bool = False,
                                settings: ConvSettings = MOBILENET_V3_SETTINGS) -> keras.KerasTensor:
    """Build the MobileNetV3 network up to the last 1x1 conv ("Conv_2"), before dropout and logits.

    Args:
        inputs: Images, shape [B, H, W, 3], values in [-1, 1].
        variant: "large", "small", "large_minimalistic" or "small_minimalistic".
        depth_multiplier: Width multiplier (1.0 or 0.75 in the released checkpoints).
        finegrain_classification_mode: Do not scale the last conv (1280 / 1024 channels).
        settings: Conv / batch-norm settings.

    Returns:
        Pooled features of Conv_2, shape [B, 1, 1, C_last] (1280 for Large, 1024 for Small).
    """
    variant_def = V3_VARIANTS[variant]
    activation = variant_def["activation"]

    stem_channels = make_divisible(V3_STEM_CHANNELS * depth_multiplier, 8)
    x = conv_bn_act(inputs, stem_channels, 3, 2, activation, "Conv", settings)         # [B, H/2, W/2, 16]

    for block_index, (expansion_factor, depth, kernel_size, stride, block_activation,
                      use_squeeze_excite) in enumerate(variant_def["blocks"]):
        expansion_size = make_divisible(x.shape[-1] * expansion_factor, 8)
        num_outputs = make_divisible(depth * depth_multiplier, 8)
        block_name = "expanded_conv" if block_index == 0 else f"expanded_conv_{block_index}"
        x = expanded_conv(x, num_outputs, expansion_size, stride, kernel_size, block_activation,
                          use_squeeze_excite, block_name, settings)                    # [B, H/32, W/32, C] at the end

    head_channels = make_divisible(variant_def["head_channels"] * depth_multiplier, 8)
    x = conv_bn_act(x, head_channels, 1, 1, activation, "Conv_1", settings)            # [B, H/32, W/32, 960]
    x = layers.GlobalAveragePooling2D(keepdims=True, name="AvgPool2D")(x)               # [B, 1, 1, 960]

    last_conv_multiplier = 1.0 if finegrain_classification_mode else depth_multiplier
    last_channels = make_divisible(variant_def["last_channels"] * last_conv_multiplier, 8)
    return conv_bn_act(x, last_channels, 1, 1, activation, "Conv_2", settings,
                       use_batch_norm=False)                                            # [B, 1, 1, 1280]


def build_mobilenet_v3(variant: str = "large", input_size: int = 224, depth_multiplier: float = 1.0,
                       num_classes: int = 1001, finegrain_classification_mode: bool = False,
                       dropout_rate: float = MOBILENET_V3_DROPOUT_RATE) -> keras.Model:
    """Build the MobileNetV3 classifier (mobilenet_v3.large / small / *_minimalistic).

    Args:
        variant: "large", "small", "large_minimalistic" or "small_minimalistic".
        input_size: Square input resolution (224 in the released checkpoints).
        depth_multiplier: Width multiplier (1.0 or 0.75 in the released checkpoints).
        num_classes: Number of logits; 1001 matches Google's checkpoints (index 0 = background).
        finegrain_classification_mode: Do not scale the last conv (1280 / 1024 channels).
        dropout_rate: Dropout before the logits (slim keep_prob 0.8 -> rate 0.2).

    Returns:
        Keras model mapping images [B, input_size, input_size, 3] in [-1, 1] to logits [B, num_classes].
    """
    inputs = keras.Input(shape=(input_size, input_size, 3), name="input")
    features = build_mobilenet_v3_features(inputs, variant, depth_multiplier, finegrain_classification_mode)
    logits = build_classification_head(features, num_classes, dropout_rate, MOBILENET_V3_SETTINGS)
    model_name = f"MobilenetV3_{variant}_{depth_multiplier}_{input_size}"
    return keras.Model(inputs, logits, name=model_name)
