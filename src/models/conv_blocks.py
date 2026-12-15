"""Shared MobileNet building blocks in Keras 3, ported from Google's original TF-slim code.

Original code (tensorflow/models, commit bdd08dd):
- make_divisible:  https://github.com/tensorflow/models/blob/bdd08ddf6f23b0ee43f18dc3c531b0ca3daff9cd/research/slim/nets/mobilenet/mobilenet.py#L62-L69
- depth_multiplier: https://github.com/tensorflow/models/blob/bdd08ddf6f23b0ee43f18dc3c531b0ca3daff9cd/research/slim/nets/mobilenet/mobilenet.py#L96-L106
- expanded_conv:   https://github.com/tensorflow/models/blob/bdd08ddf6f23b0ee43f18dc3c531b0ca3daff9cd/research/slim/nets/mobilenet/conv_blocks.py#L207-L402
- squeeze_excite:  https://github.com/tensorflow/models/blob/bdd08ddf6f23b0ee43f18dc3c531b0ca3daff9cd/research/slim/nets/mobilenet/conv_blocks.py#L406-L473
- training_scope:  https://github.com/tensorflow/models/blob/bdd08ddf6f23b0ee43f18dc3c531b0ca3daff9cd/research/slim/nets/mobilenet/mobilenet.py#L435-L488

Slim -> Keras conventions used here:
- slim.conv2d with normalizer_fn=batch_norm has no bias; without a normalizer it has a bias.
- slim 'SAME' padding == Keras padding="same" (both are TensorFlow SAME padding).
- slim batch_norm epsilon 0.001, decay d  -> BatchNormalization(epsilon=1e-3, momentum=d).
- slim.l2_regularizer(wd) = wd * sum(w^2) / 2  -> keras.regularizers.L2(wd / 2).
- Layer names follow the slim variable scopes with "/" replaced by "_", so checkpoint
  variables can be mapped later (e.g. "expanded_conv_1/expand/BatchNorm" -> "expanded_conv_1_expand_BatchNorm").
"""

from dataclasses import dataclass

import keras
from keras import layers


@dataclass(frozen=True)
class ConvSettings:
    """Initializer, regularizer and batch-norm settings shared by all conv layers.

    Args:
        weight_stddev: Stddev of the truncated-normal kernel initializer (slim: stddev=0.09).
        weight_decay: L2 weight decay of slim (applied to regular convs, not to depthwise convs).
        bn_momentum: Batch-norm moving-average decay (V1: 0.9997, V2/V3: 0.997).
        bn_epsilon: Batch-norm epsilon (slim default 0.001).
    """

    weight_stddev: float = 0.09
    weight_decay: float = 0.00004
    bn_momentum: float = 0.997
    bn_epsilon: float = 0.001

    def build_kernel_initializer(self) -> keras.initializers.Initializer:
        """Return the truncated-normal kernel initializer."""
        return keras.initializers.TruncatedNormal(stddev=self.weight_stddev)

    def build_kernel_regularizer(self) -> keras.regularizers.Regularizer:
        """Return the L2 regularizer equivalent to slim.l2_regularizer(weight_decay)."""
        return keras.regularizers.L2(self.weight_decay / 2)


def make_divisible(value: float, divisor: int = 8, min_value: int | None = None) -> int:
    """Round a channel count to a multiple of `divisor`, never dropping more than 10%.

    Args:
        value: Requested number of channels (may be fractional after a multiplier).
        divisor: Channel counts become multiples of this value.
        min_value: Lower bound; defaults to `divisor`.

    Returns:
        Rounded channel count.
    """
    if min_value is None:
        min_value = divisor
    new_value = max(min_value, int(value + divisor / 2) // divisor * divisor)
    if new_value < 0.9 * value:
        new_value += divisor
    return int(new_value)


def apply_activation(x: keras.KerasTensor, activation: str | None, name: str) -> keras.KerasTensor:
    """Apply a named activation, or nothing when `activation` is None.

    Args:
        x: Feature map, shape [B, H, W, C].
        activation: One of "relu", "relu6", "hard_swish", "hard_sigmoid" or None (linear).
        name: Layer name.

    Returns:
        Activated feature map, shape [B, H, W, C].
    """
    if activation is None:
        return x
    return layers.Activation(activation, name=name)(x)


def conv_bn_act(x: keras.KerasTensor, filters: int, kernel_size: int, strides: int,
                activation: str | None, name: str, settings: ConvSettings,
                use_batch_norm: bool = True) -> keras.KerasTensor:
    """slim.conv2d: Conv2D -> (BatchNorm) -> activation.

    Args:
        x: Input feature map, shape [B, H, W, C_in].
        filters: Output channels C_out.
        kernel_size: Square kernel size.
        strides: Convolution stride.
        activation: Activation name or None.
        name: Slim scope name, e.g. "Conv2d_0" or "expanded_conv_3_expand".
        settings: Shared conv / batch-norm settings.
        use_batch_norm: False reproduces slim's normalizer_fn=None (conv gets a bias instead).

    Returns:
        Feature map, shape [B, H / strides, W / strides, C_out].
    """
    x = layers.Conv2D(filters, kernel_size, strides=strides, padding="same", use_bias=not use_batch_norm,
                      kernel_initializer=settings.build_kernel_initializer(),
                      kernel_regularizer=settings.build_kernel_regularizer(), name=name)(x)
    if use_batch_norm:
        x = layers.BatchNormalization(momentum=settings.bn_momentum, epsilon=settings.bn_epsilon,
                                      name=f"{name}_BatchNorm")(x)
    return apply_activation(x, activation, name=f"{name}_{activation}")


def depthwise_bn_act(x: keras.KerasTensor, kernel_size: int, strides: int, activation: str | None,
                     name: str, settings: ConvSettings) -> keras.KerasTensor:
    """slim.separable_conv2d with num_outputs=None: DepthwiseConv2D -> BatchNorm -> activation.

    Args:
        x: Input feature map, shape [B, H, W, C].
        kernel_size: Square depthwise kernel size (3 or 5).
        strides: Depthwise stride.
        activation: Activation name or None.
        name: Slim scope name, e.g. "Conv2d_1_depthwise" or "expanded_conv_1_depthwise".
        settings: Shared conv / batch-norm settings (no regularizer on depthwise kernels, as in slim).

    Returns:
        Feature map, shape [B, H / strides, W / strides, C].
    """
    x = layers.DepthwiseConv2D(kernel_size, strides=strides, padding="same", use_bias=False,
                               depthwise_initializer=settings.build_kernel_initializer(), name=name)(x)
    x = layers.BatchNormalization(momentum=settings.bn_momentum, epsilon=settings.bn_epsilon,
                                  name=f"{name}_BatchNorm")(x)
    return apply_activation(x, activation, name=f"{name}_{activation}")


def squeeze_excite(x: keras.KerasTensor, name: str, settings: ConvSettings, squeeze_factor: int = 4,
                   divisible_by: int = 8) -> keras.KerasTensor:
    """Squeeze-and-excite block of MobileNetV3 (ReLU inside, hard-sigmoid gate).

    Args:
        x: Expanded feature map, shape [B, H, W, C].
        name: Slim scope prefix, e.g. "expanded_conv_3_squeeze_excite".
        settings: Shared conv settings.
        squeeze_factor: Bottleneck reduction (V3 uses 4).
        divisible_by: Rounding of the bottleneck channel count.

    Returns:
        Gated feature map x * SE(x), shape [B, H, W, C].
    """
    channels = x.shape[-1]
    squeeze_channels = make_divisible(channels / squeeze_factor, divisor=divisible_by)
    pooled = layers.GlobalAveragePooling2D(keepdims=True, name=f"{name}_pool")(x)          # [B, 1, 1, C]
    squeezed = conv_bn_act(pooled, squeeze_channels, 1, 1, "relu", f"{name}_Conv", settings,
                           use_batch_norm=False)                                            # [B, 1, 1, C / 4]
    gate = conv_bn_act(squeezed, channels, 1, 1, "hard_sigmoid", f"{name}_Conv_1", settings,
                       use_batch_norm=False)                                                # [B, 1, 1, C]
    return layers.Multiply(name=f"{name}_mul")([x, gate])                                  # [B, H, W, C]


def expanded_conv(x: keras.KerasTensor, num_outputs: int, expansion_size: int, stride: int, kernel_size: int,
                  activation: str, use_squeeze_excite: bool, name: str,
                  settings: ConvSettings) -> keras.KerasTensor:
    """Inverted residual block: expand 1x1 -> depthwise kxk -> (SE) -> linear project 1x1 (+ residual).

    As in slim, the expansion conv is skipped when expansion_size <= input channels,
    the projection has no activation (linear bottleneck), and the residual is added only
    when stride == 1 and the channel count is unchanged.

    Args:
        x: Input feature map, shape [B, H, W, C_in].
        num_outputs: Output channels C_out.
        expansion_size: Channels of the expanded (inner) feature map.
        stride: Depthwise stride.
        kernel_size: Depthwise kernel size.
        activation: Activation of the expand and depthwise convs ("relu6" in V2; "relu" / "hard_swish" in V3).
        use_squeeze_excite: Insert squeeze-and-excite after the depthwise conv (V3 only).
        name: Slim scope name, e.g. "expanded_conv" or "expanded_conv_4".
        settings: Shared conv / batch-norm settings.

    Returns:
        Feature map, shape [B, H / stride, W / stride, C_out].
    """
    input_tensor = x
    input_channels = x.shape[-1]
    if expansion_size > input_channels:
        x = conv_bn_act(x, expansion_size, 1, 1, activation, f"{name}_expand", settings)    # [B, H, W, C_exp]
    x = depthwise_bn_act(x, kernel_size, stride, activation, f"{name}_depthwise", settings)  # [B, H/s, W/s, C_exp]
    if use_squeeze_excite:
        x = squeeze_excite(x, f"{name}_squeeze_excite", settings)
    x = conv_bn_act(x, num_outputs, 1, 1, None, f"{name}_project", settings)               # [B, H/s, W/s, C_out]
    if stride == 1 and num_outputs == input_channels:
        x = layers.Add(name=f"{name}_add")([input_tensor, x])
    return x


def build_classification_head(features: keras.KerasTensor, num_classes: int, dropout_rate: float,
                              settings: ConvSettings) -> keras.KerasTensor:
    """slim "Logits" scope: global average pool -> dropout -> 1x1 conv (with bias) -> squeeze.

    Args:
        features: Last feature map, shape [B, h, w, C].
        num_classes: Number of logits (1001 for Google checkpoints: class 0 = background).
        dropout_rate: 1 - slim keep_prob.
        settings: Shared conv settings.

    Returns:
        Logits, shape [B, num_classes].
    """
    x = layers.GlobalAveragePooling2D(keepdims=True, name="Logits_AvgPool")(features)       # [B, 1, 1, C]
    x = layers.Dropout(dropout_rate, name="Logits_Dropout")(x)
    x = layers.Conv2D(num_classes, 1, use_bias=True, kernel_initializer=settings.build_kernel_initializer(),
                      kernel_regularizer=settings.build_kernel_regularizer(),
                      name="Logits_Conv2d_1c_1x1")(x)                                       # [B, 1, 1, num_classes]
    return layers.Flatten(name="Logits_SpatialSqueeze")(x)                                  # [B, num_classes]
