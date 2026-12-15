"""Build a MobileNet model from the `model:` section of a YAML config.

Supported names: mobilenet_v1, mobilenet_v2, mobilenet_v3_large, mobilenet_v3_small,
mobilenet_v3_large_minimalistic, mobilenet_v3_small_minimalistic.
All models are the Keras ports of Google's slim code in src/models/.

Example config section:
    model:
      name: mobilenet_v2
      width_multiplier: 1.0
      input_size: 224
      num_classes: 1001
"""

import keras

from src.models.mobilenet_v1 import build_mobilenet_v1
from src.models.mobilenet_v2 import build_mobilenet_v2
from src.models.mobilenet_v3 import build_mobilenet_v3

V3_NAME_PREFIX = "mobilenet_v3_"


def build_model(model_config: dict) -> keras.Model:
    """Build the model named in the config.

    Args:
        model_config: Dict with keys name, width_multiplier, input_size, num_classes
            and optionally finegrain_classification_mode (V2/V3).

    Returns:
        Keras model mapping images [B, S, S, 3] in [-1, 1] to logits [B, num_classes].
    """
    name = model_config["name"]
    input_size = model_config["input_size"]
    width_multiplier = model_config["width_multiplier"]
    num_classes = model_config["num_classes"]
    finegrain = model_config.get("finegrain_classification_mode", False)

    if name == "mobilenet_v1":
        return build_mobilenet_v1(input_size, width_multiplier, num_classes)
    if name == "mobilenet_v2":
        return build_mobilenet_v2(input_size, width_multiplier, num_classes, finegrain)
    variant = name.removeprefix(V3_NAME_PREFIX)
    return build_mobilenet_v3(variant, input_size, width_multiplier, num_classes, finegrain)
