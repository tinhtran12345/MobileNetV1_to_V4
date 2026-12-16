"""Choose the device (GPU or CPU) TensorFlow runs the model on.

`configure_device` must be called before any model or tensor is created: TensorFlow fixes its visible
devices the first time it initializes them, after which `tf.config.set_visible_devices` raises.
"""

import tensorflow as tf

DEVICE_CHOICES = ("auto", "gpu", "cpu")


def configure_device(device: str) -> str:
    """Make only the requested device visible to TensorFlow; call before building any model.

    Args:
        device: "auto" (GPU if available, else CPU), "gpu" (must have a GPU) or "cpu" (hide all GPUs).

    Returns:
        Name of the device the model will run on, "GPU:0" or "CPU".

    Raises:
        RuntimeError: device == "gpu" but TensorFlow sees no GPU.
    """
    gpus = tf.config.list_physical_devices("GPU")
    if device == "cpu":
        tf.config.set_visible_devices([], "GPU")
        return "CPU"
    if device == "gpu" and not gpus:
        raise RuntimeError("--device gpu, but TensorFlow sees no GPU "
                           "(check the runtime has a GPU and tensorflow[and-cuda] is installed).")
    return "GPU:0" if gpus else "CPU"
