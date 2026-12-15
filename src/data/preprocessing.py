"""Image preprocessing for training and evaluating MobileNet models (TF-Slim Inception style).

Port of slim's `inception_preprocessing.py`, which slim's preprocessing_factory
uses for every MobileNet (V1, V2, V3, EdgeTPU):
https://github.com/tensorflow/models/blob/bdd08ddf6f23b0ee43f18dc3c531b0ca3daff9cd/research/slim/preprocessing/inception_preprocessing.py

- Eval:  uint8 -> float [0, 1] -> central crop 87.5% -> bilinear resize -> scale to [-1, 1].
- Train: uint8 -> float [0, 1] -> random distorted bbox crop -> bilinear resize ->
         random horizontal flip -> color distortion -> scale to [-1, 1].

The resize is TF1's `resize_bilinear(align_corners=False)`, i.e. half_pixel_centers=False.
TF2's `tf.image.resize` uses half-pixel centers and gives slightly different pixels.
"""

import tensorflow as tf

CENTRAL_FRACTION = 0.875
FULL_IMAGE_BBOX = (0.0, 0.0, 1.0, 1.0)


def resize_bilinear_slim(image: tf.Tensor, height: int, width: int) -> tf.Tensor:
    """Resize a 3-D float image using TF1-compatible bilinear interpolation.

    Args:
        image: Float32 RGB image, shape [H, W, 3], values in [0, 1].
        height: Target output height.
        width: Target output width.

    Returns:
        Resized image, shape [height, width, 3], float32, values in [0, 1].
    """
    batched_image = tf.expand_dims(image, 0)                                     # [1, H, W, 3]
    resized_image = tf.raw_ops.ResizeBilinear(images=batched_image, size=[height, width],
                                              align_corners=False,
                                              half_pixel_centers=False)          # [1, height, width, 3]
    return tf.squeeze(resized_image, [0])                                        # [height, width, 3]


def crop_distorted_bounding_box(image: tf.Tensor, min_object_covered: float = 0.1,
                                aspect_ratio_range: tuple[float, float] = (0.75, 1.33),
                                area_range: tuple[float, float] = (0.05, 1.0),
                                max_attempts: int = 100) -> tf.Tensor:
    """Crop a randomly distorted bounding box from an image, matching slim's Inception crop.

    Args:
        image: Float32 RGB image, shape [H, W, 3], values in [0, 1].
        min_object_covered: Minimum fraction of the full-image box covered by the crop.
        aspect_ratio_range: Allowed (min, max) width/height aspect ratio of the crop.
        area_range: Allowed (min, max) fraction of the image area kept by the crop.
        max_attempts: Maximum sampling attempts before falling back to the full image.

    Returns:
        Cropped image, shape [h_crop, w_crop, 3], float32, values in [0, 1].
    """
    default_bbox = tf.constant(FULL_IMAGE_BBOX, dtype=tf.float32, shape=[1, 1, 4])
    bbox_begin, bbox_size, _ = tf.image.sample_distorted_bounding_box(
        tf.shape(image),
        bounding_boxes=default_bbox,
        min_object_covered=min_object_covered,
        aspect_ratio_range=aspect_ratio_range,
        area_range=area_range,
        max_attempts=max_attempts,
        use_image_if_no_bounding_boxes=True,
    )
    cropped_image = tf.slice(image, bbox_begin, bbox_size)                       # [h_crop, w_crop, 3]
    cropped_image.set_shape([None, None, 3])
    return cropped_image


def distort_color(image: tf.Tensor, fast_mode: bool = True) -> tf.Tensor:
    """Apply random photometric color distortions in [0, 1], matching slim's `distort_color`.

    Args:
        image: Float32 RGB image, shape [H, W, 3], values in [0, 1].
        fast_mode: When True, apply only brightness and saturation (slim default);
            when False, also apply random hue and contrast.

    Returns:
        Color-distorted image, shape [H, W, 3], float32, clipped to [0, 1].
    """
    image = tf.image.random_brightness(image, max_delta=32.0 / 255.0)
    image = tf.image.random_saturation(image, lower=0.5, upper=1.5)
    if not fast_mode:
        image = tf.image.random_hue(image, max_delta=0.2)
        image = tf.image.random_contrast(image, lower=0.5, upper=1.5)
    return tf.clip_by_value(image, 0.0, 1.0)


def preprocess_for_eval(image: tf.Tensor, image_size: int, central_fraction: float = CENTRAL_FRACTION) -> tf.Tensor:
    """Prepare one decoded image for evaluation, exactly as slim does.

    Args:
        image: Decoded RGB image, shape [H, W, 3], dtype uint8, values in [0, 255].
        image_size: Output height and width (e.g. 224).
        central_fraction: Fraction of the image kept by the central crop.

    Returns:
        Preprocessed image, shape [image_size, image_size, 3], float32, values in [-1, 1].
    """
    image = tf.image.convert_image_dtype(image, dtype=tf.float32)                 # [H, W, 3] in [0, 1]
    image = tf.image.central_crop(image, central_fraction=central_fraction)      # [0.875 H, 0.875 W, 3]
    image = resize_bilinear_slim(image, image_size, image_size)                  # [S, S, 3] in [0, 1]
    return (image - 0.5) * 2.0                                                   # [S, S, 3] in [-1, 1]


def preprocess_for_train(image: tf.Tensor, image_size: int, fast_mode: bool = True,
                         random_crop: bool = True) -> tf.Tensor:
    """Prepare and augment one decoded image for training, matching slim's Inception pipeline.

    Args:
        image: Decoded RGB image, shape [H, W, 3], dtype uint8, values in [0, 255].
        image_size: Output height and width (e.g. 224).
        fast_mode: Use fast color distortion (brightness + saturation only).
        random_crop: Apply random distorted bounding-box cropping before resizing.

    Returns:
        Augmented image, shape [image_size, image_size, 3], float32, values in [-1, 1].
    """
    image = tf.image.convert_image_dtype(image, dtype=tf.float32)                 # [H, W, 3] in [0, 1]
    if random_crop:
        image = crop_distorted_bounding_box(image)                               # [h_crop, w_crop, 3]
    image = resize_bilinear_slim(image, image_size, image_size)                  # [S, S, 3] in [0, 1]
    image = tf.image.random_flip_left_right(image)
    image = distort_color(image, fast_mode=fast_mode)                            # [S, S, 3] in [0, 1]
    return (image - 0.5) * 2.0                                                   # [S, S, 3] in [-1, 1]
