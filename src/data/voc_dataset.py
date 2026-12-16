"""PASCAL VOC 2012 + SBD semantic segmentation dataset (21 classes, label 255 = void / boundary, ignored).

Reads the layout written by `src/tools/download_pascal_voc.py`:
- Images: <voc_dir>/VOCdevkit/VOC2012/JPEGImages/<image_id>.jpg (at most 500 x 500)
- Masks:  <voc_dir>/SegmentationClassAug/<image_id>.png, single-channel uint8 in {0..20, 255}
- Splits: <voc_dir>/{trainaug,train,val}.txt (10,582 / 1,464 / 1,449 image IDs; trainaug and val are disjoint)

The pipeline is pure TensorFlow (tf.io file reads and JPEG / PNG decoding). Images are returned in [-1, 1]
like the rest of the project; masks as int32 class IDs.
"""

from pathlib import Path

import tensorflow as tf

from src.data.preprocessing import distort_color

NUM_VOC_CLASSES = 21   # 0 = background, 1..20 = object classes
IGNORE_LABEL = 255     # object boundaries / void in VOC masks, and padding added by this pipeline
VOC_CLASS_NAMES = (
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor",
)


def pad_to_size(image: tf.Tensor, height: tf.Tensor | int, width: tf.Tensor | int,
                pad_value: float | int) -> tf.Tensor:
    """Pad an image or mask at the bottom / right up to (height, width) with a constant.

    Args:
        image: Tensor [h, w, C] with h <= height and w <= width.
        height: Target height.
        width: Target width.
        pad_value: Constant written into the padded area (cast to the tensor's dtype).

    Returns:
        Padded tensor [height, width, C]; the input occupies the top-left [h, w] corner.
    """
    image_height, image_width = tf.shape(image)[0], tf.shape(image)[1]
    paddings = [[0, height - image_height], [0, width - image_width], [0, 0]]
    return tf.pad(image, paddings, constant_values=tf.cast(pad_value, image.dtype))


class VocSegmentationDataset:
    """Batched PASCAL VOC 2012 (+ SBD) dataset for semantic segmentation.

    Training samples are augmented DeepLab-style: random rescale of the original image by a factor in
    [min_scale, max_scale], padding up to `image_size` (image gray, mask `IGNORE_LABEL`), random
    `image_size` x `image_size` crop, random horizontal flip and color distortion.

    Evaluation samples keep the original resolution: image and mask are only padded at the bottom / right
    to `image_size` x `image_size` (mask padding = `IGNORE_LABEL`), so the argmax of the model output can be
    compared with the padded mask directly and the padding never counts. `image_size` must therefore be at
    least the largest VOC image side (500).

    Args:
        voc_dir: Root folder from `download_pascal_voc.py` (contains VOCdevkit/, SegmentationClassAug/, *.txt).
        split: Split file name without `.txt`: `"trainaug"`, `"train"` or `"val"`.
        image_size: Square model input resolution S (e.g. 512).
        batch_size: Images per batch.
        is_training: True builds the augmented training pipeline, False the evaluation pipeline.
        min_scale: Smallest random rescale factor (training only).
        max_scale: Largest random rescale factor (training only).
        shuffle_buffer: Shuffle buffer size used when `is_training=True`.
        drop_remainder: Drop the final partial batch.
        repeat: Repeat the dataset forever (training with a fixed number of steps).
        max_images: Use only the first `max_images` image IDs of the split (None = all), for quick tests.
        seed: Optional random seed for shuffling.
    """

    def __init__(self, voc_dir: str, split: str, image_size: int, batch_size: int, is_training: bool = False,
                 min_scale: float = 0.5, max_scale: float = 2.0, shuffle_buffer: int = 2000,
                 drop_remainder: bool = False, repeat: bool = False, max_images: int | None = None,
                 seed: int | None = None):
        self.voc_dir = Path(voc_dir)
        self.split = split
        self.image_size = image_size
        self.batch_size = batch_size
        self.is_training = is_training
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.shuffle_buffer = shuffle_buffer
        self.drop_remainder = drop_remainder
        self.repeat = repeat
        self.seed = seed
        self.class_names = VOC_CLASS_NAMES

        split_ids = (self.voc_dir / f"{split}.txt").read_text().split()
        self.image_ids = split_ids[:max_images]
        self.image_paths = [str(self.voc_dir / "VOCdevkit" / "VOC2012" / "JPEGImages" / f"{image_id}.jpg")
                            for image_id in self.image_ids]
        self.mask_paths = [str(self.voc_dir / "SegmentationClassAug" / f"{image_id}.png")
                           for image_id in self.image_ids]

    def __len__(self) -> int:
        """Return the number of images used from the selected split."""
        return len(self.image_ids)

    def build(self) -> tf.data.Dataset:
        """Build the tf.data pipeline.

        Returns:
            Dataset of (images, masks):
            - images: [B, S, S, 3] float32 in [-1, 1]
            - masks:  [B, S, S] int32 in [0, 20] or 255 (void / padding, ignored)
            In evaluation mode each image sits at the top-left of its S x S input at original resolution.
        """
        dataset = tf.data.Dataset.from_tensor_slices((self.image_paths, self.mask_paths))
        if self.is_training:
            dataset = dataset.shuffle(self.shuffle_buffer, seed=self.seed, reshuffle_each_iteration=True)
        if self.repeat:
            dataset = dataset.repeat()
        load_sample = self.load_train_sample if self.is_training else self.load_eval_sample
        dataset = dataset.map(load_sample, num_parallel_calls=tf.data.AUTOTUNE)
        dataset = dataset.batch(self.batch_size, drop_remainder=self.drop_remainder)
        return dataset.prefetch(tf.data.AUTOTUNE)

    @staticmethod
    def read_sample(image_path: tf.Tensor, mask_path: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        """Read and decode one JPEG image and its PNG mask.

        Args:
            image_path: Scalar string tensor, path to the JPEG image.
            mask_path: Scalar string tensor, path to the single-channel PNG mask.

        Returns:
            Tuple of (image [H, W, 3] float32 in [0, 1], mask [H, W, 1] int32 in [0, 20] or 255).
        """
        image_uint8 = tf.io.decode_jpeg(tf.io.read_file(image_path), channels=3)   # [H, W, 3] uint8
        mask_uint8 = tf.io.decode_png(tf.io.read_file(mask_path), channels=1)      # [H, W, 1] uint8
        image = tf.image.convert_image_dtype(image_uint8, dtype=tf.float32)        # [H, W, 3] in [0, 1]
        return image, tf.cast(mask_uint8, tf.int32)

    def load_train_sample(self, image_path: tf.Tensor, mask_path: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        """Load one augmented training sample (random scale, pad, crop, flip, color distortion).

        Args:
            image_path: Scalar string tensor, path to the JPEG image.
            mask_path: Scalar string tensor, path to the PNG mask.

        Returns:
            Tuple of (image [S, S, 3] float32 in [-1, 1], mask [S, S] int32 in [0, 20] or 255).
        """
        image, mask = self.read_sample(image_path, mask_path)                      # [H, W, 3], [H, W, 1]
        original_size = tf.cast(tf.shape(mask)[:2], tf.float32)                   # [2] (H, W)
        scale = tf.random.uniform([], self.min_scale, self.max_scale)
        scaled_size = tf.cast(tf.round(original_size * scale), tf.int32)          # [2] (h, w)
        image = tf.image.resize(image, scaled_size, method="bilinear")            # [h, w, 3]
        mask = tf.image.resize(mask, scaled_size, method="nearest")               # [h, w, 1]

        padded_height = tf.maximum(scaled_size[0], self.image_size)
        padded_width = tf.maximum(scaled_size[1], self.image_size)
        image = pad_to_size(image, padded_height, padded_width, pad_value=0.5)    # [h', w', 3], gray -> 0 in [-1, 1]
        mask = pad_to_size(mask, padded_height, padded_width, pad_value=IGNORE_LABEL)      # [h', w', 1]

        image_and_mask = tf.concat([image, tf.cast(mask, tf.float32)], axis=-1)           # [h', w', 4]
        image_and_mask = tf.image.random_crop(image_and_mask, [self.image_size, self.image_size, 4])
        image_and_mask = tf.image.random_flip_left_right(image_and_mask)                  # [S, S, 4]
        image = distort_color(image_and_mask[..., :3], fast_mode=True)                    # [S, S, 3] in [0, 1]
        mask = tf.cast(image_and_mask[..., 3], tf.int32)                                  # [S, S]
        image = (image - 0.5) * 2.0                                                       # [S, S, 3] in [-1, 1]
        return image, mask

    def load_eval_sample(self, image_path: tf.Tensor, mask_path: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        """Load one evaluation sample at original resolution, padded to S x S.

        Args:
            image_path: Scalar string tensor, path to the JPEG image.
            mask_path: Scalar string tensor, path to the PNG mask.

        Returns:
            Tuple of (image [S, S, 3] float32 in [-1, 1], mask [S, S] int32 in [0, 20] or 255).
        """
        image, mask = self.read_sample(image_path, mask_path)                      # [H, W, 3], [H, W, 1]
        image = pad_to_size(image, self.image_size, self.image_size, pad_value=0.5)         # [S, S, 3]
        mask = pad_to_size(mask, self.image_size, self.image_size, pad_value=IGNORE_LABEL)  # [S, S, 1]
        image = (image - 0.5) * 2.0                                                # [S, S, 3] in [-1, 1]
        return image, mask[..., 0]
