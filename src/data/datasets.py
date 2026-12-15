"""ImageNet (ILSVRC-2012) validation and training datasets for MobileNet models.

Two interchangeable sources hold the images and labels:
- "tfrecord": slim TFRecord shards (validation-*-of-* or train-*-of-*), the format read by
  slim's datasets/imagenet.py (built by src/tools/build_imagenet_tfrecord.py).
  https://github.com/tensorflow/models/blob/bdd08ddf6f23b0ee43f18dc3c531b0ca3daff9cd/research/slim/datasets/imagenet.py
- "jpeg": <split_dir>/<synset>/*.JPEG folders (built by src/tools/extract_imagenet_val.py).

Labels follow slim: 1..1000 in sorted synset order, 0 = background (Google's 1001-class checkpoints).
`label_offset` is subtracted from every label, as slim's --labels_offset flag does
(use 1 for a 1000-class model).
"""

from pathlib import Path

import tensorflow as tf

from src.data.preprocessing import CENTRAL_FRACTION, preprocess_for_eval, preprocess_for_eval_timm, preprocess_for_train

NUM_VALIDATION_IMAGES = 50000
NUM_TRAIN_IMAGES = 1281167
SLIM_FEATURE_KEYS = {
    "image/encoded": tf.io.FixedLenFeature((), tf.string),
    "image/class/label": tf.io.FixedLenFeature([], tf.int64),
}


def parse_slim_example(serialized_example: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """Parse one slim ImageNet tf.train.Example.

    Args:
        serialized_example: Serialized Example proto, shape [] string.

    Returns:
        encoded_jpeg [] string and label [] int64 in [1, 1000].
    """
    features = tf.io.parse_single_example(serialized_example, SLIM_FEATURE_KEYS)
    return features["image/encoded"], features["image/class/label"]


def collect_synset_jpeg_paths(jpeg_dir: Path) -> tuple[list[str], list[int]]:
    """Collect sorted (image_path, slim_label) pairs from <jpeg_dir>/<synset>/*.JPEG.

    Args:
        jpeg_dir: Root directory containing one sub-folder per synset.

    Returns:
        Tuple of (image_paths, labels) where labels are 1-based slim indices in sorted synset order.
    """
    synset_dirs = sorted(path for path in jpeg_dir.iterdir() if path.is_dir())
    image_paths, labels = [], []
    for label, synset_dir in enumerate(synset_dirs, start=1):
        for image_path in sorted(synset_dir.glob("*.JPEG")):
            image_paths.append(str(image_path))
            labels.append(label)
    return image_paths, labels


class ImageNetValDataset:
    """Batched, preprocessed ImageNet validation set from TFRecord shards or JPEG folders.

    Args:
        source: "tfrecord" or "jpeg".
        tfrecord_dir: Folder with validation-*-of-* shards (used when source == "tfrecord").
        jpeg_dir: Folder with <synset>/*.JPEG sub-folders (used when source == "jpeg").
        image_size: Model input resolution (e.g. 224).
        batch_size: Images per batch.
        label_offset: Value subtracted from the slim labels (0 for 1001 classes, 1 for 1000 classes).
        preprocessing: "slim" (slim Inception eval crop, default) or "timm" (`preprocess_for_eval_timm`,
            for timm-trained weights); both return images in [-1, 1].
        crop_pct: timm center-crop fraction (used when preprocessing == "timm").
        interpolation: timm resize method (used when preprocessing == "timm").
    """

    def __init__(self, source: str, tfrecord_dir: str, jpeg_dir: str, image_size: int, batch_size: int,
                 label_offset: int = 0, preprocessing: str = "slim", crop_pct: float = CENTRAL_FRACTION,
                 interpolation: str = "bicubic"):
        self.source = source
        self.tfrecord_dir = Path(tfrecord_dir)
        self.jpeg_dir = Path(jpeg_dir)
        self.image_size = image_size
        self.batch_size = batch_size
        self.label_offset = label_offset
        self.preprocessing = preprocessing
        self.crop_pct = crop_pct
        self.interpolation = interpolation

    def __len__(self) -> int:
        """Return the number of validation images (50,000)."""
        return NUM_VALIDATION_IMAGES

    def build(self) -> tf.data.Dataset:
        """Build the deterministic tf.data pipeline (fixed order, no shuffling).

        Returns:
            Dataset of (images, labels): images [B, S, S, 3] float32 in [-1, 1],
            labels [B] int64 in [1 - label_offset, 1000 - label_offset].
        """
        if self.source == "tfrecord":
            encoded_dataset = self.read_tfrecord_examples()
        else:
            encoded_dataset = self.read_jpeg_files()
        dataset = encoded_dataset.map(self.decode_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        dataset = dataset.batch(self.batch_size).prefetch(tf.data.AUTOTUNE)
        options = tf.data.Options()
        options.deterministic = True
        return dataset.with_options(options)

    def read_tfrecord_examples(self) -> tf.data.Dataset:
        """Read (JPEG bytes, slim label) pairs from the TFRecord shards in deterministic order.

        Returns:
            Dataset of (encoded_jpeg [] string, label [] int64 in [1, 1000]).
        """
        shard_paths = sorted(str(path) for path in self.tfrecord_dir.glob("validation-*-of-*"))
        records = tf.data.TFRecordDataset(shard_paths, num_parallel_reads=1)
        return records.map(parse_slim_example, num_parallel_calls=tf.data.AUTOTUNE)

    def read_jpeg_files(self) -> tf.data.Dataset:
        """Read (JPEG bytes, slim label) pairs from the synset folders.

        Synset folders are sorted, so folder i gets slim label i + 1 (same as the TFRecords).

        Returns:
            Dataset of (encoded_jpeg [] string, label [] int64 in [1, 1000]).
        """
        image_paths, labels = collect_synset_jpeg_paths(self.jpeg_dir)
        path_dataset = tf.data.Dataset.from_tensor_slices((image_paths, tf.constant(labels, dtype=tf.int64)))
        return path_dataset.map(lambda path, label: (tf.io.read_file(path), label),
                                num_parallel_calls=tf.data.AUTOTUNE)

    def decode_and_preprocess(self, encoded_jpeg: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        """Decode one JPEG, apply slim's (or timm's) eval preprocessing and shift the label.

        Args:
            encoded_jpeg: JPEG bytes, shape [] string.
            label: Slim label, shape [] int64 in [1, 1000].

        Returns:
            image [S, S, 3] float32 in [-1, 1] and label [] int64 minus label_offset.
        """
        if self.preprocessing == "timm":
            # PIL decodes with libjpeg's accurate integer IDCT; TF's default is the fast IDCT.
            image = tf.io.decode_jpeg(encoded_jpeg, channels=3, dct_method="INTEGER_ACCURATE")  # [H, W, 3] uint8
            image = preprocess_for_eval_timm(image, self.image_size, self.crop_pct, self.interpolation)
            return image, label - self.label_offset
        image = tf.io.decode_jpeg(encoded_jpeg, channels=3)                     # [H, W, 3] uint8
        image = preprocess_for_eval(image, self.image_size)                     # [S, S, 3] float32
        return image, label - self.label_offset


class ImageNetTrainDataset:
    """Shuffled, augmented ImageNet training set from TFRecord shards or JPEG folders.

    Args:
        source: "tfrecord" or "jpeg".
        tfrecord_dir: Folder with train-*-of-* shards (used when source == "tfrecord").
        jpeg_dir: Folder with <synset>/*.JPEG sub-folders (used when source == "jpeg").
        image_size: Model input resolution (e.g. 224).
        batch_size: Images per batch.
        label_offset: Value subtracted from the slim labels (0 for 1001 classes, 1 for 1000 classes).
        shuffle_buffer: Buffer size for shuffling samples.
        fast_mode: Use fast color distortion in `preprocess_for_train`.
        random_crop: Apply random distorted bounding-box crop in `preprocess_for_train`.
        drop_remainder: Drop the final partial batch to keep static batch shape [B, S, S, 3].
        seed: Optional random seed for shuffling.
    """

    def __init__(self, source: str, tfrecord_dir: str, jpeg_dir: str, image_size: int, batch_size: int,
                 label_offset: int = 0, shuffle_buffer: int = 10000, fast_mode: bool = True,
                 random_crop: bool = True, drop_remainder: bool = True, seed: int | None = None):
        self.source = source
        self.tfrecord_dir = Path(tfrecord_dir)
        self.jpeg_dir = Path(jpeg_dir)
        self.image_size = image_size
        self.batch_size = batch_size
        self.label_offset = label_offset
        self.shuffle_buffer = shuffle_buffer
        self.fast_mode = fast_mode
        self.random_crop = random_crop
        self.drop_remainder = drop_remainder
        self.seed = seed

    def __len__(self) -> int:
        """Return the number of ImageNet training images (1,281,167)."""
        return NUM_TRAIN_IMAGES

    def build(self) -> tf.data.Dataset:
        """Build the shuffled, augmented tf.data pipeline for training.

        Returns:
            Dataset of (images, labels): images [B, S, S, 3] float32 in [-1, 1],
            labels [B] int64 in [1 - label_offset, 1000 - label_offset].
        """
        if self.source == "tfrecord":
            encoded_dataset = self.read_tfrecord_examples()
        else:
            encoded_dataset = self.read_jpeg_files()
        dataset = encoded_dataset.shuffle(self.shuffle_buffer, seed=self.seed, reshuffle_each_iteration=True)
        dataset = dataset.map(self.decode_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        return dataset.batch(self.batch_size, drop_remainder=self.drop_remainder).prefetch(tf.data.AUTOTUNE)

    def read_tfrecord_examples(self) -> tf.data.Dataset:
        """Read (JPEG bytes, slim label) pairs from shuffled train TFRecord shards.

        Returns:
            Dataset of (encoded_jpeg [] string, label [] int64 in [1, 1000]).
        """
        shard_paths = sorted(str(path) for path in self.tfrecord_dir.glob("train-*-of-*"))
        shard_dataset = tf.data.Dataset.from_tensor_slices(shard_paths)
        shard_dataset = shard_dataset.shuffle(len(shard_paths), seed=self.seed, reshuffle_each_iteration=True)
        records = shard_dataset.interleave(tf.data.TFRecordDataset, cycle_length=tf.data.AUTOTUNE,
                                           num_parallel_calls=tf.data.AUTOTUNE, deterministic=False)
        return records.map(parse_slim_example, num_parallel_calls=tf.data.AUTOTUNE)

    def read_jpeg_files(self) -> tf.data.Dataset:
        """Read (JPEG bytes, slim label) pairs from synset folders.

        Returns:
            Dataset of (encoded_jpeg [] string, label [] int64 in [1, 1000]).
        """
        image_paths, labels = collect_synset_jpeg_paths(self.jpeg_dir)
        path_dataset = tf.data.Dataset.from_tensor_slices((image_paths, tf.constant(labels, dtype=tf.int64)))
        return path_dataset.map(lambda path, label: (tf.io.read_file(path), label),
                                num_parallel_calls=tf.data.AUTOTUNE)

    def decode_and_preprocess(self, encoded_jpeg: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        """Decode one JPEG, apply slim's train preprocessing and shift the label.

        Args:
            encoded_jpeg: JPEG bytes, shape [] string.
            label: Slim label, shape [] int64 in [1, 1000].

        Returns:
            image [S, S, 3] float32 in [-1, 1] and label [] int64 minus label_offset.
        """
        image = tf.io.decode_jpeg(encoded_jpeg, channels=3)                     # [H, W, 3] uint8
        image = preprocess_for_train(image, self.image_size, fast_mode=self.fast_mode,
                                     random_crop=self.random_crop)              # [S, S, 3] float32
        return image, label - self.label_offset
