"""MS COCO 2017 datasets for Object Detection and Semantic Segmentation with MobileNet backbones.

Reads the standard COCO 2017 layout in `data/coco/`:
- Images:      data/coco/{train2017,val2017}/*.jpg
- Annotations: data/coco/annotations/instances_{train2017,val2017}.json

Category IDs (non-contiguous 1..90 in COCO JSON) are mapped to contiguous indices 1..80
with 0 reserved for background / padding. Images are preprocessed to float32 in [-1, 1]
to match the MobileNet V1/V2/V3 backbones.
"""

from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from src.data.preprocessing import distort_color, resize_bilinear_slim

NUM_COCO_CLASSES = 81  # 0 = background, 1..80 = COCO object categories


def load_coco_index(coco_dir: Path, split: str) -> tuple[list[dict], dict[int, list[dict]], dict[int, int], list[str]]:
    """Load COCO 2017 image records, per-image annotations, and contiguous category mapping.

    Args:
        coco_dir: Root COCO directory containing `{split}2017/` and `annotations/`.
        split: Dataset split name, `"train"` or `"val"`.

    Returns:
        Tuple of:
        - image_records: List of COCO image dicts (`id`, `file_name`, `width`, `height`).
        - annotations_by_image: Mapping from `image_id` to list of non-crowd annotation dicts.
        - category_id_to_index: Mapping from raw COCO `category_id` to contiguous index in [1, 80].
        - class_names: List of 81 class names where index 0 is `"background"`.
    """
    annotations_path = coco_dir / "annotations" / f"instances_{split}2017.json"
    coco_json = json.loads(annotations_path.read_text())

    sorted_categories = sorted(coco_json["categories"], key=lambda category: category["id"])
    category_id_to_index = {category["id"]: index for index, category in enumerate(sorted_categories, start=1)}
    class_names = ["background"] + [category["name"] for category in sorted_categories]

    annotations_by_image: dict[int, list[dict]] = defaultdict(list)
    for annotation in coco_json["annotations"]:
        if annotation.get("iscrowd", 0) == 0:
            annotations_by_image[annotation["image_id"]].append(annotation)

    image_records = sorted(coco_json["images"], key=lambda record: record["id"])
    return image_records, annotations_by_image, category_id_to_index, class_names


def rasterize_semantic_mask(annotations: list[dict], height: int, width: int,
                            category_id_to_index: dict[int, int]) -> np.ndarray:
    """Rasterize COCO polygon annotations into a single semantic class-ID mask.

    Annotations are painted from largest area to smallest so smaller foreground objects
    stay visible on top of larger overlapping regions.

    Args:
        annotations: List of non-crowd COCO annotation dicts for one image.
        height: Original image height H.
        width: Original image width W.
        category_id_to_index: Mapping from raw COCO `category_id` to contiguous index in [1, 80].

    Returns:
        Semantic mask, shape [H, W], dtype uint8, values in [0, 80] (0 = background).
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    sorted_annotations = sorted(annotations, key=lambda ann: ann.get("area", 0.0), reverse=True)
    for annotation in sorted_annotations:
        class_index = category_id_to_index[annotation["category_id"]]
        for polygon in annotation["segmentation"]:
            points = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)       # [N_pts, 2] (x, y)
            cv2.fillPoly(mask, [np.round(points).astype(np.int32)], int(class_index))
    return mask


class CocoDetectionDataset:
    """Batched MS COCO 2017 dataset for Object Detection.

    Args:
        coco_dir: Root COCO directory containing `{split}2017/` and `annotations/`.
        split: `"train"` or `"val"`.
        image_size: Square model input resolution (e.g. 300 or 320 for SSDLite).
        batch_size: Images per batch.
        max_boxes: Fixed number of box slots per image (padded with zeros, truncated if exceeded).
        is_training: Enable shuffling, random horizontal flip (image + boxes) and color distortion.
        shuffle_buffer: Shuffle buffer size used when `is_training=True`.
        drop_remainder: Drop the final partial batch when `is_training=True`.
        seed: Optional random seed for shuffling.
    """

    def __init__(self, coco_dir: str, split: str, image_size: int, batch_size: int, max_boxes: int = 100,
                 is_training: bool = False, shuffle_buffer: int = 1000, drop_remainder: bool = False,
                 seed: int | None = None):
        self.coco_dir = Path(coco_dir)
        self.split = split
        self.image_dir = self.coco_dir / f"{split}2017"
        self.image_size = image_size
        self.batch_size = batch_size
        self.max_boxes = max_boxes
        self.is_training = is_training
        self.shuffle_buffer = shuffle_buffer
        self.drop_remainder = drop_remainder
        self.seed = seed

        (self.image_records, self.annotations_by_image,
         self.category_id_to_index, self.class_names) = load_coco_index(self.coco_dir, split)

    def __len__(self) -> int:
        """Return the number of images in the selected COCO split."""
        return len(self.image_records)

    def build(self) -> tf.data.Dataset:
        """Build the tf.data pipeline for COCO Object Detection.

        Returns:
            Dataset of (images, targets) where:
            - images: [B, S, S, 3] float32 in [-1, 1]
            - targets["boxes"]: [B, max_boxes, 4] float32 normalized [ymin, xmin, ymax, xmax] in [0, 1]
            - targets["labels"]: [B, max_boxes] int64 in [0, 80] (0 = padding)
            - targets["num_boxes"]: [B] int32 valid box count per image
        """
        indices = np.arange(len(self.image_records), dtype=np.int32)
        dataset = tf.data.Dataset.from_tensor_slices(indices)
        if self.is_training:
            dataset = dataset.shuffle(self.shuffle_buffer, seed=self.seed, reshuffle_each_iteration=True)
        dataset = dataset.map(self.load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        return dataset.batch(self.batch_size, drop_remainder=self.drop_remainder).prefetch(tf.data.AUTOTUNE)

    def load_and_preprocess(self, record_index: tf.Tensor) -> tuple[tf.Tensor, dict[str, tf.Tensor]]:
        """Load one COCO image and its padded detection targets via tf.numpy_function.

        Args:
            record_index: Scalar int32 index into `self.image_records`.

        Returns:
            Tuple of (image [S, S, 3] float32 in [-1, 1], targets dict).
        """
        image_uint8, boxes, labels, num_boxes = tf.numpy_function(
            self.load_sample_numpy,
            [record_index],
            [tf.uint8, tf.float32, tf.int64, tf.int32],
        )
        image_uint8.set_shape([None, None, 3])
        boxes.set_shape([self.max_boxes, 4])                                    # [max_boxes, 4]
        labels.set_shape([self.max_boxes])                                      # [max_boxes]
        num_boxes.set_shape([])

        image = tf.image.convert_image_dtype(image_uint8, dtype=tf.float32)     # [H, W, 3] in [0, 1]
        image = resize_bilinear_slim(image, self.image_size, self.image_size)   # [S, S, 3] in [0, 1]
        if self.is_training:
            image, boxes = self.apply_random_horizontal_flip(image, boxes, num_boxes)
            image = distort_color(image, fast_mode=True)
        image = (image - 0.5) * 2.0                                             # [S, S, 3] in [-1, 1]
        targets = {"boxes": boxes, "labels": labels, "num_boxes": num_boxes}
        return image, targets

    def load_sample_numpy(self, record_index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.int32]:
        """Read one RGB image and build normalized [ymin, xmin, ymax, xmax] boxes and labels.

        Args:
            record_index: Integer index into `self.image_records`.

        Returns:
            Tuple of (image_rgb [H, W, 3] uint8, boxes [max_boxes, 4] float32,
            labels [max_boxes] int64, num_boxes int32).
        """
        record = self.image_records[int(record_index)]
        image_bgr = cv2.imread(str(self.image_dir / record["file_name"]), cv2.IMREAD_COLOR)
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)                  # [H, W, 3] uint8
        height, width = float(record["height"]), float(record["width"])

        boxes = np.zeros((self.max_boxes, 4), dtype=np.float32)
        labels = np.zeros((self.max_boxes,), dtype=np.int64)
        valid_count = 0
        for annotation in self.annotations_by_image[record["id"]]:
            if valid_count >= self.max_boxes:
                break
            x, y, box_w, box_h = annotation["bbox"]
            if box_w <= 0.0 or box_h <= 0.0:
                continue
            ymin = np.clip(y / height, 0.0, 1.0)
            xmin = np.clip(x / width, 0.0, 1.0)
            ymax = np.clip((y + box_h) / height, 0.0, 1.0)
            xmax = np.clip((x + box_w) / width, 0.0, 1.0)
            boxes[valid_count] = (ymin, xmin, ymax, xmax)
            labels[valid_count] = self.category_id_to_index[annotation["category_id"]]
            valid_count += 1

        return image_rgb, boxes, labels, np.int32(valid_count)

    @staticmethod
    def apply_random_horizontal_flip(image: tf.Tensor, boxes: tf.Tensor,
                                     num_boxes: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        """Randomly flip image and valid bounding boxes horizontally with probability 0.5.

        Args:
            image: Float32 RGB image, shape [S, S, 3], values in [0, 1].
            boxes: Padded boxes, shape [max_boxes, 4], [ymin, xmin, ymax, xmax] in [0, 1].
            num_boxes: Scalar int32 count of valid boxes at the front of `boxes`.

        Returns:
            Tuple of (possibly flipped image [S, S, 3], possibly flipped boxes [max_boxes, 4]).
        """
        should_flip = tf.random.uniform([]) < 0.5

        def flip_both() -> tuple[tf.Tensor, tf.Tensor]:
            flipped_image = tf.image.flip_left_right(image)
            ymin, xmin, ymax, xmax = tf.unstack(boxes, axis=-1)                 # each [max_boxes]
            flipped_boxes = tf.stack([ymin, 1.0 - xmax, ymax, 1.0 - xmin], axis=-1)
            valid_mask = tf.sequence_mask(num_boxes, maxlen=tf.shape(boxes)[0])[:, None]
            return flipped_image, tf.where(valid_mask, flipped_boxes, boxes)

        return tf.cond(should_flip, flip_both, lambda: (image, boxes))


class CocoSegmentationDataset:
    """Batched MS COCO 2017 dataset for Semantic Segmentation.

    Args:
        coco_dir: Root COCO directory containing `{split}2017/` and `annotations/`.
        split: `"train"` or `"val"`.
        image_size: Square model input resolution (e.g. 256 or 512 for DeepLabV3 / LR-ASPP).
        batch_size: Images per batch.
        is_training: Enable shuffling, random horizontal flip (image + mask) and color distortion.
        shuffle_buffer: Shuffle buffer size used when `is_training=True`.
        drop_remainder: Drop the final partial batch when `is_training=True`.
        seed: Optional random seed for shuffling.
    """

    def __init__(self, coco_dir: str, split: str, image_size: int, batch_size: int, is_training: bool = False,
                 shuffle_buffer: int = 1000, drop_remainder: bool = False, seed: int | None = None):
        self.coco_dir = Path(coco_dir)
        self.split = split
        self.image_dir = self.coco_dir / f"{split}2017"
        self.image_size = image_size
        self.batch_size = batch_size
        self.is_training = is_training
        self.shuffle_buffer = shuffle_buffer
        self.drop_remainder = drop_remainder
        self.seed = seed

        (self.image_records, self.annotations_by_image,
         self.category_id_to_index, self.class_names) = load_coco_index(self.coco_dir, split)

    def __len__(self) -> int:
        """Return the number of images in the selected COCO split."""
        return len(self.image_records)

    def build(self) -> tf.data.Dataset:
        """Build the tf.data pipeline for COCO Semantic Segmentation.

        Returns:
            Dataset of (images, masks) where:
            - images: [B, S, S, 3] float32 in [-1, 1]
            - masks:  [B, S, S] int32 semantic class IDs in [0, 80] (0 = background)
        """
        indices = np.arange(len(self.image_records), dtype=np.int32)
        dataset = tf.data.Dataset.from_tensor_slices(indices)
        if self.is_training:
            dataset = dataset.shuffle(self.shuffle_buffer, seed=self.seed, reshuffle_each_iteration=True)
        dataset = dataset.map(self.load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        return dataset.batch(self.batch_size, drop_remainder=self.drop_remainder).prefetch(tf.data.AUTOTUNE)

    def load_and_preprocess(self, record_index: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        """Load one COCO image and rasterized semantic mask via tf.numpy_function.

        Args:
            record_index: Scalar int32 index into `self.image_records`.

        Returns:
            Tuple of (image [S, S, 3] float32 in [-1, 1], mask [S, S] int32 in [0, 80]).
        """
        image_uint8, mask_int32 = tf.numpy_function(
            self.load_sample_numpy,
            [record_index],
            [tf.uint8, tf.int32],
        )
        image_uint8.set_shape([None, None, 3])
        mask_int32.set_shape([self.image_size, self.image_size])                # [S, S] int32

        image = tf.image.convert_image_dtype(image_uint8, dtype=tf.float32)     # [H, W, 3] in [0, 1]
        image = resize_bilinear_slim(image, self.image_size, self.image_size)   # [S, S, 3] in [0, 1]
        if self.is_training:
            image, mask_int32 = self.apply_random_horizontal_flip(image, mask_int32)
            image = distort_color(image, fast_mode=True)
        image = (image - 0.5) * 2.0                                             # [S, S, 3] in [-1, 1]
        return image, mask_int32

    def load_sample_numpy(self, record_index: int) -> tuple[np.ndarray, np.ndarray]:
        """Read one RGB image and build its resized semantic segmentation mask.

        Args:
            record_index: Integer index into `self.image_records`.

        Returns:
            Tuple of (image_rgb [H, W, 3] uint8, resized_mask [S, S] int32 in [0, 80]).
        """
        record = self.image_records[int(record_index)]
        image_bgr = cv2.imread(str(self.image_dir / record["file_name"]), cv2.IMREAD_COLOR)
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)                  # [H, W, 3] uint8
        mask_uint8 = rasterize_semantic_mask(
            self.annotations_by_image[record["id"]],
            record["height"],
            record["width"],
            self.category_id_to_index,
        )                                                                       # [H, W] uint8
        resized_mask = cv2.resize(mask_uint8, (self.image_size, self.image_size),
                                  interpolation=cv2.INTER_NEAREST)              # [S, S] uint8
        return image_rgb, resized_mask.astype(np.int32)

    @staticmethod
    def apply_random_horizontal_flip(image: tf.Tensor, mask: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        """Randomly flip image and semantic mask horizontally together with probability 0.5.

        Args:
            image: Float32 RGB image, shape [S, S, 3], values in [0, 1].
            mask: Semantic mask, shape [S, S], dtype int32.

        Returns:
            Tuple of (possibly flipped image [S, S, 3], possibly flipped mask [S, S]).
        """
        should_flip = tf.random.uniform([]) < 0.5

        def flip_both() -> tuple[tf.Tensor, tf.Tensor]:
            flipped_image = tf.image.flip_left_right(image)
            flipped_mask = tf.reverse(mask, axis=[1])                           # [S, S]
            return flipped_image, flipped_mask

        return tf.cond(should_flip, flip_both, lambda: (image, mask))
