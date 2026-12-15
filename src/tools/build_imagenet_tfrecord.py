"""Build ImageNet validation TFRecords in the format read by Google's slim `datasets/imagenet.py`.

Re-implements, for TF2, the validation part of slim's TF1 script
`third_party/tf_models/research/slim/datasets/build_imagenet_data.py`:

- Input:  <image_dir>/<synset>/ILSVRC2012_val_xxxxxxxx.JPEG (from extract_imagenet_val.py)
- Output: <output_dir>/validation-00000-of-00128 ... validation-00127-of-00128
          <output_dir>/labels.txt  ("0:background", "1:tench, Tinca tinca", ...)
- Labels: 1..1000 in sorted synset order; 0 is the unused background class (1001-way checkpoints).
- Files are shuffled with random.seed(12345) as in slim, then split into contiguous shards.
- The original JPEG bytes are stored unchanged.
- Bounding-box fields are written empty: slim's eval preprocessing does not use them.

Run:
    conda run -n ml_final python src/tools/build_imagenet_tfrecord.py
"""

import argparse
import random
from pathlib import Path

import tensorflow as tf

SLIM_DATASETS_DIR = Path("third_party/tf_models/research/slim/datasets")
SHUFFLE_SEED = 12345


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Namespace with image_dir, output_dir, synsets_file, metadata_file and num_shards.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image_dir", type=Path, default=Path("data/imagenet/val"),
                        help="Folder with <synset>/<ILSVRC2012_val_xxxxxxxx>.JPEG")
    parser.add_argument("--output_dir", type=Path, default=Path("data/imagenet/tfrecord"),
                        help="Folder that receives validation-*-of-* shards and labels.txt")
    parser.add_argument("--synsets_file", type=Path, default=SLIM_DATASETS_DIR / "imagenet_lsvrc_2015_synsets.txt",
                        help="1000 ILSVRC synsets in sorted order")
    parser.add_argument("--metadata_file", type=Path, default=SLIM_DATASETS_DIR / "imagenet_metadata.txt",
                        help="Tab-separated synset -> human-readable name for all ImageNet synsets")
    parser.add_argument("--num_shards", type=int, default=128,
                        help="Number of TFRecord shards (slim default for validation: 128)")
    return parser.parse_args()


def load_synset_to_human(metadata_file: Path) -> dict[str, str]:
    """Load the synset -> human-readable name table.

    Args:
        metadata_file: Lines like "n02119022<TAB>red fox, Vulpes vulpes".

    Returns:
        Dict from synset id to human-readable name.
    """
    synset_to_human = {}
    for line in metadata_file.read_text().splitlines():
        synset, human_name = line.split("\t", 1)
        synset_to_human[synset] = human_name.strip()
    return synset_to_human


def collect_image_records(image_dir: Path, synsets: list[str]) -> list[tuple[Path, str, int]]:
    """List every validation image with its synset and slim label, shuffled as in slim.

    Args:
        image_dir: Root folder of the synset sub-folders.
        synsets: 1000 synset ids in sorted order; synsets[i] gets slim label i + 1.

    Returns:
        Shuffled list of (image_path, synset, label) with label in [1, 1000].
    """
    image_records = []
    for label_index, synset in enumerate(synsets, start=1):
        for image_path in sorted((image_dir / synset).glob("*.JPEG")):
            image_records.append((image_path, synset, label_index))

    shuffled_order = list(range(len(image_records)))
    random.seed(SHUFFLE_SEED)
    random.shuffle(shuffled_order)
    return [image_records[i] for i in shuffled_order]


def convert_to_example(image_path: Path, synset: str, label: int, human_name: str) -> tf.train.Example:
    """Build one tf.train.Example with the field names of slim's build_imagenet_data.py.

    Args:
        image_path: JPEG file; its bytes are stored unchanged in image/encoded.
        synset: Synset id of the image, e.g. n01440764.
        label: Class index in [1, 1000] (0 = background, unused).
        human_name: Human-readable class name, e.g. "tench, Tinca tinca".

    Returns:
        Serializable Example proto.
    """
    image_bytes = image_path.read_bytes()
    height, width, _ = tf.image.extract_jpeg_shape(image_bytes).numpy()   # [3] -> H, W, C

    def to_bytes_feature(value: bytes) -> tf.train.Feature:
        return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))

    def to_int64_feature(values: list[int]) -> tf.train.Feature:
        return tf.train.Feature(int64_list=tf.train.Int64List(value=values))

    def to_float_feature(values: list[float]) -> tf.train.Feature:
        return tf.train.Feature(float_list=tf.train.FloatList(value=values))

    feature = {
        "image/height": to_int64_feature([int(height)]),
        "image/width": to_int64_feature([int(width)]),
        "image/colorspace": to_bytes_feature(b"RGB"),
        "image/channels": to_int64_feature([3]),
        "image/class/label": to_int64_feature([label]),
        "image/class/synset": to_bytes_feature(synset.encode()),
        "image/class/text": to_bytes_feature(human_name.encode()),
        "image/object/bbox/xmin": to_float_feature([]),
        "image/object/bbox/xmax": to_float_feature([]),
        "image/object/bbox/ymin": to_float_feature([]),
        "image/object/bbox/ymax": to_float_feature([]),
        "image/object/bbox/label": to_int64_feature([]),
        "image/format": to_bytes_feature(b"JPEG"),
        "image/filename": to_bytes_feature(image_path.name.encode()),
        "image/encoded": to_bytes_feature(image_bytes),
    }
    return tf.train.Example(features=tf.train.Features(feature=feature))


def write_shards(image_records: list[tuple[Path, str, int]], synset_to_human: dict[str, str],
                 output_dir: Path, num_shards: int) -> None:
    """Write the records into contiguous TFRecord shards named validation-XXXXX-of-NNNNN.

    Args:
        image_records: Shuffled (image_path, synset, label) tuples.
        synset_to_human: Synset id -> human-readable name.
        output_dir: Folder for the shards.
        num_shards: Number of shards.
    """
    shard_bounds = [round(i * len(image_records) / num_shards) for i in range(num_shards + 1)]
    for shard_index in range(num_shards):
        shard_path = output_dir / f"validation-{shard_index:05d}-of-{num_shards:05d}"
        shard_records = image_records[shard_bounds[shard_index]:shard_bounds[shard_index + 1]]
        with tf.io.TFRecordWriter(str(shard_path)) as writer:
            for image_path, synset, label in shard_records:
                example = convert_to_example(image_path, synset, label, synset_to_human[synset])
                writer.write(example.SerializeToString())
        if (shard_index + 1) % 16 == 0:
            print(f"Wrote {shard_index + 1}/{num_shards} shards")


def write_label_file(synsets: list[str], synset_to_human: dict[str, str], output_dir: Path) -> None:
    """Write labels.txt in slim's dataset_utils format so slim does not download it.

    Args:
        synsets: 1000 synset ids in sorted order.
        synset_to_human: Synset id -> human-readable name.
        output_dir: Folder for labels.txt.
    """
    label_lines = ["0:background"] + [f"{i}:{synset_to_human[s]}" for i, s in enumerate(synsets, start=1)]
    (output_dir / "labels.txt").write_text("\n".join(label_lines) + "\n")


def main() -> None:
    """Build the validation shards and labels.txt."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    synsets = [line.strip() for line in args.synsets_file.read_text().splitlines() if line.strip()]
    synset_to_human = load_synset_to_human(args.metadata_file)
    image_records = collect_image_records(args.image_dir, synsets)
    print(f"Found {len(image_records)} images across {len(synsets)} synsets")

    write_shards(image_records, synset_to_human, args.output_dir, args.num_shards)
    write_label_file(synsets, synset_to_human, args.output_dir)
    print(f"Done: {args.num_shards} shards and labels.txt in {args.output_dir}")


if __name__ == "__main__":
    main()
