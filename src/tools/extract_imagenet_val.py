"""Extract the Hugging Face ImageNet-1k validation parquet files into JPEG folders.

Output layout (the input layout of Google's slim `build_imagenet_data.py`):

    <output_dir>/n01440764/ILSVRC2012_val_00000293.JPEG
    <output_dir>/n01440764/ILSVRC2012_val_00000543.JPEG
    ...

Each HF image path looks like `ILSVRC2012_val_00027555_n01824575.JPEG`; the synset
suffix is dropped so the file name matches the original ImageNet file name.
The image bytes are written unchanged (no re-encoding).

Run:
    conda run -n ml_final python src/tools/extract_imagenet_val.py
"""

import argparse
import re
from pathlib import Path

import pyarrow.parquet as pq

SLIM_DATASETS_DIR = Path("third_party/tf_models/research/slim/datasets")
VAL_FILENAME_PATTERN = re.compile(r"(ILSVRC2012_val_\d{8})")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Namespace with parquet_dir, output_dir and synsets_file.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parquet_dir", type=Path, default=Path("data/imagenet/data"),
                        help="Folder with validation-*.parquet files from ILSVRC/imagenet-1k")
    parser.add_argument("--output_dir", type=Path, default=Path("data/imagenet/val"),
                        help="Folder that receives <synset>/<ILSVRC2012_val_xxxxxxxx>.JPEG")
    parser.add_argument("--synsets_file", type=Path, default=SLIM_DATASETS_DIR / "imagenet_lsvrc_2015_synsets.txt",
                        help="1000 ILSVRC synsets in sorted order; line i is HF label i")
    return parser.parse_args()


def load_synsets(synsets_file: Path) -> list[str]:
    """Load the ILSVRC-2012 synset ids.

    Args:
        synsets_file: Text file with one synset id per line (e.g. n01440764), sorted.

    Returns:
        List of 1000 synset ids; index i is the synset of HF label i.
    """
    return [line.strip() for line in synsets_file.read_text().splitlines() if line.strip()]


def extract_parquet_file(parquet_path: Path, output_dir: Path, synsets: list[str]) -> int:
    """Write every image of one parquet file into its synset folder.

    Args:
        parquet_path: One validation-*.parquet file with columns image{bytes, path} and label (0-999).
        output_dir: Root folder of the synset sub-folders.
        synsets: Synset ids indexed by HF label.

    Returns:
        Number of images written.
    """
    table = pq.read_table(parquet_path)
    image_column = table.column("image").combine_chunks()
    image_bytes_list = image_column.field("bytes").to_pylist()
    image_paths = image_column.field("path").to_pylist()
    labels = table.column("label").to_pylist()

    for image_bytes, hf_path, label in zip(image_bytes_list, image_paths, labels):
        val_name = VAL_FILENAME_PATTERN.search(hf_path).group(1)   # ILSVRC2012_val_00027555
        synset_dir = output_dir / synsets[label]
        synset_dir.mkdir(parents=True, exist_ok=True)
        (synset_dir / f"{val_name}.JPEG").write_bytes(image_bytes)
    return len(labels)


def main() -> None:
    """Extract all validation parquet files and print a summary."""
    args = parse_args()
    synsets = load_synsets(args.synsets_file)
    parquet_paths = sorted(args.parquet_dir.glob("validation-*.parquet"))

    total_images = 0
    for parquet_path in parquet_paths:
        num_images = extract_parquet_file(parquet_path, args.output_dir, synsets)
        total_images += num_images
        print(f"{parquet_path.name}: {num_images} images")

    num_synset_dirs = sum(1 for path in args.output_dir.iterdir() if path.is_dir())
    print(f"Done: {total_images} images in {num_synset_dirs} synset folders under {args.output_dir}")


if __name__ == "__main__":
    main()
