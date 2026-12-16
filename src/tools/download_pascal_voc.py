"""Download and prepare PASCAL VOC 2012 + SBD (`trainaug`, 10,582 train / 1,449 val, 21 classes).

Builds the standard DeepLab / MobileNet semantic segmentation benchmark in `<output_dir>/`:
1. Official PASCAL VOC 2012 (`VOCtrainval_11-May-2012.tar`, MD5 `6cd6e144f989b92b3379bac3b3de84fd`):
   1,464 `train` + 1,449 `val` color-paletted PNG masks (`0..20`, `255` = void / boundary).
2. Semantic Boundaries Dataset (`benchmark.tgz`, Hariharan et al., ICCV 2011,
   MD5 `82b4d87ceb2ed10f6038a1cba92111cb`): 8,498 `train` + 2,857 `val` MATLAB `.mat` masks (`0..20`).
3. Merged `SegmentationClassAug/*.png` (single-channel `uint8` grayscale PNGs, values in `{0..20, 255}`):
   - Official VOC 2012 masks take precedence whenever an image is annotated in both VOC and SBD.
   - `trainaug.txt`: `(VOC_train U SBD_train U SBD_val) - VOC_val` = 10,582 image IDs (disjoint from `val.txt`).
   - `train.txt`:    1,464 official VOC 2012 training image IDs.
   - `val.txt`:      1,449 official VOC 2012 validation image IDs.

Output layout:
    data/pascal_voc/
    ├── VOCdevkit/VOC2012/JPEGImages/<image_id>.jpg
    ├── SegmentationClassAug/<image_id>.png
    ├── trainaug.txt   (10,582 IDs)
    ├── train.txt      (1,464 IDs)
    └── val.txt        (1,449 IDs)

Run (from the project root, works identically on local machine, lab server, or Google Colab):
    conda run -n ml_final python -m src.tools.download_pascal_voc
    conda run -n ml_final python -m src.tools.download_pascal_voc --cleanup_archives --prune_unused
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import os
import shutil
import tarfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
import scipy.io

VOC2012_FILENAME = "VOCtrainval_11-May-2012.tar"
VOC2012_MD5 = "6cd6e144f989b92b3379bac3b3de84fd"
VOC2012_MIRRORS = (
    "https://huggingface.co/Peyiloo/peyiloo/resolve/main/VOCtrainval_11-May-2012.tar",
    "http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar",
    "https://dataset.bj.bcebos.com/voc/VOCtrainval_11-May-2012.tar",
)

SBD_FILENAME = "benchmark.tgz"
SBD_MD5 = "82b4d87ceb2ed10f6038a1cba92111cb"
SBD_MIRRORS = (
    "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/semantic_contours/benchmark.tgz",
)

DOWNLOAD_CHUNK_BYTES = 1024 * 1024          # 1 MiB streaming buffer
RANGE_SEGMENT_BYTES = 16 * 1024 * 1024      # 16 MiB per parallel HTTP range request
DEFAULT_DOWNLOAD_WORKERS = 16
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) PASCAL-VOC-Downloader/1.0"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for downloading and preparing PASCAL VOC 2012 + SBD.

    Returns:
        Namespace with `output_dir`, `num_workers`, `cleanup_archives`, and `prune_unused`.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output_dir", type=Path, default=Path("data/pascal_voc"),
                        help="Target directory for VOCdevkit, benchmark_RELEASE, and SegmentationClassAug")
    parser.add_argument("--num_workers", type=int, default=DEFAULT_DOWNLOAD_WORKERS,
                        help="Parallel HTTP range connections for multi-stream downloads")
    parser.add_argument("--cleanup_archives", action="store_true",
                        help="Delete downloaded .tar / .tgz archives after extraction to save ~3.2 GB disk space")
    parser.add_argument("--prune_unused", action="store_true",
                        help="Remove SBD intermediates, non-segmentation VOC folders, and unused JPEGs (~5.2 GB saved)")
    return parser.parse_args()


def compute_file_md5(file_path: Path) -> str:
    """Compute the hexadecimal MD5 digest of a file on disk.

    Args:
        file_path: Path to an existing file.

    Returns:
        Lowercase 32-character hexadecimal MD5 string.
    """
    md5_hasher = hashlib.md5()
    with file_path.open("rb") as file_handle:
        while chunk := file_handle.read(DOWNLOAD_CHUNK_BYTES * 4):
            md5_hasher.update(chunk)
    return md5_hasher.hexdigest()


def probe_http_range_support(url: str, timeout_seconds: int = 30) -> tuple[int, bool]:
    """Check whether `url` supports HTTP 206 byte-range requests and obtain its total byte size.

    Args:
        url: Remote HTTP/HTTPS URL.
        timeout_seconds: Socket timeout in seconds.

    Returns:
        Tuple of `(total_bytes, supports_range)`. `total_bytes` is 0 if unknown.
    """
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Range": "bytes=0-0"})
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        content_range = response.headers.get("Content-Range", "")
        if response.getcode() == 206 and "/" in content_range:
            total_size_str = content_range.rsplit("/", 1)[-1].strip()
            if total_size_str.isdigit():
                return int(total_size_str), True
        content_length = response.headers.get("Content-Length", "0")
        return (int(content_length) if content_length.isdigit() else 0), False


def download_range_segment(url: str, file_descriptor: int, start_byte: int, end_byte: int,
                           timeout_seconds: int = 60, max_attempts: int = 3) -> int:
    """Download an inclusive byte range `[start_byte, end_byte]` into `file_descriptor` via `os.pwrite`.

    Args:
        url: Remote HTTP/HTTPS URL supporting byte ranges.
        file_descriptor: Open POSIX file descriptor for positional writes.
        start_byte: First byte offset (inclusive).
        end_byte: Last byte offset (inclusive).
        timeout_seconds: Socket read timeout in seconds.
        max_attempts: Retry attempts on transient socket timeouts.

    Returns:
        Number of bytes written (`end_byte - start_byte + 1`).
    """
    expected_length = end_byte - start_byte + 1
    for attempt in range(1, max_attempts + 1):
        try:
            headers = {"User-Agent": USER_AGENT, "Range": f"bytes={start_byte}-{end_byte}"}
            request = urllib.request.Request(url, headers=headers)
            write_offset = start_byte
            with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
                while chunk := response.read(DOWNLOAD_CHUNK_BYTES):
                    os.pwrite(file_descriptor, chunk, write_offset)
                    write_offset += len(chunk)
            if write_offset - start_byte == expected_length:
                return expected_length
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt == max_attempts:
                raise
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"Incomplete range download for bytes {start_byte}-{end_byte}")


def download_parallel_ranges(url: str, destination_path: Path, total_bytes: int, num_workers: int) -> None:
    """Download `url` across `num_workers` parallel HTTP 206 range streams.

    Args:
        url: Source HTTP/HTTPS URL supporting byte ranges.
        destination_path: Final file path written atomically once all segments complete.
        total_bytes: Total file size in bytes.
        num_workers: Maximum concurrent HTTP connections.
    """
    partial_path = destination_path.with_suffix(destination_path.suffix + ".part")
    segments: list[tuple[int, int]] = []
    for start_byte in range(0, total_bytes, RANGE_SEGMENT_BYTES):
        end_byte = min(start_byte + RANGE_SEGMENT_BYTES - 1, total_bytes - 1)
        segments.append((start_byte, end_byte))

    file_descriptor = os.open(str(partial_path), os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o644)
    try:
        os.ftruncate(file_descriptor, total_bytes)
        downloaded_bytes = 0
        progress_lock = threading.Lock()
        start_time = time.perf_counter()
        last_log_time = start_time

        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = [
                executor.submit(download_range_segment, url, file_descriptor, seg_start, seg_end)
                for seg_start, seg_end in segments
            ]
            for future in as_completed(futures):
                segment_bytes = future.result()
                with progress_lock:
                    downloaded_bytes += segment_bytes
                    now = time.perf_counter()
                    if now - last_log_time >= 5.0 or downloaded_bytes == total_bytes:
                        speed_mb = downloaded_bytes / max(now - start_time, 1e-6) / 1e6
                        print(f"  {destination_path.name}: {downloaded_bytes / 1e6:.1f} / {total_bytes / 1e6:.1f} MB "
                              f"({speed_mb:.2f} MB/s, {num_workers} streams)", flush=True)
                        last_log_time = now
    finally:
        os.close(file_descriptor)

    partial_path.replace(destination_path)


def stream_url_to_file(url: str, destination_path: Path, num_workers: int = DEFAULT_DOWNLOAD_WORKERS,
                       timeout_seconds: int = 60) -> None:
    """Download `url` to `destination_path`, using parallel range streams when supported by the server.

    Args:
        url: Source HTTP/HTTPS URL.
        destination_path: Final file path written atomically after download finishes.
        num_workers: Number of parallel range connections when HTTP 206 is supported.
        timeout_seconds: Socket timeout per read operation in seconds.
    """
    total_bytes, supports_range = probe_http_range_support(url, timeout_seconds=timeout_seconds)
    if supports_range and total_bytes > RANGE_SEGMENT_BYTES and num_workers > 1:
        download_parallel_ranges(url, destination_path, total_bytes, num_workers)
        return

    partial_path = destination_path.with_suffix(destination_path.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        downloaded_bytes = 0
        start_time = time.perf_counter()
        last_log_time = start_time
        with partial_path.open("wb") as out_file:
            while chunk := response.read(DOWNLOAD_CHUNK_BYTES):
                out_file.write(chunk)
                downloaded_bytes += len(chunk)
                now = time.perf_counter()
                if now - last_log_time >= 5.0:
                    speed_mb = downloaded_bytes / max(now - start_time, 1e-6) / 1e6
                    total_mb = total_bytes / 1e6 if total_bytes else 0.0
                    print(f"  {destination_path.name}: {downloaded_bytes / 1e6:.1f} / {total_mb:.1f} MB "
                          f"({speed_mb:.2f} MB/s)", flush=True)
                    last_log_time = now

    partial_path.replace(destination_path)


def download_archive_with_mirrors(filename: str, expected_md5: str, mirrors: tuple[str, ...],
                                  downloads_dir: Path, num_workers: int = DEFAULT_DOWNLOAD_WORKERS) -> Path:
    """Download an archive from the first working mirror and verify its MD5 checksum.

    Args:
        filename: Local archive filename.
        expected_md5: Expected 32-character hexadecimal MD5 checksum.
        mirrors: Ordered tuple of mirror URLs to try.
        downloads_dir: Directory storing downloaded archives.
        num_workers: Number of parallel HTTP range connections.

    Returns:
        Path to the verified archive file.

    Raises:
        RuntimeError: If every mirror fails or checksum verification does not match.
    """
    downloads_dir.mkdir(parents=True, exist_ok=True)
    archive_path = downloads_dir / filename

    if archive_path.exists():
        existing_md5 = compute_file_md5(archive_path)
        if existing_md5 == expected_md5:
            print(f"skip download (MD5 verified): {archive_path}", flush=True)
            return archive_path
        print(f"removing corrupted archive {archive_path} (md5={existing_md5}, expected={expected_md5})", flush=True)
        archive_path.unlink()

    errors: list[str] = []
    for mirror_url in mirrors:
        print(f"downloading {filename} from {mirror_url} ...", flush=True)
        try:
            stream_url_to_file(mirror_url, archive_path, num_workers=num_workers)
            actual_md5 = compute_file_md5(archive_path)
            if actual_md5 == expected_md5:
                print(f"verified MD5 ({actual_md5}): {archive_path}", flush=True)
                return archive_path
            errors.append(f"{mirror_url}: MD5 mismatch ({actual_md5} != {expected_md5})")
            archive_path.unlink(missing_ok=True)
        except (urllib.error.URLError, TimeoutError, OSError, RuntimeError) as exc:
            errors.append(f"{mirror_url}: {exc}")
            print(f"  mirror failed ({exc}), trying next mirror if available...", flush=True)

    joined_errors = "\n  ".join(errors)
    raise RuntimeError(f"Failed to download {filename} from all mirrors:\n  {joined_errors}")


def extract_tar_archive(archive_path: Path, output_dir: Path, completion_marker: Path) -> None:
    """Extract a `.tar` or `.tgz` archive into `output_dir` if `completion_marker` does not exist yet.

    Args:
        archive_path: Path to `.tar` or `.tgz` archive.
        output_dir: Destination folder for extraction.
        completion_marker: File or directory indicating extraction already succeeded.
    """
    if completion_marker.exists():
        print(f"skip extract (exists): {completion_marker}", flush=True)
        return
    print(f"extracting {archive_path} -> {output_dir} ...", flush=True)
    open_mode = "r:gz" if archive_path.suffix == ".tgz" or archive_path.name.endswith(".tar.gz") else "r:"
    with tarfile.open(archive_path, open_mode) as tarball:
        tarball.extractall(output_dir, filter="data")
    print(f"extracted: {completion_marker}", flush=True)


def read_split_ids(split_file: Path) -> list[str]:
    """Read image identifier strings (one per line) from a VOC or SBD split file.

    Args:
        split_file: Text file listing image IDs without extensions (e.g. `2007_000032`).

    Returns:
        Ordered list of non-empty stripped image IDs.
    """
    return [line.strip() for line in split_file.read_text().splitlines() if line.strip()]


def load_voc_segmentation_mask(png_path: Path) -> np.ndarray:
    """Load an official PASCAL VOC color-paletted PNG mask as raw class indices.

    Args:
        png_path: Path to `VOC2012/SegmentationClass/<image_id>.png` (palette-indexed mode `"P"`).

    Returns:
        Class-index mask, shape [H, W], dtype uint8, values in [0, 20] or 255 (boundary / void).
    """
    with Image.open(png_path) as paletted_image:
        return np.asarray(paletted_image, dtype=np.uint8)                   # [H, W] uint8


def load_sbd_segmentation_mask(mat_path: Path) -> np.ndarray:
    """Load a Semantic Boundaries Dataset `.mat` ground-truth segmentation mask.

    Args:
        mat_path: Path to `benchmark_RELEASE/dataset/cls/<image_id>.mat`.

    Returns:
        Class-index mask, shape [H, W], dtype uint8, values in [0, 20] or 255.
    """
    mat_contents = scipy.io.loadmat(str(mat_path))
    segmentation = mat_contents["GTcls"][0, 0]["Segmentation"]              # [H, W]
    return np.asarray(segmentation, dtype=np.uint8)                         # [H, W] uint8


def build_augmented_segmentation_dataset(output_dir: Path) -> dict[str, int]:
    """Merge VOC 2012 and SBD masks into `SegmentationClassAug/` and write `trainaug.txt`, `train.txt`, `val.txt`.

    Official VOC 2012 masks take priority over SBD `.mat` annotations when both exist for the same image ID.
    All 1,449 official VOC 2012 `val` IDs are excluded from `trainaug.txt` to prevent validation leakage.

    Args:
        output_dir: Root `data/pascal_voc` directory containing extracted `VOCdevkit/` and `benchmark_RELEASE/`.

    Returns:
        Summary counts dict (`trainaug`, `train`, `val`, `total_masks`).

    Raises:
        RuntimeError: If split sizes do not match the canonical 10,582 trainaug / 1,449 val counts.
    """
    voc_root = output_dir / "VOCdevkit" / "VOC2012"
    sbd_root = output_dir / "benchmark_RELEASE" / "dataset"
    voc_jpeg_dir = voc_root / "JPEGImages"
    sbd_jpeg_dir = sbd_root / "img"
    voc_mask_dir = voc_root / "SegmentationClass"
    sbd_cls_dir = sbd_root / "cls"
    aug_mask_dir = output_dir / "SegmentationClassAug"
    aug_mask_dir.mkdir(parents=True, exist_ok=True)

    voc_train_ids = read_split_ids(voc_root / "ImageSets" / "Segmentation" / "train.txt")
    voc_val_ids = read_split_ids(voc_root / "ImageSets" / "Segmentation" / "val.txt")
    sbd_train_ids = read_split_ids(sbd_root / "train.txt")
    sbd_val_ids = read_split_ids(sbd_root / "val.txt")

    voc_train_set = set(voc_train_ids)
    voc_val_set = set(voc_val_ids)
    voc_annotated_set = voc_train_set | voc_val_set

    trainaug_ids = sorted((voc_train_set | set(sbd_train_ids) | set(sbd_val_ids)) - voc_val_set)
    all_required_ids = sorted(set(trainaug_ids) | voc_val_set)

    print(f"converting {len(all_required_ids)} masks into {aug_mask_dir} "
          f"(VOC priority: {len(voc_annotated_set)}, SBD extra: {len(all_required_ids) - len(voc_annotated_set)})...",
          flush=True)

    written_count = 0
    for image_id in all_required_ids:
        target_png_path = aug_mask_dir / f"{image_id}.png"
        voc_jpeg_path = voc_jpeg_dir / f"{image_id}.jpg"
        if not voc_jpeg_path.exists():
            shutil.copy2(sbd_jpeg_dir / f"{image_id}.jpg", voc_jpeg_path)

        if not target_png_path.exists():
            if image_id in voc_annotated_set:
                mask_uint8 = load_voc_segmentation_mask(voc_mask_dir / f"{image_id}.png")   # [H, W] uint8
            else:
                mask_uint8 = load_sbd_segmentation_mask(sbd_cls_dir / f"{image_id}.mat")    # [H, W] uint8
            Image.fromarray(mask_uint8, mode="L").save(target_png_path)
            written_count += 1

    (output_dir / "trainaug.txt").write_text("\n".join(trainaug_ids) + "\n")
    (output_dir / "train.txt").write_text("\n".join(voc_train_ids) + "\n")
    (output_dir / "val.txt").write_text("\n".join(voc_val_ids) + "\n")

    if len(trainaug_ids) != 10582 or len(voc_val_ids) != 1449:
        raise RuntimeError(
            f"Unexpected PASCAL VOC split counts: trainaug={len(trainaug_ids)} (expected 10582), "
            f"val={len(voc_val_ids)} (expected 1449)"
        )

    print(f"masks ready ({written_count} newly converted, {len(all_required_ids)} total in {aug_mask_dir})",
          flush=True)
    return {
        "trainaug": len(trainaug_ids),
        "train": len(voc_train_ids),
        "val": len(voc_val_ids),
        "total_masks": len(all_required_ids),
    }


def check_prepared_dataset_complete(output_dir: Path) -> dict[str, int] | None:
    """Check whether all 12,031 merged image-mask pairs and split files already exist in `output_dir`.

    Args:
        output_dir: Root `data/pascal_voc` directory.

    Returns:
        Summary counts dict (`trainaug`, `train`, `val`, `total_masks`) if complete, otherwise `None`.
    """
    trainaug_file = output_dir / "trainaug.txt"
    train_file = output_dir / "train.txt"
    val_file = output_dir / "val.txt"
    if not (trainaug_file.exists() and train_file.exists() and val_file.exists()):
        return None

    trainaug_ids = read_split_ids(trainaug_file)
    train_ids = read_split_ids(train_file)
    val_ids = read_split_ids(val_file)
    if len(trainaug_ids) != 10582 or len(val_ids) != 1449:
        return None

    voc_jpeg_dir = output_dir / "VOCdevkit" / "VOC2012" / "JPEGImages"
    aug_mask_dir = output_dir / "SegmentationClassAug"
    all_required_ids = set(trainaug_ids) | set(val_ids)
    for image_id in all_required_ids:
        if not ((voc_jpeg_dir / f"{image_id}.jpg").exists() and (aug_mask_dir / f"{image_id}.png").exists()):
            return None

    return {
        "trainaug": len(trainaug_ids),
        "train": len(train_ids),
        "val": len(val_ids),
        "total_masks": len(all_required_ids),
    }


def prune_unused_files(output_dir: Path) -> None:
    """Remove raw archives, SBD intermediates, unused VOC subfolders, and unannotated JPEGs.

    Keeps only `VOCdevkit/VOC2012/JPEGImages/<id>.jpg` and `SegmentationClassAug/<id>.png`
    for the 12,031 image IDs in `trainaug.txt` U `val.txt`, plus `trainaug.txt`, `train.txt`, and `val.txt`.

    Args:
        output_dir: Root `data/pascal_voc` directory with completed merged masks and split files.
    """
    required_ids = set(read_split_ids(output_dir / "trainaug.txt")) | set(read_split_ids(output_dir / "val.txt"))
    voc_root = output_dir / "VOCdevkit" / "VOC2012"
    removable_dirs = (
        output_dir / "downloads",
        output_dir / "benchmark_RELEASE",
        voc_root / "Annotations",
        voc_root / "ImageSets",
        voc_root / "SegmentationClass",
        voc_root / "SegmentationObject",
    )
    for folder in removable_dirs:
        if folder.exists():
            shutil.rmtree(folder)
            print(f"removed unused folder: {folder}", flush=True)

    voc_jpeg_dir = voc_root / "JPEGImages"
    removed_jpegs = 0
    for jpeg_path in list(voc_jpeg_dir.glob("*.jpg")):
        if jpeg_path.stem not in required_ids:
            jpeg_path.unlink()
            removed_jpegs += 1
    print(f"pruned {removed_jpegs} unannotated JPEGs from {voc_jpeg_dir} ({len(required_ids)} kept)", flush=True)


def main() -> None:
    """Download archives, extract VOC 2012 + SBD, construct `trainaug`, and optionally prune unused files."""
    args = parse_args()
    output_dir: Path = args.output_dir
    downloads_dir = output_dir / "downloads"

    counts = check_prepared_dataset_complete(output_dir)
    if counts:
        print(f"skip download/build (complete dataset found in {output_dir})", flush=True)
    else:
        voc_marker = output_dir / "VOCdevkit" / "VOC2012" / "ImageSets" / "Segmentation" / "val.txt"
        sbd_marker = output_dir / "benchmark_RELEASE" / "dataset" / "train.txt"

        if not voc_marker.exists():
            voc_archive = download_archive_with_mirrors(VOC2012_FILENAME, VOC2012_MD5, VOC2012_MIRRORS, downloads_dir,
                                                        num_workers=args.num_workers)
            extract_tar_archive(voc_archive, output_dir, voc_marker)

        if not sbd_marker.exists():
            sbd_archive = download_archive_with_mirrors(SBD_FILENAME, SBD_MD5, SBD_MIRRORS, downloads_dir,
                                                        num_workers=args.num_workers)
            extract_tar_archive(sbd_archive, output_dir, sbd_marker)

        counts = build_augmented_segmentation_dataset(output_dir)

    if args.prune_unused:
        prune_unused_files(output_dir)
    elif args.cleanup_archives and downloads_dir.exists():
        shutil.rmtree(downloads_dir)
        print(f"cleaned up archives folder: {downloads_dir}", flush=True)

    print(f"PASCAL VOC 2012 + SBD ready in {output_dir}: "
          f"trainaug={counts['trainaug']}, train={counts['train']}, val={counts['val']}", flush=True)


if __name__ == "__main__":
    main()
