"""Download and extract Google's published MobileNet checkpoints into checkpoints/google/<family>/<name>/.

Sources (links copied from the original docs):
- V1: https://github.com/tensorflow/models/blob/master/research/slim/nets/mobilenet_v1.md
      16 float + 16 quantized (8-bit) tarballs from download.tensorflow.org (mobilenet_v1_2018_08_02).
      Each tarball has the TF checkpoint (.ckpt.*), eval graph, frozen graph (.pb), info file and .tflite.
- V2 / V3: https://github.com/tensorflow/models/blob/master/research/slim/nets/mobilenet/README.md
      The storage.googleapis.com/mobilenet_v2 and /mobilenet_v3 buckets now answer 403 AccessDenied
      to anonymous downloads (checked 14/12/2026). The same Google ImageNet classifiers are published
      on TF Hub (now served by Kaggle Models) as TF2 SavedModels with 1001 logits:
      https://tfhub.dev/google/imagenet/mobilenet_v2_100_224/classification/5 (22 V2 models)
      https://tfhub.dev/google/imagenet/mobilenet_v3_large_100_224/classification/5 (4 V3 models)
      Only float models exist there (no uint8 / .tflite, no V3 minimalistic).

Run (from the project root):
    conda run -n ml_final python -m src.tools.download_checkpoints
    conda run -n ml_final python -m src.tools.download_checkpoints --families mobilenet_v1
"""

import argparse
import tarfile
import urllib.request
from pathlib import Path

V1_BASE_URL = "http://download.tensorflow.org/models/mobilenet_v1_2018_08_02"
V1_WIDTHS = ["1.0", "0.75", "0.5", "0.25"]
V1_RESOLUTIONS = [224, 192, 160, 128]

TF_HUB_URL_TEMPLATE = "https://tfhub.dev/google/imagenet/{name}/classification/5?tf-hub-format=compressed"
V2_HUB_NAMES = ["mobilenet_v2_140_224", "mobilenet_v2_130_224"] + [
    f"mobilenet_v2_{width}_{resolution}" for width in ("100", "075", "050", "035")
    for resolution in (224, 192, 160, 128, 96)]
# The minimalistic V3 models are not on TF Hub (the URL redirects to the Kaggle search page).
V3_HUB_NAMES = ["mobilenet_v3_large_100_224", "mobilenet_v3_large_075_224", "mobilenet_v3_small_100_224",
                "mobilenet_v3_small_075_224"]

# family -> list of (checkpoint name, tarball URL)
CHECKPOINT_URLS = {
    "mobilenet_v1": [(f"mobilenet_v1_{width}_{resolution}{suffix}",
                      f"{V1_BASE_URL}/mobilenet_v1_{width}_{resolution}{suffix}.tgz")
                     for suffix in ("", "_quant") for width in V1_WIDTHS for resolution in V1_RESOLUTIONS],
    "mobilenet_v2": [(name, TF_HUB_URL_TEMPLATE.format(name=name)) for name in V2_HUB_NAMES],
    "mobilenet_v3": [(name, TF_HUB_URL_TEMPLATE.format(name=name)) for name in V3_HUB_NAMES],
}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Namespace with families and output_dir.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--families", nargs="+", default=list(CHECKPOINT_URLS), choices=list(CHECKPOINT_URLS),
                        help="Model families to download")
    parser.add_argument("--output_dir", type=Path, default=Path("checkpoints/google"),
                        help="Root folder; each tarball goes to <output_dir>/<family>/<name>/")
    return parser.parse_args()


def download_and_extract(url: str, target_dir: Path) -> None:
    """Download one .tgz and extract it into target_dir, skipping it if target_dir is already filled.

    Args:
        url: Tarball URL.
        target_dir: Folder that receives the extracted files.
    """
    if target_dir.exists() and any(target_dir.iterdir()):
        print(f"skip (exists): {target_dir}")
        return
    target_dir.mkdir(parents=True, exist_ok=True)
    tarball_path = target_dir / "download.tgz"
    urllib.request.urlretrieve(url, tarball_path)
    with tarfile.open(tarball_path, "r:gz") as tarball:
        tarball.extractall(target_dir, filter="data")
    tarball_path.unlink()
    print(f"ok: {target_dir}")


def main() -> None:
    """Download every checkpoint of the selected families."""
    args = parse_args()
    for family in args.families:
        for checkpoint_name, url in CHECKPOINT_URLS[family]:
            download_and_extract(url, args.output_dir / family / checkpoint_name)


if __name__ == "__main__":
    main()
