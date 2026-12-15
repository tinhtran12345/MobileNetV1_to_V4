"""Convert timm MobileNetV4 ImageNet weights (PyTorch safetensors) to the Model Garden model in TF.

Input: timm Hugging Face folders downloaded to checkpoints/timm/mobilenet_v4/<timm_name>/
(`model.safetensors` + `config.json`), e.g. `mobilenetv4_conv_small.e2400_r224_in1k`.
Output: checkpoints/garden/mobilenet_v4/<timm_name>/
- `model.weights.h5`: weights of `GardenMobileNetV4.classifier` (`src/models/garden_mobilenet_v4.py`),
  loadable with `load_garden_weights`;
- `config.json`: how to rebuild the model (model_id, num_classes, norm_epsilon=1e-5, symmetric_padding)
  and timm's eval preprocessing (input_size, crop_pct, interpolation).

Mapping: timm and Model Garden build the same layers in the same order (stem, blocks, 960-d conv,
pooled 1280-d conv + BN, classifier), so timm tensors are sorted into module definition order and
matched one-to-one with the Model Garden layers, transposing PyTorch layouts to TF:
conv OIHW -> HWIO, depthwise C1HW -> HWC1, linear OI -> IO; BN weight / bias / running_mean /
running_var -> gamma / beta / moving_mean / moving_variance. Model Garden's MQA layer without KV
downsampling stores einsum weights: query [heads, key_dim, C], key / value [C, dim], output [C, heads, value_dim].

Not convertible: `mobilenetv4_conv_aa_large` and `mobilenetv4_conv_blur_medium` (anti-aliased / blur-pool
downsampling, not in Model Garden).

Run from the project root:
    conda run -n ml_final python -m src.tools.convert_timm_mobilenet_v4 --timm_names mobilenetv4_conv_small.e2400_r224_in1k
    conda run -n ml_final python -m src.tools.convert_timm_mobilenet_v4 --all
"""

import argparse
import json
from pathlib import Path
import struct

import numpy as np

from src.models.garden_mobilenet_v4 import GardenMobileNetV4, build_garden_mobilenet_v4

TIMM_BN_EPSILON = 1e-5
# timm architecture -> (Model Garden model_id, filter_size_scale).
TIMM_ARCHITECTURES = {
    "mobilenetv4_conv_small": ("MobileNetV4ConvSmall", 1.0),
    "mobilenetv4_conv_medium": ("MobileNetV4ConvMedium", 1.0),
    "mobilenetv4_conv_large": ("MobileNetV4ConvLarge", 1.0),
    "mobilenetv4_hybrid_medium": ("MobileNetV4HybridMedium", 1.0),
    "mobilenetv4_hybrid_large": ("MobileNetV4HybridLarge", 1.0),
}
# Rank of every timm module / tensor name in PyTorch definition order, used to sort the
# (alphabetically stored) safetensors keys; numeric parts (stage, block index) sort as integers.
TIMM_NAME_ORDER = (
    "conv_stem", "conv", "conv_exp", "bn1", "conv_pwl", "bn2",
    "dw_start", "pw_exp", "dw_mid", "pw_proj",
    "down_conv", "norm", "attn", "query", "key", "value", "output", "proj", "bn", "layer_scale",
    "blocks", "conv_head", "norm_head", "classifier",
    "weight", "bias", "running_mean", "running_var", "gamma",
)
SAFETENSORS_DTYPES = {"F32": np.float32, "F16": np.float16, "F64": np.float64, "I64": np.int64}
TF_FROM_TIMM_LEAF = {
    "gamma": "weight", "beta": "bias", "moving_mean": "running_mean", "moving_variance": "running_var",
    "kernel": "weight", "depthwise_kernel": "weight", "bias": "bias", "Variable": "gamma",
}
MQA_V2_LAYER_SUFFIX = "multi_query_attention_layer_v2"


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    """Read every tensor of a safetensors file into NumPy without torch / safetensors packages.

    Format: 8-byte little-endian header length N, N bytes of JSON {name: {dtype, shape, data_offsets}},
    then the raw little-endian tensor bytes.

    Args:
        path: `.safetensors` file.

    Returns:
        Dict from tensor name to array (float32 for BF16 tensors).
    """
    raw_bytes = path.read_bytes()
    header_length = struct.unpack("<Q", raw_bytes[:8])[0]
    header = json.loads(raw_bytes[8:8 + header_length])
    data_bytes = memoryview(raw_bytes)[8 + header_length:]
    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        if info["dtype"] == "BF16":
            bf16_bits = np.frombuffer(data_bytes[start:end], dtype=np.uint16).astype(np.uint32)
            array = (bf16_bits << 16).view(np.float32)
        else:
            array = np.frombuffer(data_bytes[start:end], dtype=SAFETENSORS_DTYPES[info["dtype"]])
        tensors[name] = array.reshape(info["shape"])
    return tensors


def sort_key_timm(name: str) -> tuple:
    """Sort key placing a timm state-dict name in PyTorch module definition order.

    Args:
        name: Dotted timm tensor name, e.g. `"blocks.2.10.dw_mid.bn.running_var"`.

    Returns:
        Tuple of integers (block indices kept as numbers, other parts ranked by `TIMM_NAME_ORDER`).
    """
    return tuple(int(part) if part.isdigit() else TIMM_NAME_ORDER.index(part) for part in name.split("."))


def group_timm_tensors(tensors: dict[str, np.ndarray]) -> list[tuple[str, dict[str, np.ndarray]]]:
    """Group timm tensors by module (one conv / BN / linear / layer scale) in definition order.

    Args:
        tensors: timm state dict as NumPy arrays (`num_batches_tracked` entries are dropped).

    Returns:
        List of (module_name, {leaf_name: array}), e.g. ("blocks.0.0.bn1", {"weight": ..., "bias": ...}).
    """
    parameter_names = [name for name in tensors if not name.endswith("num_batches_tracked")]
    module_tensors: dict[str, dict[str, np.ndarray]] = {}
    for name in sorted(parameter_names, key=sort_key_timm):
        module_name, leaf_name = name.rsplit(".", 1)
        module_tensors.setdefault(module_name, {})[leaf_name] = tensors[name]
    return list(module_tensors.items())


def group_garden_variables(model: GardenMobileNetV4) -> list[tuple[str, list]]:
    """Group the classifier's variables by layer, in layer creation order.

    Args:
        model: Model Garden MobileNetV4 from `build_garden_mobilenet_v4`.

    Returns:
        List of (layer_path, [tf.Variable, ...]) ordered by each layer's first variable.
    """
    layer_variables: dict[str, list] = {}
    for variable in model.classifier.variables:
        layer_path = variable.name.rsplit("/", 1)[0]
        layer_variables.setdefault(layer_path, []).append(variable)
    return list(layer_variables.items())


def convert_timm_array(timm_array: np.ndarray, garden_leaf_name: str) -> np.ndarray:
    """Transpose one timm tensor from PyTorch layout to the TF layout of the matching Model Garden variable.

    Args:
        timm_array: Conv weight [O, I, kh, kw], depthwise weight [C, 1, kh, kw], linear weight [O, I],
            or a 1-D BN / bias / layer-scale vector [C].
        garden_leaf_name: Model Garden variable name without scope, e.g. "kernel", "depthwise_kernel", "gamma".

    Returns:
        Conv kernel [kh, kw, I, O], depthwise kernel [kh, kw, C, 1], dense kernel [I, O], or the vector as is.
    """
    if garden_leaf_name == "depthwise_kernel":
        return timm_array.transpose(2, 3, 0, 1)                                 # [kh, kw, C, 1]
    if garden_leaf_name == "kernel" and timm_array.ndim == 4:
        return timm_array.transpose(2, 3, 1, 0)                                 # [kh, kw, I, O]
    if garden_leaf_name == "kernel":
        return timm_array.T                                                     # [I, O]
    return timm_array


def assign_mqa_v2(garden_variables: list, timm_modules: list[tuple[str, dict[str, np.ndarray]]]) -> None:
    """Assign timm's 1x1 query / key / value / output projections to Model Garden's einsum MQA weights.

    timm splits the query channels as `h * key_dim + k` and merges the heads' outputs as `h * value_dim + v`
    before the output projection (timm.layers.attention2d.MultiQueryAttention2d).

    Args:
        garden_variables: [query [H, K, C], key [C, K], value [C, V], output [C, H, V]] variables.
        timm_modules: The four timm modules (query.proj, key.proj, value.proj, output.proj), each with
            a 1x1 conv weight: query [H*K, C, 1, 1], key [K, C, 1, 1], value [V, C, 1, 1], output [C, H*V, 1, 1].
    """
    query_var, key_var, value_var, output_var = garden_variables
    query_weight, key_weight, value_weight, output_weight = (module[1]["weight"][:, :, 0, 0] for module in timm_modules)
    num_heads, key_dim, channels = query_var.shape
    query_var.assign(query_weight.reshape(num_heads, key_dim, channels))           # [H, K, C]
    key_var.assign(key_weight.T)                                                   # [C, K]
    value_var.assign(value_weight.T)                                               # [C, V]
    output_var.assign(output_weight.reshape(channels, num_heads, -1))              # [C, H, V]


def load_timm_weights_into_garden(model: GardenMobileNetV4, timm_tensors: dict[str, np.ndarray]) -> None:
    """Copy every timm tensor into the matching Model Garden variable.

    Args:
        model: Model Garden MobileNetV4 built for this timm architecture (num_classes, norm_epsilon=1e-5).
        timm_tensors: timm state dict from `read_safetensors`.

    Raises:
        ValueError: If timm and Model Garden layers do not pair up one-to-one.
    """
    timm_modules = group_timm_tensors(timm_tensors)
    garden_layers = group_garden_variables(model)
    timm_index = 0
    for layer_path, garden_variables in garden_layers:
        if layer_path.endswith(MQA_V2_LAYER_SUFFIX):
            assign_mqa_v2(garden_variables, timm_modules[timm_index:timm_index + 4])
            timm_index += 4
            continue
        module_name, module_tensors = timm_modules[timm_index]
        for variable in garden_variables:
            leaf_name = variable.name.rsplit("/", 1)[1].split(":")[0]
            variable.assign(convert_timm_array(module_tensors[TF_FROM_TIMM_LEAF[leaf_name]], leaf_name))
        timm_index += 1
    if timm_index != len(timm_modules):
        raise ValueError(f"Matched {timm_index} of {len(timm_modules)} timm modules; architectures differ.")


def convert_timm_checkpoint(timm_dir: Path, output_dir: Path) -> Path:
    """Convert one timm MobileNetV4 folder and save the TF weights plus a rebuild config.

    Args:
        timm_dir: Folder with timm's `config.json` and `model.safetensors`.
        output_dir: Destination folder; created if needed.

    Returns:
        Path of the saved `model.weights.h5`.
    """
    timm_config = json.loads((timm_dir / "config.json").read_text())
    pretrained_config = timm_config["pretrained_cfg"]
    model_id, filter_size_scale = TIMM_ARCHITECTURES[timm_config["architecture"]]
    input_size = pretrained_config["input_size"][-1]
    num_classes = timm_config["num_classes"]

    model = build_garden_mobilenet_v4(model_id, input_size=input_size, num_classes=num_classes,
                                      filter_size_scale=filter_size_scale, input_normalization="imagenet_mean_std",
                                      norm_epsilon=TIMM_BN_EPSILON, symmetric_padding=True)
    load_timm_weights_into_garden(model, read_safetensors(timm_dir / "model.safetensors"))

    output_dir.mkdir(parents=True, exist_ok=True)
    weights_path = output_dir / "model.weights.h5"
    model.classifier.save_weights(str(weights_path))
    garden_config = {
        "timm_name": timm_dir.name,
        "timm_architecture": timm_config["architecture"],
        "model_id": model_id,
        "filter_size_scale": filter_size_scale,
        "num_classes": num_classes,
        "norm_epsilon": TIMM_BN_EPSILON,
        "symmetric_padding": True,
        "input_normalization": "imagenet_mean_std",
        "input_size": input_size,
        "crop_pct": pretrained_config["crop_pct"],
        "interpolation": pretrained_config["interpolation"],
        "test_input_size": pretrained_config.get("test_input_size", pretrained_config["input_size"])[-1],
        "test_crop_pct": pretrained_config.get("test_crop_pct", pretrained_config["crop_pct"]),
    }
    (output_dir / "config.json").write_text(json.dumps(garden_config, indent=2))
    return weights_path


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Namespace with timm_root, output_root, timm_names and all.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--timm_root", type=Path, default=Path("checkpoints/timm/mobilenet_v4"),
                        help="Folder holding one sub-folder per timm checkpoint")
    parser.add_argument("--output_root", type=Path, default=Path("checkpoints/garden/mobilenet_v4"),
                        help="Folder receiving one sub-folder per converted checkpoint")
    parser.add_argument("--timm_names", nargs="+", default=[], help="timm checkpoint folder names to convert")
    parser.add_argument("--all", action="store_true",
                        help="Convert every folder under --timm_root whose architecture is supported")
    return parser.parse_args()


def main() -> None:
    """Convert the requested timm checkpoints and print where each one was saved."""
    args = parse_args()
    timm_names = args.timm_names
    if args.all:
        timm_names = sorted(path.name for path in args.timm_root.iterdir() if (path / "config.json").exists())
    for timm_name in timm_names:
        timm_dir = args.timm_root / timm_name
        architecture = json.loads((timm_dir / "config.json").read_text())["architecture"]
        if architecture not in TIMM_ARCHITECTURES:
            print(f"skip {timm_name}: architecture {architecture} has no Model Garden equivalent")
            continue
        weights_path = convert_timm_checkpoint(timm_dir, args.output_root / timm_name)
        print(f"converted {timm_name} -> {weights_path}")


if __name__ == "__main__":
    main()
