# MobileNet V1–V4 Benchmark on TensorFlow 2

Implementation, evaluation, and comparison of the **MobileNet** model families (**V1, V2, V3, and V4**) in TensorFlow 2.22 (`keras` 3 and `tf_keras` / TensorFlow Model Garden) across:

- **ImageNet-1k Image Classification**: Top-1 / Top-5 evaluation of `keras.applications` V1–V3, custom TF-Slim Keras ports, quantized/float TFLite models, and `timm`-converted Model Garden MobileNetV4 checkpoints.
- **PASCAL VOC 2012 (+ SBD) Semantic Segmentation**: Unified `tf_keras` output-stride-16 MobileNet V1–V4 backbones paired with a shared **LR-ASPP** head (`train`, `evaluate`, `benchmark`, and `summarize` pipelines).
- **MS COCO 2017 Data Pipelines**: Ready-to-use `tf.data` pipelines for Object Detection (`CocoDetectionDataset`) and Semantic Segmentation (`CocoSegmentationDataset`).

---

## Project Layout

```text
final_project/
├── configs/                  # Experiment YAMLs (seg_mobilenet_v1..v4_*.yaml)
├── data/                     # Datasets (git-ignored)
│   ├── imagenet/             # val/<synset>/*.JPEG and tfrecord/validation-*-of-00128
│   ├── pascal_voc/           # VOCdevkit/VOC2012/JPEGImages/, SegmentationClassAug/, {trainaug,train,val}.txt
│   └── coco/                 # train2017/, val2017/, annotations/instances_*.json
├── checkpoints/              # Pretrained weights (git-ignored)
│   ├── google/               # Official Google MobileNet V1 (.ckpt/.tflite) & V2/V3 (TF Hub)
│   ├── timm/mobilenet_v4/    # Raw timm Hugging Face MobileNetV4 safetensors + config.json
│   └── garden/mobilenet_v4/  # Converted TF Model Garden MobileNetV4 (.weights.h5 + config.json)
├── src/
│   ├── data/                 # ImageNet, PASCAL VOC 2012 + SBD, and MS COCO 2017 tf.data pipelines
│   ├── models/               # Slim ports (V1-V3), keras.applications (V1-V3), Model Garden V4, and LR-ASPP segmentation
│   ├── eval/                 # ImageNet-1k classification evaluators
│   ├── segmentation/         # PASCAL VOC 2012 segmentation train / evaluate / benchmark / summarize modules
│   ├── visualization/        # Result plots & tables (classification, segmentation) and qualitative sample grids
│   ├── deploy/               # SavedModel export, TFLite fp32/fp16/int8 conversion & benchmark, Gradio demo, HF Space
│   ├── tools/                # Dataset builders, checkpoint downloaders, V4 weight converter, TFLite evaluator
│   └── utils/                # Classification & mIoU metrics, device selector, slim checkpoint loader
├── scripts/                  # Shell wrappers: ImageNet eval, benchmarks, segmentation, plots, deployment
│   └── seg/                  # Per-model segmentation runners run_<model>.sh (train -> eval -> benchmark)
├── outputs/                  # Results (git-ignored), see "Output Layout" below
├── report/                   # Written report (report.md, report_en.md) and its figures (git-ignored)
└── requirements.txt          # Pinned Python dependencies
```

### Output Layout

All results live directly under `outputs/` (one folder per run):

```text
outputs/
├── keras_mobilenet_<v1|v2|v3_*>_<width>_<resolution>/   # eval_tfrecord_<date>.json, benchmark.json
├── garden_mobilenetv4_<arch>.<recipe>_<resolution>/      # eval_tfrecord_<date>.json, benchmark.json
├── seg_mobilenet_<backbone>/                             # config.yaml, {final,latest}.weights.h5, backup/,
│                                                         # train_log.csv, eval.json, benchmark.json, logs/
├── visualization/{classification,segmentation}/          # 300-DPI PNG charts + summary.{csv,md}
└── deploy/                                               # saved_models/, tflite/, tflite_benchmark.{csv,md}, hf_space/
```

---

## 1. Environment Setup

All commands below assume the **project root** (`final_project/`) as the current working directory.

### Create the Conda Environment

```bash
conda create -n ml_final python=3.10 -y
conda activate ml_final
```

### Install Dependencies

`tf-models-official==2.20.0` (used for the official MobileNetV4 architecture) pins `tensorflow~=2.20`, so install `requirements.txt` (TensorFlow `2.22.0` with CUDA 12 / cuDNN 9) first and then install `tf-models-official` with `--no-deps`:

```bash
pip install -r requirements.txt
pip install --no-deps tf-models-official==2.20.0
pip install --no-deps gin-config immutabledict pycocotools
pip install scipy
```

`requirements.txt` also includes `ai-edge-litert` (the TFLite interpreter) and `gradio` (the demo app) for the deployment steps in Section 6.

Optional packages:

```bash
pip install tensorboard   # Only needed when train.tensorboard: true in segmentation configs
pip install pyarrow       # Only needed when extracting Hugging Face ImageNet parquet shards
```

---

## 2. Dataset & Checkpoint Preparation

### 2.1. PASCAL VOC 2012 + SBD (`trainaug` Semantic Segmentation)

Downloads official **PASCAL VOC 2012** and **SBD (`benchmark.tgz`)** with multi-stream HTTP range requests, verifies MD5 checksums, merges masks into single-channel grayscale PNGs (`SegmentationClassAug/*.png`, classes `0..20` and ignore label `255`), writes `trainaug.txt` (10,582 train images) and `val.txt` (1,449 val images), and prunes unused archives/intermediates (final disk usage: **~1.4 GB**):

```bash
conda run -n ml_final python -m src.tools.download_pascal_voc --cleanup_archives --prune_unused
```

### 2.2. MobileNetV4 Pretrained Weights (Model Garden Format)

MobileNetV4 classification and segmentation configs load converted ImageNet weights from `checkpoints/garden/mobilenet_v4/<timm_name>/` (`model.weights.h5` + `config.json`).

- If you already have a packaged `garden.zip` archive, extract it under `checkpoints/` so that folders such as `checkpoints/garden/mobilenet_v4/mobilenetv4_conv_small.e2400_r224_in1k/` exist.
- Otherwise, convert downloaded `timm` Hugging Face folders (`checkpoints/timm/mobilenet_v4/<timm_name>/model.safetensors`):

```bash
conda run -n ml_final python -m src.tools.convert_timm_mobilenet_v4 --all
```

(`keras.applications` MobileNet V1, V2, and V3 ImageNet weights are downloaded automatically into `~/.keras/models/` on first run.)

### 2.3. ImageNet-1k Validation Set & Google V1–V3 Checkpoints *(Optional, for Classification Benchmarks)*

```bash
# Sparse-clone tensorflow/models research/slim (provides ImageNet synset metadata & slim reference nets)
git clone --filter=blob:none --no-checkout https://github.com/tensorflow/models.git third_party/tf_models
git -C third_party/tf_models sparse-checkout set research/slim
git -C third_party/tf_models checkout

# Extract Hugging Face ILSVRC-2012 validation parquet shards -> data/imagenet/val/<synset>/*.JPEG
conda run -n ml_final python -m src.tools.extract_imagenet_val --parquet_dir data/imagenet/data --output_dir data/imagenet/val

# Build 128 TFRecord shards -> data/imagenet/tfrecord/validation-*-of-00128
conda run -n ml_final python -m src.tools.build_imagenet_tfrecord --image_dir data/imagenet/val --output_dir data/imagenet/tfrecord

# Download Google TF-Slim V1 (.ckpt / .tflite) and TF Hub V2 / V3 checkpoints -> checkpoints/google/
conda run -n ml_final python -m src.tools.download_checkpoints
```

---

## 3. Running Semantic Segmentation (PASCAL VOC 2012, MobileNet V1–V4 + LR-ASPP)

Nine matched experiment configs (`512x512` crop, output stride 16, shared LR-ASPP head, 30,000 steps at batch size 16, mixed precision, SGD + polynomial LR decay) live in `configs/seg_mobilenet_*.yaml`:

- `mobilenet_v1`
- `mobilenet_v2`
- `mobilenet_v3_large`
- `mobilenet_v3_small`
- `mobilenet_v4_conv_small`
- `mobilenet_v4_conv_medium`
- `mobilenet_v4_conv_large`
- `mobilenet_v4_hybrid_medium`
- `mobilenet_v4_hybrid_large`

### 3.1. Train

```bash
# List available segmentation configs
bash scripts/train_seg.sh

# Train a single backbone
bash scripts/train_seg.sh mobilenet_v3_large

# Resume an interrupted run (e.g., on Google Colab or a preemptible server)
bash scripts/train_seg.sh mobilenet_v3_large --resume

# Train all 9 MobileNet V1-V4 configs sequentially (optional --data_root override)
bash scripts/train_seg.sh all --data_root data/pascal_voc
```

Quick smoke-test on a small subset before launching a full run:

```bash
conda run -n ml_final python -m src.segmentation.train \
    --config configs/seg_mobilenet_v3_small.yaml \
    --total_steps 50 --steps_per_epoch 25 --batch_size 4 --max_images 64 \
    --output_dir outputs/seg_smoke_test
```

Each run writes `latest.weights.h5`, `final.weights.h5`, `backup/` (for `--resume`), and `train_log.csv` into `outputs/seg_<config>/`.

Alternatively, the per-model runners in `scripts/seg/` chain all three steps (train → eval → benchmark) and also save each step's terminal output to `outputs/seg_<config>/logs/<step>_<timestamp>.log`:

```bash
# Full pipeline for one backbone
bash scripts/seg/run_mobilenet_v3_large.sh

# A single step (extra flags go to that step's module)
bash scripts/seg/run_mobilenet_v3_large.sh train --resume
bash scripts/seg/run_mobilenet_v3_large.sh eval --max_batches 10
bash scripts/seg/run_mobilenet_v3_large.sh benchmark --device gpu
```

### 3.2. Evaluate (`mIoU` & Pixel Accuracy)

Evaluates trained weights on all 1,449 PASCAL VOC 2012 `val` images at their original resolution (ignoring void/boundary label `255`) and writes `outputs/seg_<config>/eval.json`:

```bash
# Evaluate one trained model (defaults to <output_dir>/final.weights.h5)
bash scripts/eval_seg.sh mobilenet_v3_large

# Evaluate a specific checkpoint or run a quick partial check
bash scripts/eval_seg.sh mobilenet_v3_large --weights outputs/seg_mobilenet_v3_large/latest.weights.h5 --max_batches 10

# Evaluate all 9 configs
bash scripts/eval_seg.sh all
```

### 3.3. Efficiency Benchmark (Parameters, GMACs/FLOPs, GPU & CPU Latency)

Measures parameter counts (total / backbone / LR-ASPP head), frozen-graph FLOPs & GMACs, and batch-1 inference latency without requiring trained weights (`outputs/seg_<config>/benchmark.json`):

```bash
# Benchmark one config (measures both GPU and CPU when --device auto)
bash scripts/benchmark_seg.sh mobilenet_v3_large

# Benchmark all 9 configs
bash scripts/benchmark_seg.sh all
```

### 3.4. Generate Comparison Table

Aggregates `outputs/seg_*/eval.json` and `outputs/seg_*/benchmark.json` into `outputs/seg_summary.md` and `outputs/seg_summary.csv` (sorted by `mIoU`):

```bash
conda run -n ml_final python -m src.segmentation.summarize
```

---

## 4. Running ImageNet-1k Classification Evaluation

### `keras.applications` Pretrained MobileNet V1 / V2 / V3

```bash
# Run a single configuration
conda run -n ml_final python -m src.eval.evaluate_keras_mobilenet \
    --model mobilenet_v2 --alpha 1.0 --input_size 224 --source tfrecord

# Run via batch wrapper scripts (<config> or all)
bash scripts/eval_keras_mobilenet_v1.sh 1.0_224
bash scripts/eval_keras_mobilenet_v2.sh 1.0_224
bash scripts/eval_keras_mobilenet_v3.sh large_1.0
```

### Model Garden MobileNetV4 (`timm`-Converted ImageNet Weights)

```bash
# Evaluate one converted MobileNetV4 checkpoint
conda run -n ml_final python -m src.eval.evaluate_garden_mobilenet_v4 \
    --converted_dir checkpoints/garden/mobilenet_v4/mobilenetv4_conv_small.e2400_r224_in1k \
    --source tfrecord

# Or use the wrapper script (<config> or all)
bash scripts/eval_garden_mobilenet_v4.sh conv_small.e2400_r224_in1k
bash scripts/eval_garden_mobilenet_v4.sh all
```

### Quantized / Float TFLite Checkpoints

```bash
conda run -n ml_final python -m src.tools.eval_tflite \
    --model checkpoints/google/mobilenet_v1/mobilenet_v1_1.0_224_quant/mobilenet_v1_1.0_224_quant.tflite \
    --source tfrecord
```

### Classification Efficiency Benchmark (Parameters, GMACs, GPU & CPU Latency) & Summary Table

Measures batch-1 single-image inference latency (`median_ms`, `p90_ms`, `mean_ms` on GPU and CPU), frozen-graph FLOPs/GMACs, and parameter counts for MobileNet V1–V4 classifiers (`outputs/<model>/benchmark.json`), then merges them with Top-1 / Top-5 accuracy (`outputs/cls_summary.md` and `outputs/cls_summary.csv`):

```bash
# Benchmark a single V1-V3 or V4 classifier
conda run -n ml_final python -m src.eval.benchmark_classification --model mobilenet_v2 --alpha 1.0 --input_size 224
conda run -n ml_final python -m src.eval.benchmark_classification \
    --converted_dir checkpoints/garden/mobilenet_v4/mobilenetv4_conv_small.e2400_r224_in1k

# Benchmark via batch script (groups: main | v1 | v2 | v3 | v4 | all)
bash scripts/benchmark_cls.sh main
CUDA_VISIBLE_DEVICES=1 bash scripts/benchmark_cls.sh all

# Generate combined Top-1 / Top-5 + Params / GMACs / Latency comparison table
conda run -n ml_final python -m src.eval.summarize_classification
```

---

## 5. Result Visualization (Charts, Tables & Qualitative Samples)

`scripts/plot_results.sh` reads every `eval*.json`, `benchmark.json`, and `train_log.csv` found recursively under `outputs/` and writes 300-DPI charts plus summary tables to `outputs/visualization/`:

```bash
# Classification + segmentation charts and tables (default task: all)
bash scripts/plot_results.sh

# One task at a time
bash scripts/plot_results.sh classification
bash scripts/plot_results.sh segmentation
bash scripts/plot_results.sh segmentation --recompute_cost   # recount params / GMACs for seg runs without benchmark.json

# Qualitative samples (run the models, GPU if available; not part of `all`)
bash scripts/plot_results.sh classification_images           # V1-V4 top-3 predictions on ImageNet val samples
bash scripts/plot_results.sh segmentation_images --device cpu  # V1-V4 masks on PASCAL VOC val samples
```

| Task | Outputs (`outputs/visualization/...`) |
| --- | --- |
| `classification` | `classification/family_v{1,2,3,4}.png`, `compare_top1_vs_{gmacs,params,latency}.png`, `compare_representatives.png`, `summary.{csv,md}` |
| `segmentation` | `segmentation/seg_miou.png`, `seg_class_iou.png`, `seg_training_curves.png`, `seg_miou_vs_cost.png`, `seg_vs_imagenet.png`, `summary.{csv,md}`, `class_iou.csv`, `seg_cost.csv` |
| `classification_images` | `classification/cls_samples.{png,csv}` |
| `segmentation_images` | `segmentation/seg_samples.{png,csv}` (loads `outputs/seg_<run>/final.weights.h5`) |

Use `--results_root` / `--output_dir` to read from or write to other folders (see `python -m src.visualization.<module> --help`).

---

## 6. Deployment (TFLite & Gradio Demo)

One representative model per MobileNet family is deployed for each task (7 classifiers: V1, V2, V3-Small, V3-Large, V4 ConvSmall / ConvMedium / HybridMedium; 7 matching LR-ASPP segmentation models), as listed in `src/deploy/model_zoo.py`. All models take an RGB `[1, S, S, 3]` float32 image in `[0, 255]`. Segmentation weights are loaded from `outputs/seg_<run>/final.weights.h5` (override with `--seg_runs_dir`).

```bash
# 1-2. Export SavedModels + model cards        -> outputs/deploy/saved_models/<task>/<name>/
bash scripts/deploy.sh export

# 3. Convert to TFLite fp32 / fp16 / int8       -> outputs/deploy/tflite/<task>/<name>/{fp32,fp16,int8}.tflite
bash scripts/deploy.sh convert

# 5. CPU latency of every TFLite model (LiteRT) -> outputs/deploy/tflite_benchmark.{csv,md}
bash scripts/deploy.sh benchmark

# export -> convert -> benchmark in one go
bash scripts/deploy.sh all

# Extra flags go to the module, e.g. a subset of models / precisions
bash scripts/deploy.sh convert --task segmentation --models v3_large --precisions int8
```

Gradio demo (classification, segmentation, and live webcam tabs) running the same `.tflite` files:

```bash
bash scripts/deploy.sh app                            # http://127.0.0.1:7860
bash scripts/deploy.sh app --host 0.0.0.0 --port 7861 # serve on the local network
```

Hugging Face Space: build a self-contained folder (LiteRT + Gradio only, no TensorFlow), then upload it with your own account:

```bash
bash scripts/deploy.sh space                          # -> outputs/deploy/hf_space/
hf auth login
hf upload <user>/<space> outputs/deploy/hf_space . --repo-type space
```

---

## 7. Device Selection (`--device`)

All evaluation, segmentation training, and benchmarking entrypoints accept `--device {auto,gpu,cpu}`:

- `--device auto` *(default)*: Uses GPU if visible to TensorFlow, otherwise falls back to CPU.
- `--device gpu`: Requires a visible CUDA GPU and raises an error immediately if none is detected.
- `--device cpu`: Hides all GPUs before building the model so execution runs strictly on CPU.
