# Project Instructions

These instructions apply throughout this project.

## Project Context

- Task: Implement, run, and compare the MobileNet model families (V1, V2, V3) on concrete tasks and applications such as image segmentation and object detection.
- Env: conda env `ml_final` (Python 3.10), TensorFlow 2.22.0 + Keras 3; packages pinned in `requirements.txt` (`tf-keras` only for quantization code and Model Garden); `tf-models-official` 2.20.0 (Model Garden, `tf_keras`) is installed with `pip install --no-deps` (see README) because it pins `tensorflow~=2.20`. Separate conda env `mnv4_timm` (CPU torch + timm) is only a reference for checking converted MobileNetV4 weights against timm. Run from the project root as a module (imports use `src.`): `conda run -n ml_final python -m src.<module> --config configs/<model>.yaml`, e.g. `python -m src.eval.evaluate`. Code that imports Google's slim nets needs `PYTHONPATH=third_party/tf_models/research/slim`. tf_slim 1.1.0 on TF 2.22 needs two workarounds: set `tensorflow.python.framework.ops.Tensor = tf.Tensor` before importing tf_slim, and use `slim.batch_norm` with `updates_collections=None` (fused path).
- Layout:

  ```text
  final_project/
  ├── configs/                     # One YAML per model: model, data (source, tfrecord_dir, jpeg_dir, label_offset), eval, train, output_dir
  ├── data/                        # Datasets (not committed)
  │   ├── imagenet/val/            # ILSVRC-2012 val as <synset>/ILSVRC2012_val_*.JPEG (1000 x 50)
  │   ├── imagenet/tfrecord/       # Same images as slim TFRecords validation-*-of-00128 + labels.txt (labels 1..1000, 0 = background)
  │   └── coco/                    # COCO 2017: train2017/ (118,287), val2017/ (5,000), annotations/instances_*.json
  ├── checkpoints/google/          # Google weights (not committed)
  │   ├── mobilenet_v1/            # 32 slim checkpoints (16 float + 16 quant): .ckpt, .tflite, _frozen.pb
  │   ├── mobilenet_v2/            # 22 TF Hub SavedModels, 1001 logits (width < 1 = finegrain_classification_mode)
  │   └── mobilenet_v3/            # 4 TF Hub SavedModels: large/small x 1.0/0.75 (0.75 = finegrain); no minimalistic / uint8
  ├── checkpoints/timm/mobilenet_v4/    # 24 timm MobileNetV4 HF folders (model.safetensors + config.json, PyTorch; not committed)
  ├── checkpoints/garden/mobilenet_v4/  # 18 of them converted to the Model Garden model (model.weights.h5 + config.json; not committed)
  ├── third_party/tf_models/       # Sparse clone of tensorflow/models, research/slim only (not committed)
  ├── src/
  │   ├── models/
  │   │   ├── conv_blocks.py       # Shared blocks ported from slim (conv-BN-act, depthwise, inverted residual, SE, head)
  │   │   ├── mobilenet_v1.py      # Keras port of slim MobileNetV1
  │   │   ├── mobilenet_v2.py      # Keras port of slim MobileNetV2
  │   │   ├── mobilenet_v3.py      # Keras port of slim MobileNetV3 (large, small, *_minimalistic)
  │   │   ├── build_model.py       # Build a slim-port model from the config's model section
  │   │   ├── keras_mobilenet.py   # keras.applications MobileNet V1/V2/V3 builder (1000 classes / backbones)
  │   │   └── garden_mobilenet_v4.py  # tf-models-official MobileNetV4 classifier / backbone (tf_keras); timm-compatible mode (BN eps 1e-5, symmetric padding)
  │   ├── data/
  │   │   ├── preprocessing.py     # Slim Inception preprocessing: eval (central crop) and train (augmentation), plus timm eval crop; output [-1, 1]
  │   │   ├── datasets.py          # ImageNetValDataset (slim or timm eval preprocessing) / ImageNetTrainDataset (tfrecord or jpeg source)
  │   │   └── coco_dataset.py      # CocoDetectionDataset / CocoSegmentationDataset (80 classes + background)
  │   ├── tools/
  │   │   ├── extract_imagenet_val.py     # HF parquet -> imagenet/val/<synset>/*.JPEG
  │   │   ├── build_imagenet_tfrecord.py  # imagenet/val -> slim TFRecords
  │   │   ├── download_checkpoints.py     # Download Google V1 (.tgz) and V2/V3 (TF Hub) weights
  │   │   └── convert_timm_mobilenet_v4.py  # timm MobileNetV4 safetensors -> Model Garden .weights.h5 (--timm_names | --all)
  │   ├── utils/
  │   │   ├── metrics.py           # TopKAccuracy (top-1 / top-5)
  │   │   ├── device.py            # configure_device: --device auto | gpu | cpu (hide GPUs before building the model)
  │   │   └── seed.py              # Empty placeholder
  │   ├── eval/
  │   │   ├── evaluate.py          # ImageNet top-1 / top-5 eval from a config (--weights, --source, --max_batches); all eval scripts take --device
  │   │   ├── evaluate_keras_mobilenet.py  # ImageNet eval of keras.applications MobileNet V1/V2/V3 (--model, --alpha)
  │   │   └── evaluate_garden_mobilenet_v4.py  # ImageNet eval of Model Garden MobileNetV4 (--converted_dir | --model_id)
  │   └── train/
  │       └── train.py             # Placeholder (docstring only)
  ├── scripts/
  │   ├── eval_keras_mobilenet_v{1,2,3}.sh  # ImageNet eval per keras.applications pretrained config (<config> | all)
  │   └── eval_garden_mobilenet_v4.sh       # ImageNet-1k eval per converted timm MobileNetV4 checkpoint (<config> | all)
  ├── outputs/                     # Run results, e.g. outputs/<model>/eval_<source>.json (not committed)
  ├── logs/                        # Daily change logs
  ├── requirements.txt             # Pinned packages
  └── README.md                    # Setup and run commands
  ```

## Project Skills

- Before working on a task, read these skill files from disk and follow their applicable instructions. Read them again when beginning a new task so edits made during an existing chat are included:
  - `.agents/skills/plan-before-execute/SKILL.md`: workflow for tasks that change code, files, or project state (confirm context, propose a plan, wait for explicit approval, then execute).
  - `.agents/skills/coding-standards/SKILL.md`: coding conventions and change-log rules.
- Each skill file is the single maintained source for its rules: `plan-before-execute` for when and how to plan and get approval; `coding-standards` for coding conventions (naming, defensive checks, tensor shape annotations, type hints) and change-log rules (when to log, entry format, Sources, Estimate context). Do not duplicate those rules here.
