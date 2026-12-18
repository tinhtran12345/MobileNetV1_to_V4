# Project Instructions

These instructions apply throughout this project.

## Project Context

- Task: Implement, run, and compare the MobileNet model families (V1, V2, V3, V4) on concrete tasks and applications such as image classification, semantic segmentation, and object detection.
- Env: conda env `ml_final` (Python 3.10), TensorFlow 2.22.0 + Keras 3; packages pinned in `requirements.txt` (`tf-keras` for quantization code, Model Garden, and unified V1-V4 segmentation models); `tf-models-official` 2.20.0 (Model Garden, `tf_keras`) is installed with `pip install --no-deps` (see README) because it pins `tensorflow~=2.20`. Separate conda env `mnv4_timm` (CPU torch + timm) is only a reference for checking converted MobileNetV4 weights against timm. Run from the project root as a module (imports use `src.`): `conda run -n ml_final python -m src.<module> ...`, e.g. `python -m src.segmentation.train --config configs/seg_mobilenet_v3_large.yaml`. Code that imports Google's slim nets needs `PYTHONPATH=third_party/tf_models/research/slim`. tf_slim 1.1.0 on TF 2.22 needs two workarounds: set `tensorflow.python.framework.ops.Tensor = tf.Tensor` before importing tf_slim, and use `slim.batch_norm` with `updates_collections=None` (fused path).
- Layout:

  ```text
  final_project/
  ├── .agents/skills/              # Project agent skills (plan-before-execute, coding-standards)
  ├── configs/                     # Experiment YAMLs: seg_mobilenet_{v1,v2,v3_large,v3_small,v4_conv_small,v4_conv_medium,v4_conv_large,v4_hybrid_medium,v4_hybrid_large}.yaml
  ├── data/                        # Datasets (not committed)
  │   ├── imagenet/val/            # ILSVRC-2012 val as <synset>/ILSVRC2012_val_*.JPEG (1000 x 50)
  │   ├── imagenet/tfrecord/       # Same images as slim TFRecords validation-*-of-00128 + labels.txt (labels 1..1000, 0 = background)
  │   ├── pascal_voc/              # PASCAL VOC 2012 + SBD: VOCdevkit/VOC2012/JPEGImages/, SegmentationClassAug/, {trainaug,train,val}.txt (10,582 / 1,464 / 1,449; 21 classes + 255 ignore)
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
  │   │   ├── conv_blocks.py          # Shared blocks ported from slim (conv-BN-act, depthwise, inverted residual, SE, head)
  │   │   ├── mobilenet_v1.py         # Keras 3 port of slim MobileNetV1
  │   │   ├── mobilenet_v2.py         # Keras 3 port of slim MobileNetV2
  │   │   ├── mobilenet_v3.py         # Keras 3 port of slim MobileNetV3 (large, small, *_minimalistic)
  │   │   ├── build_model.py          # Build a slim-port model from the config's model section
  │   │   ├── keras_mobilenet.py      # keras.applications MobileNet V1/V2/V3 builder (1000 classes / backbones)
  │   │   ├── garden_mobilenet_v4.py  # tf-models-official MobileNetV4 classifier / backbone (tf_keras, output_stride support, timm-compatible BN eps 1e-5 & symmetric padding)
  │   │   └── segmentation_model.py   # Unified tf_keras MobileNet V1-V4 (output stride 16) + shared LR-ASPP semantic segmentation models
  │   ├── data/
  │   │   ├── preprocessing.py     # Slim Inception preprocessing: eval (central crop) and train (augmentation), plus timm eval crop; output [-1, 1]
  │   │   ├── datasets.py          # ImageNetValDataset (slim or timm eval preprocessing) / ImageNetTrainDataset (tfrecord or jpeg source)
  │   │   ├── voc_dataset.py       # VocSegmentationDataset (PASCAL VOC 2012 + SBD, 21 classes, ignore label 255)
  │   │   └── coco_dataset.py      # CocoDetectionDataset / CocoSegmentationDataset (80 classes + background)
  │   ├── segmentation/
  │   │   ├── common.py            # Shared YAML config loader & CLI overrides (--config, --device, --data_root, --checkpoint_dir, --output_dir)
  │   │   ├── train.py             # PASCAL VOC 2012 LR-ASPP training (SGD + warmup/poly LR, decoupled WD, mixed precision, BackupAndRestore --resume)
  │   │   ├── evaluate.py          # PASCAL VOC 2012 val mIoU & pixel accuracy evaluation at original resolution
  │   │   ├── benchmark.py         # Parameter count, TF profiler FLOPs/GMACs, and GPU/CPU inference latency
  │   │   └── summarize.py         # Aggregate outputs/seg_*/{eval,benchmark}.json into Markdown & CSV comparison tables
  │   ├── tools/
  │   │   ├── extract_imagenet_val.py       # HF parquet -> imagenet/val/<synset>/*.JPEG
  │   │   ├── build_imagenet_tfrecord.py    # imagenet/val -> slim TFRecords
  │   │   ├── download_checkpoints.py       # Download Google V1 (.tgz) and V2/V3 (TF Hub) weights
  │   │   ├── download_pascal_voc.py        # Download & merge PASCAL VOC 2012 + SBD trainaug (--cleanup_archives, --prune_unused)
  │   │   ├── convert_timm_mobilenet_v4.py  # timm MobileNetV4 safetensors -> Model Garden .weights.h5 (--timm_names | --all)
  │   │   └── eval_tflite.py                # Float32 / uint8 / int8 TFLite ImageNet validation
  │   ├── utils/
  │   │   ├── metrics.py           # SlimClassificationMetrics (top-1 / top-5) and MeanIoU (confusion-matrix mIoU & pixel accuracy)
  │   │   ├── checkpoint.py        # Load Keras 3 .weights.h5 or Google TF-Slim .ckpt weights (EMA-aware)
  │   │   ├── device.py            # configure_device: --device auto | gpu | cpu (hide GPUs before building the model)
  │   │   └── seed.py              # Empty placeholder
  │   ├── eval/
  │   │   ├── evaluate.py                   # ImageNet top-1 / top-5 eval of slim-port models from a config; all eval scripts take --device
  │   │   ├── evaluate_keras_mobilenet.py   # ImageNet eval of keras.applications MobileNet V1/V2/V3 (--model, --alpha, --input_size)
  │   │   ├── evaluate_garden_mobilenet_v4.py  # ImageNet eval of Model Garden MobileNetV4 (--converted_dir | --model_id)
  │   │   ├── benchmark_classification.py   # Classification params, TF profiler GMACs/FLOPs, and batch-1 GPU/CPU latency (V1-V4)
  │   │   └── summarize_classification.py   # Aggregate outputs/{keras,garden}_*/{eval_*,benchmark}.json into cls_summary.{md,csv}
  │   ├── visualization/
  │   │   ├── common.py                          # Result-file discovery (recursive under outputs/, skips backups), V1-V4 palette/markers, axis style, tables
  │   │   ├── plot_classification.py             # ImageNet-1k charts: per-family V1-V4 plots, top-1 vs GMACs / params / latency (Pareto), summary.{csv,md}
  │   │   ├── plot_segmentation.py               # VOC charts: mIoU, per-class IoU heatmap, training curves, mIoU vs cost / vs ImageNet top-1, summary.{csv,md}
  │   │   ├── visualize_classification_images.py # Top-3 predictions of the 7 deployed classifiers on ImageNet val samples (cls_samples.{png,csv})
  │   │   └── visualize_segmentation_images.py   # Masks of the 8 trained LR-ASPP models on VOC val samples (seg_samples.{png,csv})
  │   ├── deploy/                  # Not committed (.gitignore)
  │   │   ├── model_zoo.py           # Deployed models (7 classifiers, 7 LR-ASPP + V4 ConvLarge for the report), DEFAULT_SEG_RUNS_DIR = outputs
  │   │   ├── preprocess.py          # Shared pre/post-processing: classification center crop, segmentation gray padding; [0, 255] RGB input
  │   │   ├── export_models.py       # Step 1-2: SavedModels ([1, S, S, 3] in [0, 255]) + model_card.json -> outputs/deploy/saved_models/
  │   │   ├── convert_tflite.py      # Step 3: TFLite fp32 / fp16 / int8 (calibrated) + agreement check -> outputs/deploy/tflite/
  │   │   ├── tflite_runtime.py      # TFLiteModel: LiteRT interpreter wrapper (XNNPACK when accepted)
  │   │   ├── benchmark_tflite.py    # Step 5: TFLite CPU latency (median / p90, 1 and 4 threads) -> outputs/deploy/tflite_benchmark.{csv,md}
  │   │   ├── app_gradio.py          # Step 6: Gradio demo (classification, segmentation, webcam tabs) on the TFLite models
  │   │   └── package_hf_space.py    # Hugging Face Space folder (LiteRT + Gradio, no TensorFlow) -> outputs/deploy/hf_space/
  │   └── train/
  │       └── train.py             # Placeholder (docstring only)
  ├── scripts/
  │   ├── eval_keras_mobilenet_v{1,2,3}.sh  # ImageNet eval per keras.applications pretrained config (<config> | all)
  │   ├── eval_garden_mobilenet_v4.sh       # ImageNet-1k eval per converted timm MobileNetV4 checkpoint (<config> | all)
  │   ├── benchmark_cls.sh                  # Benchmark classification params, GMACs, and GPU/CPU latency (main | v1 | v2 | v3 | v4 | all)
  │   ├── train_seg.sh                      # Train PASCAL VOC 2012 LR-ASPP segmentation configs (<config> | all)
  │   ├── eval_seg.sh                       # Evaluate PASCAL VOC 2012 val mIoU (<config> | all)
  │   ├── benchmark_seg.sh                  # Benchmark segmentation params, GMACs, and GPU/CPU latency (<config> | all)
  │   ├── seg/                              # common.sh + run_<model>.sh per config: [all | train | eval | benchmark], logs to outputs/seg_<model>/logs/
  │   ├── plot_results.sh                   # Charts & tables -> outputs/visualization/ (all | classification | segmentation | classification_images | segmentation_images)
  │   ├── deploy.sh                         # src.deploy steps (export | convert | benchmark | app | space | all)
  │   └── visualize_results.sh              # Obsolete, fully commented out (replaced by plot_results.sh)
  ├── outputs/                     # Run results (not committed), one folder per run directly under outputs/:
  │   ├── keras_mobilenet_*/, garden_mobilenetv4_*/  # eval_tfrecord_<date>.json, benchmark.json
  │   ├── seg_mobilenet_<backbone>/                  # config.yaml, {final,latest}.weights.h5, backup/, train_log.csv, eval.json, benchmark.json, logs/
  │   ├── visualization/{classification,segmentation}/  # PNG charts, summary.{csv,md}, *_samples.{png,csv}
  │   └── deploy/                                    # saved_models/, tflite/, tflite_benchmark.{csv,md}, imagenet_labels.txt, hf_space/
  ├── report/                      # Written report report.md / report_en.md + figures/{classification,segmentation}/ (not committed)
  ├── logs/                        # Daily change logs (not committed)
  ├── requirements.txt             # Pinned packages
  └── README.md                    # Setup and run commands
  ```

## Project Skills

- Before working on a task, read these skill files from disk and follow their applicable instructions. Read them again when beginning a new task so edits made during an existing chat are included:
  - `.agents/skills/plan-before-execute/SKILL.md`: workflow for tasks that change code, files, or project state (confirm context, propose a plan, wait for explicit approval, then execute).
  - `.agents/skills/coding-standards/SKILL.md`: coding conventions and change-log rules.
- Each skill file is the single maintained source for its rules: `plan-before-execute` for when and how to plan and get approval; `coding-standards` for coding conventions (naming, defensive checks, tensor shape annotations, type hints) and change-log rules (when to log, entry format, Sources, Estimate context). Do not duplicate those rules here.
