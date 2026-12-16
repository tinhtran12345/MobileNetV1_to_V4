"""Train a MobileNet + LR-ASPP semantic segmentation model on PASCAL VOC 2012 (+ SBD) from a YAML config.

Run from the project root:
    conda run -n ml_final python -m src.segmentation.train --config configs/seg_mobilenet_v3_large.yaml
    conda run -n ml_final python -m src.segmentation.train --config configs/seg_mobilenet_v3_large.yaml --resume
    # quick test: few steps on a subset of the training split
    conda run -n ml_final python -m src.segmentation.train --config configs/seg_mobilenet_v2.yaml \
        --total_steps 50 --steps_per_epoch 25 --batch_size 4 --max_images 200 --output_dir outputs/seg_test

Training data: `data.train_split` (trainaug = 10,582 VOC 2012 + SBD images) of `data.voc_dir`.
Training: SGD with momentum, linear warmup then polynomial learning-rate decay, decoupled weight decay
(not on biases / batch-norm parameters), pixel-wise cross-entropy ignoring label 255, optional
mixed precision. Every "epoch" (`train.steps_per_epoch` steps) the run folder gets:
- `latest.weights.h5`: model weights (for evaluation while training continues);
- `backup/`: full training state (weights, optimizer, epoch) used by `--resume`;
- `train_log.csv` (and `tensorboard/` when `train.tensorboard: true`, needs `pip install tensorboard`):
  loss and learning rate.
At the end `final.weights.h5` is written. Without `--resume` an existing backup is deleted and training
starts from ImageNet weights.
"""

import argparse
import shutil
from pathlib import Path

import tensorflow as tf
import tf_keras
import yaml

from src.data.voc_dataset import IGNORE_LABEL, VocSegmentationDataset
from src.models.segmentation_model import build_segmentation_model
from src.segmentation.common import add_common_arguments, load_segmentation_config
from src.utils.device import configure_device


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments (config, device, path overrides, resume, quick-test limits)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser)
    parser.add_argument("--resume", action="store_true", help="Continue from <output_dir>/backup if it exists")
    parser.add_argument("--total_steps", type=int, default=None, help="Override train.total_steps")
    parser.add_argument("--steps_per_epoch", type=int, default=None, help="Override train.steps_per_epoch")
    parser.add_argument("--batch_size", type=int, default=None, help="Override data.train_batch_size")
    parser.add_argument("--max_images", type=int, default=None, help="Use only the first N train images")
    return parser.parse_args()


class WarmupPolynomialDecay(tf_keras.optimizers.schedules.LearningRateSchedule):
    """Linear warmup from 0 to `base_learning_rate`, then polynomial decay to 0 at `total_steps`.

    Args:
        base_learning_rate: Peak learning rate reached after warmup.
        total_steps: Step at which the learning rate reaches 0.
        warmup_steps: Number of linear warmup steps.
        power: Exponent of the polynomial decay (0.9 in DeepLab).
    """

    def __init__(self, base_learning_rate: float, total_steps: int, warmup_steps: int, power: float):
        self.base_learning_rate = base_learning_rate
        self.total_steps = total_steps
        self.warmup_steps = warmup_steps
        self.power = power

    def __call__(self, step: tf.Tensor) -> tf.Tensor:
        """Return the learning rate (scalar float32) for optimizer step `step`."""
        step = tf.cast(step, tf.float32)
        warmup_learning_rate = self.base_learning_rate * (step + 1.0) / max(self.warmup_steps, 1)
        decay_progress = tf.clip_by_value(
            (step - self.warmup_steps) / max(self.total_steps - self.warmup_steps, 1), 0.0, 1.0)
        decayed_learning_rate = self.base_learning_rate * (1.0 - decay_progress) ** self.power
        return tf.where(step < self.warmup_steps, warmup_learning_rate, decayed_learning_rate)

    def get_config(self) -> dict:
        """Return the schedule config for serialization."""
        return {"base_learning_rate": self.base_learning_rate, "total_steps": self.total_steps,
                "warmup_steps": self.warmup_steps, "power": self.power}


def compute_masked_cross_entropy(labels: tf.Tensor, logits: tf.Tensor) -> tf.Tensor:
    """Mean pixel-wise cross-entropy over the pixels whose label is not `IGNORE_LABEL`.

    Args:
        labels: Ground-truth masks, shape [B, S, S], int32 in [0, K) or 255.
        logits: Class logits, shape [B, S, S, K], float32.

    Returns:
        Scalar loss, float32 (mean over all valid pixels of the batch).
    """
    labels = tf.cast(labels, tf.int32)
    valid_pixels = tf.cast(labels != IGNORE_LABEL, tf.float32)                 # [B, S, S]
    safe_labels = tf.where(labels == IGNORE_LABEL, 0, labels)                   # [B, S, S]
    pixel_losses = tf.nn.sparse_softmax_cross_entropy_with_logits(
        labels=safe_labels, logits=tf.cast(logits, tf.float32))                 # [B, S, S]
    return tf.reduce_sum(pixel_losses * valid_pixels) / tf.maximum(tf.reduce_sum(valid_pixels), 1.0)


class LearningRateLogger(tf_keras.callbacks.Callback):
    """Add the optimizer's current learning rate to the epoch logs (before CSVLogger / TensorBoard)."""

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        """Write `learning_rate` into `logs`."""
        logs["learning_rate"] = float(self.model.optimizer.learning_rate)


def build_optimizer(train_config: dict) -> tf_keras.optimizers.Optimizer:
    """Build SGD with momentum, the warmup + poly schedule and decoupled weight decay.

    Args:
        train_config: The config's `train` section.

    Returns:
        Optimizer whose weight decay skips biases and batch-norm gamma / beta.
    """
    learning_rate = WarmupPolynomialDecay(train_config["base_learning_rate"], train_config["total_steps"],
                                          train_config["warmup_steps"], train_config["poly_power"])
    optimizer = tf_keras.optimizers.SGD(learning_rate=learning_rate, momentum=train_config["momentum"],
                                        weight_decay=train_config["weight_decay"])
    optimizer.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
    return optimizer


def main() -> None:
    """Train one segmentation model and save its weights / logs under the config's output_dir."""
    args = parse_args()
    device_name = configure_device(args.device)
    config = load_segmentation_config(args)
    model_config, data_config, train_config = config["model"], config["data"], config["train"]
    if args.total_steps:
        train_config["total_steps"] = args.total_steps
    if args.steps_per_epoch:
        train_config["steps_per_epoch"] = args.steps_per_epoch
    if args.batch_size:
        data_config["train_batch_size"] = args.batch_size
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    backup_dir = output_dir / "backup"
    if not args.resume and backup_dir.exists():
        shutil.rmtree(backup_dir)
    (output_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    print(f"Running on {device_name}; output: {output_dir}")

    tf_keras.utils.set_random_seed(train_config["seed"])
    if train_config["mixed_precision"]:
        tf_keras.mixed_precision.set_global_policy("mixed_float16")

    train_dataset = VocSegmentationDataset(
        data_config["voc_dir"], data_config["train_split"], model_config["input_size"],
        data_config["train_batch_size"], is_training=True, min_scale=data_config["min_scale"],
        max_scale=data_config["max_scale"], shuffle_buffer=data_config["shuffle_buffer"], drop_remainder=True, repeat=True,
        max_images=args.max_images, seed=train_config["seed"],
    )
    print(f"Train images ({data_config['train_split']}): {len(train_dataset)}; "
          f"batch {data_config['train_batch_size']}; {train_config['total_steps']} steps")

    model = build_segmentation_model(model_config, pretrained=True)
    model.compile(optimizer=build_optimizer(train_config), loss=compute_masked_cross_entropy)
    print(f"Model {model.name}: {model.count_params() / 1e6:.2f}M parameters")

    num_epochs = -(-train_config["total_steps"] // train_config["steps_per_epoch"])   # ceil
    callbacks = [
        LearningRateLogger(),
        tf_keras.callbacks.BackupAndRestore(backup_dir=str(backup_dir)),
        tf_keras.callbacks.ModelCheckpoint(str(output_dir / "latest.weights.h5"), save_weights_only=True),
        tf_keras.callbacks.CSVLogger(str(output_dir / "train_log.csv"), append=args.resume),
    ]
    if train_config["tensorboard"]:
        callbacks.append(tf_keras.callbacks.TensorBoard(log_dir=str(output_dir / "tensorboard"), update_freq=100))
    model.fit(train_dataset.build(), epochs=num_epochs, steps_per_epoch=train_config["steps_per_epoch"],
              callbacks=callbacks, verbose=train_config.get("verbose", 1))
    model.save_weights(str(output_dir / "final.weights.h5"))
    print(f"Saved {output_dir / 'final.weights.h5'}")


if __name__ == "__main__":
    main()
