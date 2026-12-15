"""Classification metrics of slim's eval_image_classifier.py, accumulated over batches.

Original metric definitions (tensorflow/models, commit bdd08dd):
https://github.com/tensorflow/models/blob/bdd08ddf6f23b0ee43f18dc3c531b0ca3daff9cd/research/slim/eval_image_classifier.py#L161-L168

    predictions = tf.argmax(logits, 1)
    'Accuracy': slim.metrics.streaming_accuracy(predictions, labels),
    'Recall_5': slim.metrics.streaming_recall_at_k(logits, labels, 5),

- Accuracy (Top-1): argmax of the logits equals the label. On ties argmax takes the
  lowest class index and NaN logits are skipped (same as tf.argmax).
- Recall_5 (Top-5): tf_slim computes mean(tf.nn.in_top_k(logits, labels, 5)). in_top_k counts
  the label as a hit when fewer than k classes have a strictly larger logit, so classes tied
  at the top-k boundary all count as hits; a row with a non-finite logit is never a hit.
Both are streaming means over all evaluated samples (total hits / total samples).
"""

import numpy as np


def count_argmax_correct(logits: np.ndarray, labels: np.ndarray) -> int:
    """Count samples whose argmax prediction equals the label (slim streaming_accuracy).

    Args:
        logits: Class scores, shape [B, num_classes].
        labels: Ground-truth class indices, shape [B], values in [0, num_classes).

    Returns:
        Number of correct samples (0..B).
    """
    # tf.argmax skips NaN while np.argmax returns the NaN position, so NaN is mapped to -inf first.
    comparable_logits = np.where(np.isnan(logits), -np.inf, logits)            # [B, num_classes]
    predictions = np.argmax(comparable_logits, axis=1)                          # [B], lowest index on ties
    return int(np.sum(predictions == labels))


def count_in_top_k(logits: np.ndarray, labels: np.ndarray, k: int) -> int:
    """Count samples whose label is in the top-k logits with tf.nn.in_top_k semantics.

    Args:
        logits: Class scores, shape [B, num_classes].
        labels: Ground-truth class indices, shape [B], values in [0, num_classes).
        k: Number of top predictions to consider.

    Returns:
        Number of samples (0..B) counted as hits by in_top_k.
    """
    label_logits = np.take_along_axis(logits, labels[:, None], axis=1)          # [B, 1]
    num_strictly_larger = np.sum(logits > label_logits, axis=1)                 # [B]
    row_is_finite = np.all(np.isfinite(logits), axis=1)                         # [B]
    return int(np.sum((num_strictly_larger < k) & row_is_finite))


class SlimClassificationMetrics:
    """Accumulate slim's eval metrics: Accuracy (Top-1) and Recall_5 (Top-5).

    Args:
        recall_k: k of the Recall_k metric (slim uses 5).
    """

    def __init__(self, recall_k: int = 5):
        self.recall_k = recall_k
        self.num_accuracy_hits = 0
        self.num_recall_hits = 0
        self.num_samples = 0

    def update(self, logits: np.ndarray, labels: np.ndarray) -> None:
        """Add one batch.

        Args:
            logits: Class scores (logits or softmax probabilities), shape [B, num_classes].
            labels: Ground-truth class indices, shape [B].
        """
        self.num_accuracy_hits += count_argmax_correct(logits, labels)
        self.num_recall_hits += count_in_top_k(logits, labels, self.recall_k)
        self.num_samples += len(labels)

    def compute(self) -> dict[str, float]:
        """Return the metrics in percent, e.g. {"top1": 71.8, "top5": 91.0, "num_samples": 50000}.

        top1 is slim's Accuracy and top5 is slim's Recall_5 (both x 100).
        """
        return {
            "top1": 100.0 * self.num_accuracy_hits / self.num_samples,
            f"top{self.recall_k}": 100.0 * self.num_recall_hits / self.num_samples,
            "num_samples": self.num_samples,
        }
