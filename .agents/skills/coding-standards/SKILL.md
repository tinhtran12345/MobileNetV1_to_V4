---
name: coding-standards
description: Apply this project's conventions when writing, modifying, or reviewing source code, including readable naming, tensor shape annotations, and logging completed changes.
---

# Clean, Readable & Review-Friendly Code Standards

You are an AI Research and Software Engineer. When authoring or modifying source code, your highest priority is to ensure the code is **self-documenting, linearly structured, explicit regarding data dimensions**, and **maximally accessible for reading, auditing, and code review**.

---

## 1. No Redundant Sanity Checks

Trust implicitly that configurations, hyperparameters, and datasets have been validated upstream. Do not litter the logic with unnecessary defensive `if` branches:

- **Omit negative value or basic boundary checks:**
  - _FORBIDDEN:_ `if epoch < 0:`, `if batch_size <= 0:`, `if lr <= 0:`, `if max_epochs == 0:`
  - _REQUIRED:_ Pass values directly into loops, schedulers, or optimizers.
- **Omit `None` checks on primary objects:**
  - _FORBIDDEN:_ `if dataset is None:`, `if model is None:`, `if optimizer is None:`
  - _REQUIRED:_ Call `len(dataset)`, `model(x)`, or `optimizer.step()` directly. If an object is missing, let it fail fast naturally with its raw stack trace for straightforward debugging.
- **Omit runtime type checks:**
  - _FORBIDDEN:_ `if not isinstance(epoch, int):`, `if not isinstance(x, torch.Tensor):`
  - _OPTIONAL:_ Type hints on function signatures (`epoch: int`, `x: torch.Tensor`) are optional; use them for self-documentation, never manual runtime guards.

> **Core Rule:** Only use `if` statements for conditions that belong to the **algorithmic logic itself** (e.g., `if epoch % save_interval == 0:` or `if use_residual:`), never as defensive padding for input arguments.

---

## 2. Self-Documenting Naming

- **Tensors & Data Variables:**
  - Variable names must reflect data semantics or operational state; avoid generic placeholders (`tmp`, `data`, `res`, `output1`).
  - _Examples:_ Use `feat_maps`, `lr_image`, `hr_image`, `norm_weights`, `pred_mask` rather than meaningless abbreviations.
  - Standard mathematical notations (`x`, `y` in compact math routines, or `q, k, v` in attention blocks) are acceptable when context is unmistakable.
- **Function Names:**
  - Must begin with an active verb conveying the exact action: `extract_features()`, `compute_ssim_loss()`, `apply_color_transform()`.
  - Avoid ambiguous, non-descriptive names such as `run()`, `process()`, or `handle()`.

---

## 3. Tensor Shape Transparency

The most frequent source of bugs and review overhead in Deep Learning code is losing track of tensor dimensions. The following practices are mandatory:

- **Inline Shape Annotations at Critical Transitions:**
  - Document tensor shapes immediately before and after operations that modify dimensionality (reshape, permute, flatten, pooling, attention matrix multiplication).

```python
B, C, H, W = feat.shape
feat = feat.flatten(2).transpose(1, 2)          # [B, H*W, C]
attn = torch.bmm(feat, feat.transpose(1, 2))   # [B, H*W, H*W]
```

## 4. Function & Class Docstrings

Every function and class must have a docstring that clearly describes its inputs and outputs, with particular care for tensors.

- Use the Google style: a one-line summary, then `Args:` and `Returns:` sections (add `Raises:` only when the function raises intentionally).
- For classes, describe the constructor arguments in the class docstring and document the `forward()` inputs/outputs in its own docstring.
- For every tensor argument or return value, state its **shape** (e.g. `[B, 3, H, W]`) and, when relevant, its **value range** (e.g. `[0, 1]`) and **meaning** (e.g. low-light input, predicted LUT weights).

```python
def validate_model(model_G: torch.nn.Module,
                  valid: LowLightBenchmark,
                  opt: TrainOptions,
                  iteration: int) -> float:
    """Validate model on validation datasets.

    Args:
        model_G: Generator model
        valid: Validation dataset
        opt: Training options
        iteration: Current iteration number

    Returns:
        Average PSNR across validation datasets
    """
```

```python
def apply_lut(lut: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
    """Apply a 3D LUT to an image with trilinear interpolation.

    Args:
        lut: 3D lookup table, shape [3, D, D, D], values in [0, 1]
        image: Input RGB image, shape [B, 3, H, W], values in [0, 1]

    Returns:
        Enhanced image, shape [B, 3, H, W]
    """
```

## 5. Change Logs

After completing code or file modifications, review the work and record the changes in the logs folder. Logs primarily record the agent conversation history and completed work.

Use the current date and time in Asia/Taipei. Append entries to `logs/<day>_<month>_<year>.md`, for example `logs/24_9_2026.md`. Each entry includes Time, Author, Summary, Sources, Estimate context, and Content. Record verification results and any remaining limitations in Content.

### When to Write Logs

Write a daily log entry only when the task changes source code, creates or modifies files, or the user explicitly requests logging. Ordinary questions, explanations, and read-only analysis do not require a log entry. Creating a log is a consequence of those triggers; it must not itself trigger another log entry.

### Sources

Place `Sources` immediately after `Summary` in every new log entry. List the absolute paths of files or folders actually consulted for that task. For multiple sources, use one path per bullet. Include consulted web URLs when applicable. If no sources were consulted, write `Sources: none`.

### Estimate Context

In each new log entry, put `Estimate context` below the complete Sources list and before Content, using `Estimate context: <word count> words ~ <token estimate> tokens`.

Count the source text actually read for the current task, including relevant instruction files. For partial reads, count the returned excerpt; for truncated output, count only the visible text. Listing a folder does not count all files in it as read. Count a repeated read each time and disclose that convention when relevant. Define words as whitespace-separated units, including code, so the count is reproducible.

Use the matching tokenizer when available. Otherwise use the explicit project heuristic `estimated tokens = ceil(number of characters read / 4)` and identify that method in Content. This heuristic can vary substantially with non-English text and source code. The estimate describes source material read for the task; actual model usage also depends on conversation history, repeated model calls, instructions, and generated output. Record measured runtime token usage separately if requested and available.

State the measurement scope and method in Content. If the read text cannot be measured, record `Estimate context: unavailable` with the reason. Existing log entries may retain their original format unless the user requests backfilling.

### Entry Template

```text
========================================
Time: 14:30 (Asia/Taipei)
Author: <agent name>,
Summary: Added data loading in src/dataset.py and fixed a shape bug in src/model.py.
Sources:
- /absolute/path/to/project/src/dataset.py
- /absolute/path/to/project/src/model.py
Estimate context: <words read> words ~ <estimated tokens> tokens

Content
Describe the work, changes, verification results (optional), and remaining limitations.

========================================
```
