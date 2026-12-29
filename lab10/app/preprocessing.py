import hashlib
import math
from typing import Any
import numpy as np

from lab10.app.config import IMAGE_H, IMAGE_W, MEAN, NORM_MAX, NORM_MIN, STD


def normalize_uint8(raw_28x28: np.ndarray) -> np.ndarray:
    """Convert raw uint8 [0, 255] 28x28 image to float32 tensor (1, 1, 28, 28)."""
    arr = np.asarray(raw_28x28)
    if arr.shape != (IMAGE_H, IMAGE_W):
        raise ValueError(f"Expected raw image shape ({IMAGE_H}, {IMAGE_W}), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Raw image contains NaN or Inf values.")
    if arr.min() < 0 or arr.max() > 255:
        raise ValueError(f"Raw pixel values must be in [0, 255], got [{arr.min()}, {arr.max()}].")
    norm = ((arr.astype(np.float32) / 255.0) - MEAN) / STD
    return norm.astype(np.float32).reshape(1, 1, IMAGE_H, IMAGE_W)


def validate_normalized_image(image: Any) -> np.ndarray:
    """Validate 28x28 grayscale float32 normalized payload and return shape (1, 1, 28, 28)."""
    if not isinstance(image, list):
        raise ValueError(f"Expected 'image' to be a 28x28 nested list, got {type(image).__name__}.")
    if len(image) != IMAGE_H:
        raise ValueError(f"Invalid image shape: expected {IMAGE_H} rows, got {len(image)}.")

    rows = []
    for r_idx, row in enumerate(image):
        if not isinstance(row, list):
            raise ValueError(f"Invalid image shape: row {r_idx} must be a list of length {IMAGE_W}.")
        if len(row) != IMAGE_W:
            raise ValueError(f"Invalid image shape: row {r_idx} expected {IMAGE_W} values, got {len(row)}.")
        clean_row = []
        for c_idx, val in enumerate(row):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(
                    f"Invalid pixel value at ({r_idx}, {c_idx}): expected a finite number, got {val!r}."
                )
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"Invalid pixel value at ({r_idx}, {c_idx}): NaN or Inf values are not allowed.")
            clean_row.append(fval)
        rows.append(clean_row)

    arr = np.asarray(rows, dtype=np.float32)
    vmin, vmax = float(arr.min()), float(arr.max())
    if vmin < NORM_MIN or vmax > NORM_MAX:
        raise ValueError(
            f"Pixel values out of normalized range [{NORM_MIN}, {NORM_MAX}]: "
            f"observed min={vmin:.4f}, max={vmax:.4f}. "
            f"Expected float32 normalized with mean={MEAN}, std={STD}."
        )
    return arr.reshape(1, 1, IMAGE_H, IMAGE_W)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last dimension."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def input_sha256(tensor: np.ndarray) -> str:
    """Deterministic SHA-256 hex digest of contiguous float32 bytes."""
    return hashlib.sha256(np.ascontiguousarray(tensor, dtype=np.float32).tobytes()).hexdigest()
