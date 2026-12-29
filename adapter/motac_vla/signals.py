"""Shared offline/online representation. A command at index i drives i -> i+1."""

from io import BytesIO

import numpy as np
from PIL import Image

from .config import LOWER, UPPER


def frame(x, size):
    if isinstance(x, np.ndarray) and x.ndim == 3:
        if x.dtype != np.uint8 or x.shape[-1] != 3:
            raise ValueError("raw images must be RGB uint8 HWC")
        im = Image.fromarray(x)
    else:
        im = Image.open(BytesIO(bytes(x))).convert("RGB")
    return np.asarray(im.resize((size, size), Image.Resampling.BILINEAR))


def joints(x):
    a = np.asarray(x, dtype=np.float32)
    if a.shape != (8,) or not np.isfinite(a).all():
        raise ValueError("expected finite qpos[8]")
    return a


def scale(c):
    return np.array([c.arm_scale] * 7 + [c.grip_scale], np.float32)


def decode(y, q, c):
    y = np.asarray(y, dtype=np.float32)
    if y.shape != (c.horizon, 8) or not np.isfinite(y).all():
        raise ValueError("bad network prediction")
    result = y * scale(c)
    result[:, :7] += joints(q)[:7]
    return result


def guard(target, current, c):
    """Bound absolute targets relative to the latest measurement, also mid-chunk."""
    target, current = joints(target), joints(current)
    lo = np.array(LOWER)
    hi = np.array(UPPER)
    lo[:7] = np.maximum(lo[:7] + 0.005, current[:7] - c.max_step + 1e-7)
    hi[:7] = np.minimum(hi[:7] - 0.005, current[:7] + c.max_step - 1e-7)
    if (lo > hi).any():
        raise ValueError("current arm state outside feasible command range")
    return np.clip(target, lo, hi).astype(np.float32)
