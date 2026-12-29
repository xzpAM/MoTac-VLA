"""Use the same 6x8 averages for any number of live sensor markers."""

import numpy as np
from settings import WIDTH


def finger(depth, marker):
    d = np.asarray(depth, dtype=np.float32)
    m = np.asarray(marker, dtype=np.float32)
    if (
        d.shape[1:] != (240, 320)
        or m.ndim != 4
        or m.shape[:2] != (len(d), 2)
        or m.shape[-1] != 2
        or m.shape[2] < 1
    ):
        raise ValueError((d.shape, m.shape))
    if not np.isfinite(d).all() or not np.isfinite(m).all():
        raise ValueError("nonfinite tactile signal")
    # Average marker displacement in bins anchored to the reference grid.
    x, y = np.moveaxis(m[:, 0], -1, 0)
    index = np.clip(y // 40, 0, 5).astype(int) * 8 + np.clip(x // 40, 0, 7).astype(int)
    index = (index + np.arange(len(d))[:, None] * 48).ravel()
    count = np.bincount(index, minlength=len(d) * 48).clip(1)
    flow = (m[:, 1] - m[:, 0]).reshape(-1, 2)
    fields = [(34 - d.reshape(-1, 6, 40, 8, 40).mean(axis=(2, 4))).reshape(-1) / 8]
    for i in range(2):
        fields.append(np.bincount(index, weights=flow[:, i], minlength=len(count)) / count / 20)
    return np.stack(fields, axis=1).reshape(len(d), -1).astype("f")


def encode_live(obs):
    def convert(data):
        return np.asarray(data.detach().cpu() if hasattr(data, "detach") else data).squeeze()[None]

    both = []
    counts = []
    for side in ("left", "right"):
        data = next(obs[side + "_" + s] for s in ("gsmini", "tactile") if side + "_" + s in obs)
        counts.append(convert(data["marker"]).shape[2])
        both.append(finger(convert(data["depth"]), convert(data["marker"]))[0])
    result = np.concatenate(both)
    if result.shape != (WIDTH,):
        raise ValueError("unexpected tactile dimensions")
    return result, counts
