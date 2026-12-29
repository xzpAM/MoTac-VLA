"""Translate an observation from the UniVTAC evaluator into model inputs."""
import numpy as np

from .tactile import encode_live


def _array(value):
    return np.asarray(value.detach().cpu() if hasattr(value, "detach") else value)


def _jpeg(value):
    # Preserve the exact image convention used by the simulation socket client.
    import cv2

    rgb = _array(value).squeeze()
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3 or np.ptp(rgb) == 0:
        raise ValueError("invalid camera observation")
    ok, data = cv2.imencode(".jpg", rgb)
    if not ok:
        raise ValueError("failed to encode camera observation")
    return data.tobytes()


def from_observation(obs):
    """Return head/wrist JPEG bytes, qpos[8] and touch[288] without advancing physics."""
    head, wrist = (_jpeg(obs["observation"][key]["rgb"]) for key in ("head", "wrist"))
    q = _array(obs["embodiment"]["joint"]).reshape(-1)[:8].astype(np.float32, copy=True)
    touch, counts = encode_live(obs["tactile"])
    if min(counts) < 1 or q.shape != (8,) or not np.isfinite(q).all():
        raise ValueError("invalid marker or joint stream")
    return head, wrist, q, touch
