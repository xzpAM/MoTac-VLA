"""Prepare a single task's cached inputs from original UniVTAC Isaac Sim 4.5 HDF5 files."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import settings as s
from adapter.motac_vla.config import LOWER, UPPER
from adapter.motac_vla.signals import frame
from adapter.motac_vla.tactile import finger
from data import SCALE, episode_targets


def projected_targets(q):
    """Anchor all future arm positions to q[t]. Clamp only the commanded fingers."""
    if q.ndim != 2 or q.shape[1] != 8 or len(q) < 5 or not np.isfinite(q).all():
        raise ValueError("invalid joint stream")
    if (np.any(q[:, 7] < -.001) or np.any(q[:, 7] > .041) or
            np.any(q[1:, :7] < np.asarray(LOWER[:7]) - 1e-6) or
            np.any(q[1:, :7] > np.asarray(UPPER[:7]) + 1e-6) or
            np.any(np.abs(np.diff(q[:, :7], axis=0)) > .05 + 1e-6)):
        raise ValueError("trajectory exceeds the command envelope")
    n = len(q) - 1
    y = np.zeros((n, s.HORIZON, 8), dtype=np.float32)
    valid = np.arange(n)[:, None] + np.arange(s.HORIZON) < n
    for k in range(s.HORIZON):
        y[:n-k, k, :7] = q[k+1:, :7] - q[:n-k, :7]
        y[:n-k, k, 7] = np.clip(q[k+1:, 7], 0, .039)
    return episode_targets(q[:-1], y / SCALE, valid)


def use_prefix(f, task, index):
    q = f["embodiment/joint"][:, :8].astype(np.float32)
    ticks = f["step"][:].reshape(-1)
    n = len(q)
    if len(ticks) != n or "command/qpos" in f:
        raise ValueError("unexpected control stream")
    if (task, index) == ("lift_can", 62):
        # The authenticated episode appends a repeated segment after a completed release.
        pose = f["actor/can_d4"][227]
        upright = abs(2 * (pose[4] * pose[6] - pose[3] * pose[5]))
        if not (n == 256 and list(ticks[227:229]) == [594, 586]
                and list(f["atom/id"][227:229]) == [10, 6]
                and np.max(np.abs(q[228, :7] - q[227, :7])) > .5
                and q[227, 7] > .038 and pose[2] < .01 and upright > .99):
            raise ValueError("unexpected can episode boundary")
        q, ticks = q[:228], ticks[:228]
    if not np.all(np.diff(ticks) == 2):
        raise ValueError("demonstration clock discontinuity")
    return q, n


def convert_episode(f, task, index):
    q, raw = use_prefix(f, task, index)
    y, mask = projected_targets(q)
    n = len(q) - 1
    views = []
    for name in ("head", "wrist"):
        samples = f[f"observation/{name}/rgb"]
        if len(samples) != raw:
            raise ValueError("incomplete camera stream")
        views.append(np.stack([frame(img, 224) for img in samples[:n]]))
    rgb = np.stack(views, axis=1)
    if not np.ptp(rgb, axis=(2, 3, 4)).all():
        raise ValueError("empty camera frame")
    fingers = []
    for side in ("left", "right"):
        group = f[f"tactile/{side}_gsmini"]
        if len(group["depth"]) != raw or len(group["marker"]) != raw:
            raise ValueError("incomplete tactile stream")
        fingers.append(finger(group["depth"][:n], group["marker"][:n]))
    touch = np.concatenate(fingers, axis=1)
    if touch.shape != (n, s.WIDTH) or not np.isfinite(touch).all():
        raise ValueError("invalid sensor cache")
    return q[:-1], rgb, touch, y, mask, raw


def build(task, source, dest):
    import h5py
    src = s.sources()
    for folder in ("rgb", "touch"):
        (dest / folder).mkdir()
    images, sensors = [], []
    for i in range(100):
        key = f"{task}/hdf5/{i}.hdf5"
        path = source / key
        if s.digest(path) != src["files"][key]:
            raise ValueError(f"unrecognized demonstration {path}")
        with h5py.File(path, "r") as f:
            q, rgb, touch, y, m, raw = convert_episode(f, task, i)
        a, b = (dest / d / f"{task}_{i}.npy" for d in ("rgb", "touch"))
        np.save(a, rgb, allow_pickle=False)
        np.save(b, touch, allow_pickle=False)
        np.savez(a.with_suffix(".npz"), q=q, y=y, m=m)
        record = dict(task=task, id=i, n=len(q))
        images.append(dict(**record, sha=src["files"][key], rgb=s.digest(a),
                           labels=s.digest(a.with_suffix(".npz")), excluded_tail=raw-len(q)-1))
        sensors.append(dict(**record, hash=s.digest(b)))
        if (i+1) % 10 == 0:
            print(task, i+1, "episodes", flush=True)
    a, b = (dest / d / "ready.json" for d in ("rgb", "touch"))
    a.write_text(json.dumps(images, sort_keys=True))
    b.write_text(json.dumps(dict(rgb=s.digest(a), history=s.HISTORY, width=s.WIDTH, rows=sensors)))
    receipt = dict(task=task, revision=src["revision"], rgb=s.digest(a), touch=s.digest(b))
    (dest / "prepared.json").write_text(json.dumps(receipt, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="path to isaac45")
    parser.add_argument("--task", choices=s.TASKS, required=True)
    args = parser.parse_args()
    target = s.DATA_ROOT / args.task
    if target.exists():
        raise FileExistsError(f"retain existing cache {target} or choose a new MOTAC_DATA_ROOT")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{args.task}-", dir=target.parent) as tmp:
        folder = Path(tmp) / args.task
        folder.mkdir()
        build(args.task, args.source, folder)
        folder.rename(target)
    print("Prepared", target)


if __name__ == "__main__":
    main()
