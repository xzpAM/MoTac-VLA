"""Causal, episode-local camera, sensor and action windows on pinned caches."""
from bisect import bisect_right
import json

import numpy as np
import torch
from settings import (
    TASK, TASKS, DATA_ROOT, digest, WORLD, HORIZON, HISTORY,
    WIDTH, TRAIN_IDS, VALID_IDS, RGB_IDS, TOUCH_IDS, is_fixed, sources,
)

RATES = {"dinov3": 5e-6, "bert": 3e-6, "fusion": 2e-5, "act": 5e-5, "output": 2e-4}
SCALE = np.array([.05] * 7 + [.039], dtype=np.float32)


def paths(task):
    base = DATA_ROOT / task
    return base / "rgb", base / "touch"


def catalogue_ids(task=TASK):
    rgb, touch = paths(task)
    return digest(rgb / "ready.json"), digest(touch / "ready.json")


def load_split():
    """Authenticate catalogues and preserve the original 80/20 split and order."""
    if TRAIN_IDS != tuple(i for i in range(100) if i % 5) or VALID_IDS != tuple(range(0, 100, 5)):
        raise ValueError("expected every fifth episode held out")
    tr, va, cache = _catalogue(TASK)
    for field in ("sha", "labels", "rgb"):
        if {r[field] for r in tr} & {r[field] for r in va}:
            raise ValueError(f"training and validation share {field} content")
    return tr, va, cache


def _catalogue(task):
    pix, cache = paths(task)
    rgb_path, touch_path = pix / "ready.json", cache / "ready.json"
    rgb_id, touch_id = catalogue_ids(task)
    if (rgb_id, touch_id) != (RGB_IDS[task], TOUCH_IDS[task]):
        receipt = pix.parent / "prepared.json"
        if not receipt.exists() or json.loads(receipt.read_text()) != dict(
            task=task, revision=sources()["revision"], rgb=rgb_id, touch=touch_id,
        ):
            raise ValueError(f"{task} cache digest mismatch")
    rgb = json.loads(rgb_path.read_text())
    touch = json.loads(touch_path.read_text())
    if (touch["rgb"], touch["history"], touch["width"]) != (rgb_id, HISTORY, WIDTH):
        raise ValueError("tactile metadata does not match RGB or policy")
    expected = {(task, i) for i in range(100)}

    def index(rows):
        rows = [r for r in rows if r["task"] == task]
        result = {(r["task"], r["id"]): r for r in rows}
        if len(rows) != len(expected) or set(result) != expected:
            raise ValueError("duplicate, missing or foreign episode")
        return result

    images, sensors = index(rgb), index(touch["rows"])
    original = sources()["files"]
    keys = [(task, i) for i in TRAIN_IDS + VALID_IDS]
    for key in keys:
        if images[key]["sha"] != original[f"{task}/hdf5/{key[1]}.hdf5"]:
            raise ValueError(f"unexpected demonstration digest: {key}")
        n = images[key]["n"]
        if type(n) is not int or n < 1 or n != sensors[key]["n"]:
            raise ValueError(f"inconsistent episode lengths: {key}")
    tr = [images[task, i] for i in TRAIN_IDS]
    va = [images[task, i] for i in VALID_IDS]
    counts = {"insert_hole": (13439, 3274), "insert_tube": (15140, 3539), "lift_can": (15281, 3836),
              "lift_bottle": (24328, 6104), "pull_out_key": (16235, 3891)}
    if (sum(r["n"] for r in tr), sum(r["n"] for r in va)) != counts[task]:
        raise ValueError("unexpected frame count")
    return tr, va, sensors


def episode_targets(q, y, m):
    """Validate four observed projected controls per anchor. Preserve the cache exactly."""
    n = len(q)
    if (n == 0 or q.shape != (n, 8) or y.shape != (n, HORIZON, 8)
            or m.shape != (n, HORIZON) or m.dtype != np.bool_ or q.dtype != np.float32
            or y.dtype != np.float32 or not np.isfinite(q).all() or not np.isfinite(y).all()):
        raise ValueError("invalid four-step cache")
    valid = np.arange(n)[:, None] + np.arange(HORIZON) < n
    if not np.array_equal(m, valid) or np.any(y[~m]):
        raise ValueError("cached action mask contains a gap or invalid padding")
    if np.min(y[..., 7]) < 0 or np.max(y[..., 7]) > 1:
        raise ValueError("finger label outside projected actuator range")
    first = y[:, 0] * SCALE
    first[:, :7] += q[:, :7]
    states = q.copy()
    states[:, 7] = states[:, 7].clip(0, SCALE[7])
    np.testing.assert_allclose(first[:-1], states[1:], atol=5e-7, rtol=0)
    for h in range(1, HORIZON):
        end = max(0, n-h)
        dest = y[:end, h] * SCALE
        dest[:, :7] += q[:end, :7]
        np.testing.assert_allclose(dest, first[h:], atol=5e-7, rtol=0)
    return y, m


def prepare_episode(q, touch, rate=1.0, task=TASK):
    """Use expert-time windows in training. The live policy samples at the controller rate."""
    from feedback import kinematics, tactile_features
    if (task not in TASKS or q.shape != (len(q), 8) or not len(q)
            or touch.shape != (len(q), WIDTH) or touch.dtype != np.float32
            or not np.isfinite(q).all() or not np.isfinite(touch).all()):
        raise ValueError("invalid sensor/robot data")
    i = np.arange(len(q))
    tactile = tactile_features(touch, touch[0], i, rate)
    return np.concatenate((kinematics(q, i, rate, task=task), tactile), axis=1)


IMAGE_SHAPE = (2, 224, 224, 3)
IMAGE_BYTES = int(np.prod(IMAGE_SHAPE))


def cache_plan(tr, va, free):
    """Preserve activation headroom, preferring resident training frames over validation."""
    # Includes DDP/AdamW, the two-camera microbatch, features, and allocator slack.
    remaining = free - 44 * 2**30
    decision = []
    for records in (tr, va):
        need = sum(r["n"] for r in records) * IMAGE_BYTES
        decision.append(remaining >= need)
        if decision[-1]:
            remaining -= need
    return tuple(decision)


class MappedFrames:
    """Gather from file-backed pages on low-memory devices, without a second full copy."""

    def __init__(self):
        self.clips, self.ends = [], []

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def append(self, clip):
        self.ends.append(len(self) + len(clip))
        self.clips.append(clip)

    def frame(self, i):
        if not 0 <= i < len(self):
            raise IndexError(i)
        j = bisect_right(self.ends, i)
        return self.clips[j][i - (self.ends[j - 1] if j else 0)]

    def gather(self, ix, device):
        host = torch.empty((len(ix), *IMAGE_SHAPE), dtype=torch.uint8,
                           pin_memory=device.type == "cuda")
        torch.stack([self.frame(i) for i in ix.tolist()], out=host)
        return host.to(device, non_blocking=True)


class Pixels:
    def __init__(self, records, rank, *, device="cuda", resident=True):
        self.counts = (sum(r["n"] for r in records),)
        count = sum(self.counts)
        self.rgb = (torch.empty((count, *IMAGE_SHAPE), dtype=torch.uint8, device=device)
                    if resident else MappedFrames())
        labels = []
        offset = 0
        for j, r in enumerate(records):
            task, i, n = r["task"], r["id"], r["n"]
            p = paths(task)[0] / f"{task}_{i}"
            if j % WORLD == rank and (
                digest(p.with_suffix(".npy")) != r["rgb"]
                or digest(p.with_suffix(".npz")) != r["labels"]
            ):
                raise ValueError(f"corrupt RGB or label cache: {p}")
            rgb = np.load(p.with_suffix(".npy"), mmap_mode="c")
            if rgb.shape != (n, *IMAGE_SHAPE) or rgb.dtype != np.uint8:
                raise ValueError(f"corrupt RGB schema: {p}")
            if resident:
                self.rgb[offset:offset+n].copy_(torch.from_numpy(rgb))
            else:
                self.rgb.append(torch.from_numpy(rgb))
            with np.load(p.with_suffix(".npz")) as z:
                q = z["q"]
                if len(q) != n:
                    raise ValueError(f"wrong length: {p}")
                y, m = episode_targets(q, z["y"], z["m"])
                if is_fixed(task):
                    if np.ptp(q[:, 7]) >= .0002:
                        raise ValueError(f"{task}_{i}: expected a fixed aperture")
                    y[..., 7] = 0
                labels.append((q, y, m, np.full(n, TASKS.index(task), dtype=np.int64)))
            offset += n
        self.labels = [torch.from_numpy(np.concatenate(s)).to(device) for s in zip(*labels)]

    def batch(self, ix):
        device = self.labels[0].device
        i = ix.to(device, non_blocking=True)
        rgb = (self.rgb.gather(ix, device) if isinstance(self.rgb, MappedFrames)
               else self.rgb.index_select(0, i))
        q, y, m, t = (a.index_select(0, i) for a in self.labels)
        return rgb, q, y, m, t


class PolicyData(Pixels):
    """Each split has its own storage. Form all histories before concatenating episodes."""

    def __init__(self, records, rank, cache, validation=False, *, device="cuda", resident=True):
        ids = VALID_IDS if validation else TRAIN_IDS
        expected = [(TASK, i) for i in ids]
        if [(r["task"], r["id"]) for r in records] != expected:
            raise ValueError("wrong split or non-canonical episode order")
        super().__init__(records, rank, device=device, resident=resident)
        state = []
        for j, r in enumerate(records):
            task, i = r["task"], r["id"]
            pix, touch_root = paths(task)
            p = touch_root / f"{task}_{i}.npy"
            if j % WORLD == rank and digest(p) != cache[task, i]["hash"]:
                raise ValueError(f"corrupt touch cache: {p}")
            t = np.load(p, allow_pickle=False)
            if t.shape != (r["n"], WIDTH) or t.dtype != np.float32:
                raise ValueError(f"bad tactile shape or dtype: {p}")
            with np.load(pix / f"{task}_{i}.npz") as f:
                q = f["q"]
            state.append(prepare_episode(q, t, task=task))
        x = torch.from_numpy(np.concatenate(state)).to(device)
        if not torch.equal(x[:, :7], self.labels[0][:, :7]):
            raise ValueError("kinematic and action anchors disagree")
        self.labels[0] = x


def save(obj, file):
    tmp = file.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(file)
