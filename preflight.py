"""CPU input audit and single-node launcher for the fixed training recipe."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import settings as s


MICRO = 64
UUID = r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"


def recipe(task):
    if (task not in s.TASKS or (s.WORLD, s.GLOBAL, s.STEPS, s.SCHEDULE) != (8, 512, 20000, 40000)
            or s.WORLD * MICRO != s.GLOBAL):
        raise ValueError("expected one task, 8 ranks, batch 512 and 20000 updates")
    return dict(task=task, world_size=s.WORLD, global_batch=s.GLOBAL, per_device=MICRO,
                updates=s.STEPS, warmup=500, cosine_horizon=s.SCHEDULE,
                examples=s.GLOBAL * s.STEPS, seed=s.SEED, precision="bf16",
                train_ids=list(s.TRAIN_IDS), validation_ids=list(s.VALID_IDS),
                output=str(s.RUN_ROOT / task))


def smi(query):
    raw = subprocess.check_output(
        ["nvidia-smi", query, "--format=csv,noheader,nounits"], text=True, timeout=30
    )
    return list(csv.reader(raw.splitlines(), skipinitialspace=True))


def idle_devices():
    """Validate before creating CUDA contexts. Pin ranks by physical UUID."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(s.WORLD))))
    selection = [item.strip() for item in visible.split(",")]
    if len(selection) != s.WORLD or len(set(selection)) != s.WORLD:
        raise RuntimeError("select eight distinct physical GPU indices or full UUIDs")
    devices = {}
    for idx, uuid, name, free, total, mig in smi(
        "--query-gpu=index,uuid,name,memory.free,memory.total,mig.mode.current"
    ):
        if not re.fullmatch(UUID, uuid) or uuid in devices or idx in devices:
            raise RuntimeError("invalid GPU inventory")
        devices[idx] = devices[uuid] = (uuid, name, int(free), int(total), mig)
    pool = []
    for key in selection:
        if key not in devices:
            raise RuntimeError(f"unavailable GPU {key!r}")
        uuid, name, free, total, mig = devices[key]
        if not re.search(r"\bH100\b", name) or mig.lower() != "disabled":
            raise RuntimeError(f"expected a physical H100 with MIG disabled, found {name}, MIG {mig}")
        if not 73 * 1024 <= free <= total:
            raise RuntimeError(f"GPU {key} has {free} MiB free, minimum 73 GiB")
        pool.append(uuid)
        print(f"rank {len(pool)-1} {uuid} {name} free {free}/{total} MiB", flush=True)
    if len(set(pool)) != s.WORLD:
        raise RuntimeError("the same GPU was selected by both index and UUID")
    for uuid, pid in smi("--query-compute-apps=gpu_uuid,pid"):
        if uuid in pool or not re.fullmatch(UUID, uuid):
            raise RuntimeError(f"GPU busy or unrecognized, PID {pid} on {uuid}")
    return pool


def inputs():
    """Validate provenance, episode boundaries and causal inputs without allocating a GPU."""
    import numpy as np
    from data import episode_targets, prepare_episode, load_split, paths
    from feedback import History
    from backbone import CHECKSUM

    if s.digest(s.ASSET_ROOT / 'turbovla_libero.pth') != CHECKSUM:
        raise ValueError('pretrained checkpoint digest mismatch')

    train, valid, cache = load_split()
    pix, sensors = paths(s.TASK)
    if len(train) != 80 or len(valid) != 20:
        raise ValueError("expected 80 training and 20 validation episodes")
    for record in train + valid:
        i, n = record["id"], record["n"]
        key = f"{s.TASK}_{i}"
        image = pix / f"{key}.npy"
        labels = pix / f"{key}.npz"
        touch = sensors / f"{key}.npy"
        for path, expected in ((image, record["rgb"]), (labels, record["labels"]),
                               (touch, cache[s.TASK, i]["hash"])):
            if s.digest(path) != expected:
                raise ValueError(f"cache hash mismatch for {path}")
        rgb = np.load(image, mmap_mode="r", allow_pickle=False)
        if rgb.shape != (n, 2, 224, 224, 3) or rgb.dtype != np.uint8:
            raise ValueError(f"bad camera frames for {key}")
        with np.load(labels, allow_pickle=False) as z:
            q = z["q"]
            if len(q) != n or (s.FIXED and np.ptp(q[:, 7]) >= .0002):
                raise ValueError(f"invalid joint stream for {key}")
            episode_targets(q, z["y"], z["m"])
        tac = np.load(touch, allow_pickle=False)
        expected = prepare_episode(q, tac, rate=s.RATE)
        if expected.shape != (n, 633) or not np.isfinite(expected).all():
            raise ValueError(f"bad causal windows for {key}")
        history = History()
        for j in range(n):
            actual = history.state(q[j], tac[j])[0]
            if not np.allclose(actual, expected[j], rtol=0, atol=1e-6):
                raise ValueError(f"online history mismatch at {key}, frame {j}")
    print("Verified every camera, state, touch, action and causal window for", s.TASK, flush=True)


def launch():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=s.TASKS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="validate local inputs on CPU and exit")
    mode.add_argument("--plan", action="store_true", help="print the training recipe and exit")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("run with Python assertions enabled")
    # Re-import settings after selecting a task so every downstream module uses identical defaults.
    if args.task != s.TASK:
        if os.environ.get("MOTAC_TASK") == args.task:
            raise RuntimeError("task selection mismatch")
        os.environ["MOTAC_TASK"] = args.task
        os.execv(sys.executable, [sys.executable, "-Bu", *sys.argv])
    os.environ["MOTAC_TASK"] = args.task
    print(json.dumps(recipe(s.TASK), indent=2), flush=True)
    if args.plan:
        return
    if args.check:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        inputs()
        return
    out = s.RUN_ROOT / s.TASK
    if out.is_symlink() or (out / "completed.json").exists():
        raise RuntimeError("select a new output directory for this task")
    s.RUN_ROOT.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(s.RUN_ROOT).free < 12 * 2**30:
        raise RuntimeError("at least 12 GiB of free checkpoint space required")
    pool = idle_devices()
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(pool)
    os.execv(sys.executable, [
        sys.executable, "-Bu", "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
        f"--nproc-per-node={s.WORLD}", str(Path(__file__).with_name("train.py"))
    ])


if __name__ == "__main__":
    launch()
