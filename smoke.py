"""Validate one published checkpoint without starting a robot or simulator."""
import argparse
import json
import os
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    parser.add_argument("--weights", type=Path, default=Path(__file__).resolve().parent / "weights")
    args = parser.parse_args()
    os.environ["MOTAC_TASK"] = args.task
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    import settings as s
    from policy import Policy
    sha = json.loads((s.ROOT / "weights.json").read_text())[args.task]["sha256"]
    policy = Policy(args.weights / args.task / "best.pt", "cpu", sha256=sha)
    rng = np.random.default_rng(19)
    view = rng.integers(0, 256, (2, 224, 224, 3), dtype=np.uint8)
    q = np.array([.1, .1, 0., -2., 0., 1.4, .1, .02], dtype=np.float32)
    touch = np.zeros(288, dtype=np.float32)
    def step(joints, feedback):
        dest = policy.next_target(args.task, *view, joints, feedback)
        if dest.shape != (8,) or not np.isfinite(dest).all():
            raise RuntimeError("invalid command")
        return dest
    with torch.inference_mode():
        a = step(q, touch)
        step(a, rng.normal(0, .02, 288).astype(np.float32))
        policy.reset()
        np.testing.assert_allclose(step(q, touch), a, rtol=0, atol=1e-6)
    print(json.dumps(dict(task=args.task, sha256=sha, status="ok",
                          parameters=sum(p.numel() for p in policy.net.parameters()))))


if __name__ == "__main__":
    main()
