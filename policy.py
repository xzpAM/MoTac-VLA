"""MoTac-VLA controller. One task per process and one history per episode."""
from pathlib import Path

import numpy as np
import torch

import settings as s
from feedback import History, create
from adapter.motac_vla.config import Config
from adapter.motac_vla.signals import decode, guard, joints, frame


def command(pred, q, anchor, cfg, task):
    """Convert the first prediction to a bounded joint target in radians and metres."""
    dest = decode(pred, q, cfg)[0]
    rate = s.rate_for(task)
    limit = .01 if task == "insert_hole" else .05
    dest[:7] = q[:7] + rate * np.clip(dest[:7] - q[:7], -limit, limit)
    dest[7] = anchor if s.is_fixed(task) else q[7] + rate * np.clip(dest[7] - q[7], -.0015, .0015)
    return guard(dest, q, cfg)


def device_check(device):
    d = torch.device(device)
    if d.type == "cpu":
        return d
    if (d != torch.device("cuda:0") or torch.cuda.device_count() != 1 or
            torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 4090" or
            not torch.cuda.is_bf16_supported()):
        raise ValueError("Expose one RTX 4090 and select cuda:0 for policy execution")
    return d


class Policy:
    """Load a task's best.pt. Call reset() before the first observation of every episode."""

    def __init__(self, path, device="cuda:0", *, task=s.TASK, sha256=None):
        if task != s.TASK:
            raise ValueError("Set MOTAC_TASK before importing the policy")
        path = Path(path)
        if path.parent.name in s.TASKS and path.parent.name != task:
            raise ValueError(f"wrong checkpoint directory for {task}")
        if sha256 is not None and s.digest(path) != sha256:
            raise ValueError("checkpoint checksum mismatch")
        self.device = device_check(device)
        self.task = task
        self.cfg = Config()
        self.net = create(pretrained=False)
        weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        scale = weights.get("net.action_head.scale")
        if not isinstance(scale, torch.Tensor) or not torch.equal(scale, self.net.net.action_head.scale):
            raise ValueError("incompatible action scale for this task")
        self.net.load_state_dict(weights, strict=True)
        self.net.to(self.device).eval()
        if any(x.device != self.device for x in (*self.net.parameters(), *self.net.buffers())):
            raise RuntimeError("policy components must reside on a single device")
        self.reset()

    def reset(self):
        self.history = History(self.task)

    def inputs(self, head, wrist, q, touch):
        rgb = np.stack([frame(v, 224) for v in (head, wrist)])
        return rgb, self.history.state(joints(q), touch)

    @torch.inference_mode()
    def predict(self, rgb, state):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            y = self.net(torch.as_tensor(rgb[None], device=self.device),
                         torch.as_tensor(state, device=self.device),
                         torch.tensor([s.TASKS.index(self.task)], device=self.device))
        return y[0].float().cpu().numpy()

    @torch.inference_mode()
    def next_target(self, task, head, wrist, q, touch):
        if task != self.task:
            raise ValueError("use the model trained for this task")
        rgb, x = self.inputs(head, wrist, q, touch)
        return command(self.predict(rgb, x), joints(q), self.history.anchor, self.cfg, self.task)
