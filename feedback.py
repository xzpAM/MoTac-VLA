"""Causal sensor encoding and action-conditioned feedback in MoTac-VLA."""

import numpy as np
import torch
from torch import nn
from settings import HISTORY, HORIZON, WIDTH, TASK, FIXED, is_fixed, rate_for, arm_scale, clip_for

MOTION = (HISTORY - 1) * 7
CHANNELS = 72
STATE_DIM = 8 + MOTION + HISTORY * CHANNELS


def sample_past(seq, idx, rate=1.0):
    """Interpolate past values only, padding from this episode's first observation."""
    arr = np.asarray(seq, dtype=np.float32)
    ids = np.asarray(idx, dtype=np.int64).reshape(-1, 1)
    if not 0 < rate <= 1 or (ids < 0).any() or (ids >= len(arr)).any():
        raise ValueError("invalid history range")
    when = np.maximum(0.0, ids - np.arange(HISTORY) / rate)
    lo = np.floor(when).astype(np.int64)
    frac = (when - lo).astype(np.float32)[..., None]
    return arr[lo] + frac * (arr[np.ceil(when).astype(np.int64)] - arr[lo])


def tactile_features(touch, anchor, idx, rate=1.0):
    """Remove the initial preload and encode contact plus seven backward changes."""
    x = np.asarray(touch, dtype=np.float32)
    a = np.asarray(anchor, dtype=np.float32)
    if (x.shape != (len(x), WIDTH) or a.shape != (WIDTH,)
            or not np.isfinite(x).all() or not np.isfinite(a).all()):
        raise ValueError("invalid tactile data")
    # This exact flattened grouping is part of the checkpoint input convention.
    pooled = (x - a).reshape(len(x), 2, 3, 3, 2, 4, 2).mean((4, 6)).reshape(len(x), CHANNELS)
    h = sample_past(pooled, idx, rate)
    return np.tanh(np.concatenate([h[:, :1] / .2, -40 * np.diff(h, axis=1)], 1)).reshape(len(h), -1)


def kinematics(q, idx, rate=1.0, task=TASK):
    # Current finger aperture is encoded in units of 10 mm.
    a = sample_past(q[:, :7], idx, rate)
    state = np.zeros((len(a), 8), dtype=np.float32)
    state[:, :7] = a[:, 0]
    if not is_fixed(task):
        state[:, 7] = q[np.asarray(idx).reshape(-1), 7] / 0.01
    v = (a[:, :-1] - a[:, 1:]) / 0.002
    clip = clip_for(task)
    return np.concatenate((state, v.clip(-clip, clip).reshape(len(a), MOTION)), axis=1)


def objective(pred, y, mask, reduction="mean", task_ids=None):
    """Action L1 with explicit validity masks and physical unit conversion."""
    if pred.shape[1:] != (HORIZON, 8) or y.shape != pred.shape or mask.shape != y.shape[:2]:
        raise ValueError("expected B x 4 x 8 actions and a B x 4 mask")
    n = torch.arange(1, HORIZON + 1, device=pred.device, dtype=torch.float32)
    err = (pred[..., :7].float() - y[..., :7]).abs().sum(-1) * 50 / n
    err = err / 7 if FIXED else (err + (pred[..., 7].float() - y[..., 7]).abs() * 390) / 8
    loss = (err * mask).sum(1) / mask.sum(1).clamp_min(1)
    if reduction == "mean":
        return loss.mean()
    if reduction == "none":
        return loss
    raise ValueError(reduction)


class Feedback(nn.Module):
    """Use four decoded actions to query one contact token and seven transition tokens."""

    def __init__(self, head):
        super().__init__()
        self.state = head.state_projection
        self.decoder = head.decoder.decoder
        self.queries = nn.Parameter(head.decoder.action_queries.weight[:HORIZON].detach().clone())
        self.output = nn.Sequential(
            nn.LayerNorm(256), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 8)
        )
        # Preserve the initialization order and allocate the task's physical actuators.
        self.output[-1] = nn.Linear(256, 7 if FIXED else 8)

        def encode(n):
            return nn.Sequential(
                nn.Linear(n, 128, bias=False), nn.GELU(), nn.Linear(128, 256, bias=False)
            )

        self.contact = encode(CHANNELS)
        self.change = encode(CHANNELS)
        self.motion = encode(7)
        self.age = nn.Parameter(torch.randn(1, HISTORY, 256) * .02)
        self.norm = nn.LayerNorm(256)
        self.read = nn.MultiheadAttention(256, 4, bias=False, batch_first=True)
        self.gate = nn.Linear(512, 1)
        nn.init.constant_(self.gate.bias, -1.)
        steps = torch.arange(1, HORIZON + 1, dtype=torch.float32)[None, :, None]
        self.register_buffer("scale", steps * (arm_scale(TASK) / .05))

    def forward(self, x, q, task_ids=None):
        b = len(q)
        if q.shape != (b, STATE_DIM):
            raise ValueError(f"expected {STATE_DIM} features per observation")
        s = self.state(q[:, :8]).to(x.dtype)
        m = q[:, 8:8 + MOTION].reshape(b, HISTORY - 1, 7)
        h = q[:, 8 + MOTION:].reshape(b, HISTORY, CHANNELS)
        if self.training:
            # Finger gains and sensor dropout are shared across each history window.
            gain = .8 + .4 * torch.rand(b, 1, 2, 1, device=x.device)
            h = (h.reshape(b, HISTORY, 2, -1) * gain).flatten(2).clamp(-1, 1)
            m = m * (torch.rand(b, 1, 1, device=x.device) >= .15)
            h = h * (torch.rand(b, 1, 1, device=x.device) >= .10)
        current = self.contact(h[:, :1])
        paired = self.change(h[:, 1:]) + self.motion(m)
        values = torch.cat((current, paired), 1)
        z = self.decoder(self.queries[None].expand(b, -1, -1), torch.cat((x, s), 1))
        context, _ = self.read(self.norm(z), values + self.age, values, need_weights=False)
        gate = torch.sigmoid(self.gate(torch.cat((z, context), -1)).float())
        raw = self.output(z.float() + gate * context.float()).float()
        arm = raw[..., :7] * self.scale
        if FIXED:
            finger = torch.zeros_like(arm[..., :1])
        elif TASK == "lift_bottle":
            finger = (.0085 + .004 * raw[..., 7:]) / .039
        else:
            finger = (.020 + .010 * raw[..., 7:]) / .039
        return torch.cat((arm, finger), dim=-1)


def create(*, pretrained=True):
    from model import FullPolicy
    return FullPolicy(pretrained=pretrained)


def audit_feedback(head):
    """Check the trained sensor pathways on a representative batch."""
    norms = {}
    for name in ("contact", "change", "motion", "age", "norm", "read", "gate"):
        module = getattr(head, name)
        parameters = [module] if isinstance(module, nn.Parameter) else list(module.parameters())
        if any(p.grad is None for p in parameters):
            raise RuntimeError(f"missing gradient for {name}")
        norms[name] = float(torch.stack([p.grad.detach().norm() for p in parameters]).norm())
        if not 0 < norms[name] < 1e12:
            raise FloatingPointError(f"invalid gradient for {name}")
    return norms


class History:
    """Per-episode sensor history. Instantiate a fresh object at each reset."""
    def __init__(self, task=TASK):
        self.task = task
        self.rate = rate_for(task)
        self.past = []
        self.anchor = None
        self.contact0 = None

    def state(self, q, touch):
        q = np.asarray(q, dtype=np.float32)
        touch = np.asarray(touch, dtype=np.float32)
        if (q.shape != (8,) or touch.shape != (WIDTH,) or
                not np.isfinite(q).all() or not np.isfinite(touch).all()):
            raise ValueError("expected finite joint and tactile observations")
        if self.anchor is None:
            self.anchor = float(q[7])
            self.contact0 = touch.copy()
        self.past.append((q.copy(), touch.copy()))
        self.past = self.past[-(int(np.ceil((HISTORY - 1) / self.rate)) + 1):]
        qs, ts = map(np.stack, zip(*self.past))
        i = [len(qs) - 1]
        return np.concatenate((
            kinematics(qs, i, self.rate, self.task),
            tactile_features(ts, self.contact0, i, self.rate),
        ), axis=1)
