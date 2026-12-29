"""End-to-end visual language encoder and action decoder for MoTac-VLA."""

import torch
from torch import nn
from torch.nn import functional as F
from backbone import load_policy, TASKS as PROMPTS
from settings import TASKS
from feedback import Feedback


class FullPolicy(nn.Module):
    def __init__(self, *, pretrained=True):
        super().__init__()
        net = load_policy(pretrained=pretrained)
        net.action_head = Feedback(net.action_head)
        net.text_encoder.config.frozen = False
        net.vision_encoder.config.frozen = False
        net.vision_encoder.config.encode_views_separately = False
        # No pooling or masked patches in the action path. TurboVLA consumes
        # DINO's hidden_states[-1], i.e. the tensor before the final readout norm.
        net.text_encoder.bert.pooler = None
        net.vision_encoder.backbone.embeddings.mask_token = None
        net.vision_encoder.backbone.norm = nn.Identity()
        self.net = net.requires_grad_(True)
        enc = net.text_encoder
        texts = [PROMPTS[t] for t in TASKS]
        cfg = enc.config
        if not cfg.sub_sentence_present or not all(
            (cfg.padding_length_by_instruction or {}).get(s, cfg.padding_length) == cfg.padding_length
            for s in texts
        ):
            raise ValueError("instruction padding differs from the policy configuration")
        tok, mask, pos = enc._tokenize_group(texts, torch.device("cpu"), cfg.padding_length)
        for k, b in dict(
            ids=tok.input_ids,
            types=tok.token_type_ids,
            attention=mask,
            pos=pos,
            padding=~tok.attention_mask.bool(),
            mean=torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
            std=torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
        ).items():
            self.register_buffer(k, b, persistent=False)
        self.train()

    def preprocess(self, rgb):
        b = len(rgb)
        x = rgb.flatten(0, 1).permute(0, 3, 1, 2).float() / 255.0
        if self.training:
            gain = 0.9 + 0.2 * torch.rand((2 * b, 1, 1, 1), device=x.device)
            offset = (torch.rand((2 * b, 1, 1, 1), device=x.device) - 0.5) * 0.09
            x = ((x - 0.5) * gain + 0.5 + offset).clamp_(0, 1)
        x = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False, antialias=True)
        return ((x - self.mean) / self.std).reshape(b, 2, 3, 256, 256)

    def forward(self, rgb, q, task):
        z = self.preprocess(rgb)
        enc = self.net.text_encoder
        attention = self.attention[task]
        padding = self.padding[task]
        text = enc.bert(
            input_ids=self.ids[task],
            token_type_ids=self.types[task],
            position_ids=self.pos[task],
            attention_mask=attention,
        ).last_hidden_state
        text = enc.text_projection(text)
        if enc.config.zero_padded_tokens:
            text = text.masked_fill(padding[:, :, None], 0)
        v = self.net.encode_vision(z)
        v, t = self.net.vision_language_interaction(v, text, padding, attention)
        return self.net.action_head(torch.cat([v, t], 1), q, task)


def block(name):
    if name.startswith("net.text_encoder.bert."):
        return "bert"
    if name.startswith("net.vision_encoder.backbone."):
        return "dinov3"
    if name.startswith("net.action_head.output."):
        return "output"
    if name.startswith("net.action_head."):
        return "act"
    return "fusion"


def audit_grads(model):
    groups = {}
    for k, p in model.named_parameters():
        if not p.requires_grad or p.grad is None:
            raise RuntimeError("disconnected: " + k)
        groups.setdefault(block(k), []).append(p.grad.detach().norm())
    norms = {k: float(torch.stack(v).norm()) for k, v in groups.items()}
    if set(norms) != {"bert", "dinov3", "output", "act", "fusion"} or not all(
        0 < v < 1e12 for v in norms.values()
    ):
        raise RuntimeError(str(norms))
    return norms
