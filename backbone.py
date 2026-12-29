"""Local initialization for the vision, text and action modules."""
import torch
from settings import ASSET_ROOT, ROOT, digest
from vendor.turbovla.models import TurboVLA, TurboVLAConfig

CHECKSUM = "d031ad7be05a2f5d04afb3194ed26b0cb46083685edee7a5e145078a37d26bab"
TASKS = {
    "lift_can": "Lift the lying can upright.",
    "pull_out_key": "Rotate and pull the key out of the lock.",
    "lift_bottle": "Lift the lying bottle upright.",
    "insert_tube": "Insert the tube into the fixture.",
    "insert_hole": "Insert the peg into the hole.",
}


def load_policy(*, pretrained=True):
    """Training starts from the pinned base. A trained state dict includes all parameters."""
    if pretrained:
        path = ASSET_ROOT / "turbovla_libero.pth"
        if digest(path) != CHECKSUM:
            raise ValueError(f"unexpected pretrained checkpoint {path}")
        ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        cfg = TurboVLAConfig.from_mapping(ck["model_config"])
    else:
        cfg = TurboVLAConfig()
        cfg.text.padding_length = 21
    cfg.text.model_name_or_path = str(ROOT / "vendor" / "bert")
    cfg.text.local_files_only = True
    cfg.vision.compute_precision = "fp32"
    cfg.interaction.compute_precision = "fp32"
    cfg.compatibility_profile = "libero"
    model = TurboVLA(cfg)
    if pretrained:
        model.load_state_dict(ck["model_state_dict"], strict=True)
    return model
