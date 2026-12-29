"""Fetch the pinned task policy or the inputs needed for training."""
from pathlib import Path
import argparse
import os
import tempfile

import settings as s

REPO = "xzpAM/MoTac-VLA"
BASE = "H-EmbodVis/TurboVLA"
BASE_REV = "9cdb576ed9c56039b9c1149142ed654e876bad76"
BASE_SHA = "d031ad7be05a2f5d04afb3194ed26b0cb46083685edee7a5e145078a37d26bab"


def fetch(repo, key, destination, sha, revision="main", dataset=False):
    from huggingface_hub import hf_hub_download

    if destination.exists():
        if s.digest(destination) != sha:
            raise FileExistsError(f"Checksum mismatch at {destination}. Move it aside to download again.")
        print("Verified", destination)
        return
    destination.parent.mkdir(exist_ok=True, parents=True)
    # Keep the destination invisible until all bytes have been checked.
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".download-") as tmp:
        path = Path(hf_hub_download(repo_id=repo, filename=key, revision=revision,
                                    repo_type="dataset" if dataset else "model", local_dir=tmp))
        if s.digest(path) != sha:
            raise ValueError(f"SHA-256 mismatch for {key}")
        os.link(path, destination)
    print("Verified", destination)


def main():
    import json
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", choices=(*s.TASKS, "all"))
    ap.add_argument("--dest", type=Path, default=s.ROOT / "weights")
    ap.add_argument("--training-inputs", action="store_true",
                    help="fetch the base model and demonstrations for one task")
    args = ap.parse_args()
    if args.training_inputs:
        if args.task == "all":
            ap.error("choose one training task")
        fetch(BASE, "checkpoints/libero/turbovla_libero.pth",
              s.ASSET_ROOT / "turbovla_libero.pth", BASE_SHA, BASE_REV)
        src = s.sources()
        for i in range(100):
            item = f"{args.task}/hdf5/{i}.hdf5"
            fetch("byml/UniVTAC", f"isaac45/{item}", args.dest / item,
                  src["files"][item], src["revision"], dataset=True)
        return
    manifest = json.loads((s.ROOT / "weights.json").read_text())
    for task in (s.TASKS if args.task == "all" else (args.task,)):
        key = f"{task}/best.pt"
        fetch(REPO, key, args.dest / key, manifest[task]["sha256"])


if __name__ == "__main__":
    main()
