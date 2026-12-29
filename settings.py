"""One process selects one of the five UniVTAC policies via MOTAC_TASK."""
import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("MOTAC_DATA_ROOT", ROOT / "data")).expanduser().resolve()
ASSET_ROOT = Path(os.environ.get("MOTAC_ASSET_ROOT", ROOT / "assets")).expanduser().resolve()
RUN_ROOT = Path(os.environ.get("MOTAC_RUN_ROOT", ROOT / "runs")).expanduser().resolve()
TASKS = ("insert_tube", "lift_can", "pull_out_key", "lift_bottle", "insert_hole")
TASK = os.environ.get("MOTAC_TASK", "insert_tube")
if TASK not in TASKS:
    raise ValueError(f"MOTAC_TASK must be one of {TASKS}, received {TASK!r}")

SEED, SAMPLE_SEED, AUGMENT_SEED = 42, 50_000, 100
TRAIN_IDS = tuple(i for i in range(100) if i % 5)
VALID_IDS = tuple(range(0, 100, 5))
WIDTH, HISTORY, VISUAL_FRAMES, HORIZON = 288, 8, 1, 4
WORLD, GLOBAL, SAVE_EVERY = 8, 512, 10_000
STEPS, SCHEDULE = 20_000, 40_000
REVISION = "motac-vla-1"


def is_fixed(task):
    if task not in TASKS:
        raise ValueError(task)
    return task in ("insert_hole", "insert_tube", "pull_out_key")


def rate_for(task):
    if task not in TASKS:
        raise ValueError(task)
    return 2 / 3 if task in ("insert_hole", "insert_tube", "lift_bottle") else 1.0


def arm_scale(task):
    return .002 if task == "insert_hole" else .006


def clip_for(task):
    return 5 if task == "insert_hole" else 24


RATE, FIXED = rate_for(TASK), is_fixed(TASK)
CATALOGS = {
    'insert_tube': ('7c177ed619da0384fa503350189bb0ba2934dd939de2b0affa1c6ba6107a55cd','f9b576a404f9e75bba0eca623ec886808d0fe8643fe04b7a479f44211106935e'),
    'lift_can': ('848f37eadebd52d29274ff09de6bdd5588e88924bca613e8b92e6f1c8b5cc715','9a2c9180d7a7d1c62ec3c6fad6f4df1d59b878e33b8222b167829f9f147dea3f'),
    'pull_out_key': ('add0fa271ed4c85dfd380c3a50df9d860ec3cc2cc88f6a32819189ca7d3bed8d','9fa9b31550d0853cf9fc38c4bf729dec07e35fde7a132cdb09e8347b05562989'),
    'lift_bottle': ('c91572d27df1ee1fc618a5c8a882533e2b81b91d20f12a3c42c3741df1ca315f','44908e2c855274d5230449f8ff730210d6ffcc4c27c2bccf4ec5467aacba4a94'),
    'insert_hole': ('509271bbb9cce2b77eb49a7c65838931b02661ab2f7abbcb12c2214f1d5c0440','083b52c810a94191657c3914e3577df38a03195f9ee85c6cb7c88fb60fec0430'),
}
RGB_IDS = {t: v[0] for t,v in CATALOGS.items()}
TOUCH_IDS = {t: v[1] for t,v in CATALOGS.items()}
RGB_ID, TOUCH_ID = CATALOGS[TASK]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sources():
    """File-level identities for the pinned public demonstrations."""
    import json
    path = ROOT / "adapter" / "isaac45-sha256.json"
    if digest(path) != "7a6254f9fcb230c55887d2f580e4de6ef6b25259e6925a92231efbe72f27854c":
        raise ValueError("demonstration index changed")
    return json.loads(path.read_text())


def source_id():
    """Bind a training run to its source files and the tokenizer it actually uses."""
    files = [ROOT / f"{module}.py" for module in (
        "settings", "feedback", "model", "backbone", "sampler", "train", "data", "policy", "build_inputs",
    )]
    for subdir in ("vendor", "adapter"):
        files.extend((ROOT / subdir).rglob("*.py"))
    files.extend((ROOT / "vendor" / "bert").glob("*.json"))
    files.append(ROOT / "adapter" / "isaac45-sha256.json")
    files.append(ROOT / "vendor" / "bert" / "vocab.txt")
    text = "".join(f"{p.relative_to(ROOT).as_posix()} {digest(p)}\n" for p in sorted(files))
    return hashlib.sha256(text.encode()).hexdigest()
