# MoTac-VLA: Understanding Touch through Motion in Vision-Language-Action Models

[Model weights](https://huggingface.co/xzpAM/MoTac-VLA) · [Training guide](training.md) · [Data and model sources](vendor/PROVENANCE.md) · [Checksums](weights.json)

**How should a robot interpret a change in fingertip contact when its own hand is moving?** MoTac-VLA pairs changes in touch with the arm motion measured over the same intervals. Each predicted action reads this history to adjust its features before the final joint target is produced.

![The policy reads two camera views, language and joint state, then uses action-conditioned attention over tactile changes and measured motion.](docs/policy.svg)

Each policy has approximately 216 million parameters. We provide five separate UniVTAC policies, a CPU example, a controller for step-by-step execution, and a single-task training pipeline.

## Try a policy

Use Python 3.10 or 3.11. The CPU example loads the published tensors with strict key checks, runs two observations and verifies that a reset reproduces the first command. It does not run a simulator or issue commands to hardware.

```bash
git clone https://github.com/xzpAM/MoTac-VLA.git
cd MoTac-VLA
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python download.py lift_can
python smoke.py lift_can
```

Use `python download.py all` for all five checkpoints, about 4.31 GB in total. The downloader verifies the SHA-256 of each file before installing it under `weights/<task>/best.pt`. Each file is a standalone PyTorch tensor dictionary. The inference path can run offline with the local weights and the tokenizer included here.

## Released policies

| Task | Checkpoint | Successful episodes | Action limit |
| --- | --- | ---: | ---: |
| Insert Hole | [insert_hole/best.pt](https://huggingface.co/xzpAM/MoTac-VLA/resolve/main/insert_hole/best.pt) | 100 / 100 | 600 |
| Insert Tube | [insert_tube/best.pt](https://huggingface.co/xzpAM/MoTac-VLA/resolve/main/insert_tube/best.pt) | 81 / 100 | 600 |
| Lift Bottle | [lift_bottle/best.pt](https://huggingface.co/xzpAM/MoTac-VLA/resolve/main/lift_bottle/best.pt) | 99 / 100 | 1,000 |
| Lift Can | [lift_can/best.pt](https://huggingface.co/xzpAM/MoTac-VLA/resolve/main/lift_can/best.pt) | 94 / 100 | 600 |
| Pull-out Key | [pull_out_key/best.pt](https://huggingface.co/xzpAM/MoTac-VLA/resolve/main/pull_out_key/best.pt) | 100 / 100 | 600 |

These are historical best results for five individually trained policies in a selected subset of UniVTAC. For each task, we selected the highest recorded native closed-loop success rate across evaluated checkpoints and scene batches. This selection used evaluation results. The **94.8%** mean describes those selected runs and may overestimate performance on new scenes. The released training recipe uses held-out action error to choose a checkpoint and can produce different results. The reported runs used 80 training demonstrations per task, with 20 held out.

## Run the controller

Set `MOTAC_TASK` before importing the policy. For GPU execution expose one RTX 4090 to the process, for example with `CUDA_VISIBLE_DEVICES=0`. Run one task per process and keep a separate policy history for each episode.

```python
import os
os.environ["MOTAC_TASK"] = "lift_can"

from adapter.motac_vla.tactile import encode_live
from policy import Policy

policy = Policy("weights/lift_can/best.pt", device="cuda:0")
policy.reset()  # repeat at the start of each episode

def control(head_rgb, wrist_rgb, q, tactile_observation):
    touch, marker_counts = encode_live(tactile_observation)
    return policy.next_target("lift_can", head_rgb, wrist_rgb, q, touch)
```

- **Cameras** — supply head and wrist RGB as HWC uint8 arrays or encoded image bytes.
- **Joints** — supply seven measured arm angles in radians and one finger joint position in metres.
- **Touch** — supply left and right sensor records with depth and marker tracks to [the adapter](adapter/motac_vla/tactile.py). It returns a 288-value observation. Pass one measurement per control step.
- **Command** — the controller returns eight bounded, absolute joint targets. It predicts four actions and executes the first, then requests a fresh observation. The task selects the instruction, actuator scaling and finger control convention.

To reproduce the simulation input convention, install `opencv-python-headless==4.10.0.84`. Use the evaluator's original channel order. The adapter JPEG-encodes each camera array in OpenCV, matching the benchmark client. Raw RGB bypasses this compression and can produce different commands.

```python
from adapter.motac_vla.univtac import from_observation

def step(obs):
    inputs = from_observation(obs)
    return policy.next_target(policy.task, *inputs)
```

The [feedback module](feedback.py) combines current contact with seven pairs of measured joint displacements and tactile changes. Four decoded action features query these eight tokens. A learned scalar gate controls the residual for each action. Only the masked action loss is used during training.

## Train one task

The reference recipe uses eight H100 GPUs on a single node, 64 examples per rank, global batch 512 and 20,000 optimizer updates. The first command below prints the configuration without starting a training job. Obtain the dataset and initialization under their [upstream terms](vendor/PROVENANCE.md).

```bash
bash train.sh --plan lift_can
python download.py lift_can --training-inputs --dest raw/isaac45
python build_inputs.py --source raw/isaac45 --task lift_can
bash train.sh --check lift_can
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash train.sh lift_can
```

See the [training guide](training.md) for the split, optimization schedule, validation and resumption. Run the CPU tests with `python -m unittest discover -v`.

## Scope and acknowledgments

The policies were evaluated in simulation. The release contains the controller and training tools. UniVTAC, simulation assets and robot hardware integration are external. The success rates alone do not establish slip detection, recovery or physical safety on a real robot.

We build on [TurboVLA](https://github.com/H-EmbodVis/TurboVLA), DINOv3 and BERT, and use [UniVTAC](https://huggingface.co/datasets/byml/UniVTAC) demonstrations. See [provenance](vendor/PROVENANCE.md), the [upstream Apache 2.0 terms](vendor/LICENSE) and the [DINOv3 agreement](vendor/DINOv3_LICENSE.md).
