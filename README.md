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

## Results

### Five-task comparison

Success rates are percentages. The mean gives equal weight to the five named tasks. These are five separate policies. We selected this subset of UniVTAC after evaluation and excluded Put Bottle.

| Method | Params (B) | Insert Hole | Insert Tube | Lift Bottle | Lift Can | Pull-out Key | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| UniVTAC-ACT | 0.096 | 46 | 55 | 49 | 27 | 41 | 43.6 |
| π0.5 | 3.479 | 88 | 70 | 26 | 25 | 36 | 49.0 |
| FTP-π0.5 | 3.664 | 77 | 99 | 45 | 33 | 19 | 54.6 |
| FTP-1 | 3.664 | 63 | 99 | 61 | 94 | 40 | 71.4 |
| N₀-VTLA | 3.812 | 99 | 90 | 24 | 81 | 77 | 74.2 |
| SimpleTouch | 3.980 | 94 | 93 | 82 | 65 | 54 | 77.6 |
| TacInno-VLA | 3.484 | 95 | 95 | 78 | 88 | 94 | 90.0 |
| E · Base | 0.216 | 85 | 49 | 54 | 91 | 97 | 75.2 |
| A · Base + motion history | 0.216 | 85 | 72 | 96 | 74 | 98 | 85.0 |
| G · Direct fusion | 0.215 | 84 | 81 | 90 | 90 | 97 | 88.4 |
| **MoTac-VLA · Per-task peak** | 0.216 | 100 | 81 | 99 | 94 | 100 | **94.8** |

The first seven rows use the corresponding columns of [TacInno, Table 1](https://arxiv.org/html/2611.26405v3). We recomputed the five-task means. That evaluation used 50 training demonstrations per task. Our policies use 80 for training and 20 for validation. Each of our scores counts 100 simulation episodes, with a limit of 1,000 actions for Lift Bottle and 600 for each other task.

Parameter counts are approximate per policy. Estimates for ACT, FTP-1 and N₀ use public checkpoints. ACT includes its training encoder. FTP-π0.5 assumes the FTP-1 architecture. The [SimpleTouch count](https://arxiv.org/html/2611.28697v1) comes from a separate model comparison. E and A retain inactive feedback branches.

**Selection matters.** The last row gives the highest historical closed-loop result per task across checkpoints and evaluation batches. Its 94.8% mean can overestimate performance on new scenes. The released training recipe selects by held-out action error and can produce different results. The protocols differ across methods, so this table does not establish a controlled ranking.

### Feedback ablations

[Selected control checkpoints](https://huggingface.co/xzpAM/MoTac-VLA/tree/main/controls) · [Input and decoder requirements](https://huggingface.co/xzpAM/MoTac-VLA/blob/main/controls/README.md) · [Control checksums](https://huggingface.co/xzpAM/MoTac-VLA/blob/main/controls/checksums.json)

We provide the strongest two-task control, direct fusion (G) for both tasks, and the strongest Lift Can control, current state (E). These use different readouts or input masks. The standard downloader fetches the five main policies only.

| ID | Change relative to shared camera, language and joint inputs | Insert Tube | Lift Can | Mean |
|---|---|---:|---:|---:|
| E | No sensor history | 49 | 91 | 70.0 |
| A | Seven measured joint displacements | 72 | 74 | 73.0 |
| B | Motion history and current touch | 74 | 81 | 77.5 |
| C | Separate attention over touch and motion | 53 | 84 | 68.5 |
| D | One learned gate shared across states | 62 | 82 | 72.0 |
| F | Current touch and tactile changes without motion history | 49 | 77 | 63.0 |
| G | Contact and motion tokens in decoder memory | 81 | 90 | 85.5 |
| H | Learned queries before decoding | 59 | 83 | 71.0 |
| I | Eight tactile frames relative to initial preload | 71 | 83 | 77.0 |
| B spatial | Channelwise spatial pooling with current touch and motion history | 76 | 86 | 81.0 |
| Full spatial | Channelwise spatial pooling with tactile changes and motion history | 67 | 88 | 77.5 |
| **MoTac-VLA** | Per-task peak across evaluation runs | 81 | 94 | **87.5** |

All control rows use 20,000 updates and 100 matched scenes per task. The final row repeats the selected checkpoints above. The selected Tube and Can results use different training durations. Comparing that row to a control does not isolate the effect of a component.

At matched training budgets and scene IDs across all five tasks, the full policy achieved 448/500 (89.6%). Adding touch to the motion-history policy improved the mean by 4.6 percentage points (95% paired scene bootstrap interval +1.4 to +7.8). Compared with direct fusion the difference was +1.2 points (−2.2 to +4.6). These intervals describe scene variation with fixed policies.

### Released policies

Download one complete state dictionary per task from [Hugging Face](https://huggingface.co/xzpAM/MoTac-VLA/tree/main).

[Insert Hole](https://huggingface.co/xzpAM/MoTac-VLA/resolve/main/insert_hole/best.pt) · [Insert Tube](https://huggingface.co/xzpAM/MoTac-VLA/resolve/main/insert_tube/best.pt) · [Lift Bottle](https://huggingface.co/xzpAM/MoTac-VLA/resolve/main/lift_bottle/best.pt) · [Lift Can](https://huggingface.co/xzpAM/MoTac-VLA/resolve/main/lift_can/best.pt) · [Pull-out Key](https://huggingface.co/xzpAM/MoTac-VLA/resolve/main/pull_out_key/best.pt)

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
