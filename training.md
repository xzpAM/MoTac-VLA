# MoTac-VLA training

Each invocation fine-tunes one complete policy on one task. Choose `insert_hole`, `insert_tube`, `lift_bottle`, `lift_can` or `pull_out_key`. The command below uses Lift Can.

## Inputs

Use the pinned Python environment for the release. Prepare the training initialization at `assets/turbovla_libero.pth` and the two cache directories at `data/lift_can/rgb/` and `data/lift_can/touch/`. Each cache directory must contain its own `ready.json`. Use `MOTAC_ASSET_ROOT`, `MOTAC_DATA_ROOT` and `MOTAC_RUN_ROOT` to override the three roots. Absolute paths work from any working directory. Training runs offline.

Print the plan and verify the files on CPU before reserving devices.

```bash
bash train.sh --plan lift_can
bash train.sh --check lift_can
```

The check authenticates the initialization, camera frames, labels and sensor arrays. It compares the full sequence of streaming observations against offline windows at the task's control rate. It verifies episode boundaries, the 80/20 split and padding of actions at demonstration ends.

## Launch

Use one Linux node with eight idle H100 GPUs and a local output volume with at least 12 GiB free for checkpoint replacement. The launcher checks model names, memory, compute processes and MIG state. It requires at least 73 GiB free per card. Each rank sees only its assigned device and keeps a complete copy of the model.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash train.sh lift_can
```

| Setting | Value |
| --- | --- |
| Optimizer updates | 20,000 |
| Precision | BF16 autocast, FP32 parameters |
| Batch size | 64 examples per rank, 512 globally |
| Examples drawn | 10,240,000 |
| Optimizer | Fused AdamW, weight decay 0.01, global gradient norm clipped to 1 |
| Peak learning rates | Vision 5e-6, text 3e-6, fusion 2e-5, action decoder 5e-5, output 2e-4 |
| Schedule | 500 updates of linear warm-up followed by the initial segment of a cosine decay |
| Initial seeds | Parameters 42, shuffled epochs 50,000 + epoch index, augmentation 100 + rank |
| Validation | Updates 50, 100, 250, then every 500 updates |
| Prediction | Four controls, with the first control used for execution |

The learning-rate factor after warm-up is `0.55 + 0.45 × cos(π × (step − 500) / 39500)`. The run ends at update 20,000, preserving the reference curve over this interval. Epochs are shuffled independently. The sampler carries the unused tail of each epoch into the next batch. Each update consumes exactly one global batch. Changed GPU counts can change the sequence of stochastic augmentations and floating-point reductions.

The sole optimization objective is masked action L1. At future index *h* from 1 through 4, each arm error is the absolute joint displacement error in milliradians divided by *h*. A moving finger contributes its absolute position error in tenths of a millimetre. The loss averages over controlled coordinates, valid steps within the example and examples in the batch. Fixed-aperture tasks use seven coordinates.

## Selection and recovery

The 20 demonstrations with zero-based IDs divisible by five form the validation split. The remaining 80 supply training anchors. Validation covers each held-out anchor once. Selection minimizes the first control's weighted absolute error. If scores tie, the earlier checkpoint is kept. Closed-loop success requires a separate evaluation.

| Output under `runs/lift_can/` | Contents |
| --- | --- |
| `best.pt` | Standalone tensor state dictionary for inference |
| `manifest.json` | Task, split, source fingerprint, training settings and input hashes |
| `metrics.jsonl` | Training loss, gradient checks, throughput and validation measurements |
| `rolling.pt` | Private recovery state, including the optimizer and per-rank CUDA RNG |
| `completed.json` | Selected validation metrics and SHA-256 of the reloaded policy |

After an interruption, run the same launch command in the same environment. A run resumes at the most recent committed validation. The trainer saves any subsequent incomplete log suffix separately. A completed run is sealed. To start again, choose a fresh `MOTAC_RUN_ROOT`. Only `best.pt` is needed for policy loading.
