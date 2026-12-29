# Source and input provenance

The MoTac-VLA implementation includes components from [TurboVLA](https://github.com/H-EmbodVis/TurboVLA/tree/34b8b94faff3572eecb5bfd225ea84e6cd1a87d3), distributed under the [Apache License 2.0](LICENSE). The upstream copyright notices are retained. Local edits initialize the text and visual encoders offline, implement per-sample stochastic depth using PyTorch tensors, and update a utility docstring. The model uses DINOv3. Its weights are subject to the [DINOv3 license](DINOv3_LICENSE.md).

[Training initialization](https://huggingface.co/H-EmbodVis/TurboVLA/blob/9cdb576ed9c56039b9c1149142ed654e876bad76/checkpoints/libero/turbovla_libero.pth) is verified using SHA-256 in [backbone.py](../backbone.py). Place the file in assets/ or select its parent directory with MOTAC_ASSET_ROOT. The inference checkpoint is self-contained with respect to trained parameters. The included [BERT tokenizer and configuration](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594) use the Apache License 2.0.

## Demonstrations

[UniVTAC Isaac Sim 4.5](https://huggingface.co/datasets/byml/UniVTAC/tree/e1aee7b0c95543b535e0146b2de3ee1bc6ddaabd/isaac45) provides the demonstration files. The value in REVISION identifies this dataset snapshot. The [file index](../adapter/isaac45-sha256.json) covers the 100 original HDF5 files per task. Obtain those files under the upstream dataset terms. Raw demonstrations and simulator assets are external dependencies.

To prepare Lift Can from the local snapshot, start at the repository root and supply the directory containing lift_can/hdf5/0.hdf5 through lift_can/hdf5/99.hdf5.

```bash
python build_inputs.py --source /path/to/isaac45 --task lift_can
bash train.sh --check lift_can
```

Change the task name for the four other tasks. A cache lives at `$MOTAC_DATA_ROOT/<task>/{rgb,touch}` and defaults to `data/<task>/{rgb,touch}`. Existing prepared inputs can go directly through the second command. The builder refuses to overwrite an existing task directory.

A training anchor uses the current head and wrist images, measured joint state and a causal tactile and motion window. The final recorded observation supplies a target only. Future targets use arm displacements relative to the anchor and projected finger positions. A valid mask marks incomplete four-step targets. The measured finger position is retained in the observation. In the pinned Lift Can recording numbered 62, the simulator clock jumps from step 594 to 586 after a completed release. The builder verifies that exact boundary and retains the first 228 frames in every stream, producing 227 anchors.

Two tactile pads provide depth and marker displacement. For each pad, 6 by 8 cells store normalized depth and two flow components. The implementation preserves the checkpoint's exact flattened input ordering. The baseline contact at reset is subtracted before compressing to 72 values per frame. The policy observes one current contact and seven transitions indexed by time. Training samples one history step per demonstration interval. Control samples past observations using the task-specific rates in settings.py.
