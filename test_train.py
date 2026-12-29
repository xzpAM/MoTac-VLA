"""CPU-only contracts. Neither training nor GPU discovery is performed."""
import json
import math
import os
from pathlib import Path
import tempfile
from unittest import TestCase, main
from unittest.mock import patch

import torch

import preflight
import settings as s
import train
from sampler import batch_indices


class Recipe(TestCase):
    def test_recipe(self):
        self.assertEqual(len(s.TASKS), 5)
        for task in s.TASKS:
            r = preflight.recipe(task)
            self.assertEqual((r["world_size"], r["per_device"], r["global_batch"]), (8, 64, 512))
            self.assertEqual((r["updates"], r["examples"]), (20_000, 10_240_000))
            self.assertEqual(sorted(r["train_ids"] + r["validation_ids"]), list(range(100)))
            self.assertEqual(len(r["validation_ids"]), 20)
        with self.assertRaises(ValueError):
            preflight.recipe("unknown")

    def test_schedule(self):
        self.assertEqual(train.lr_factor(1), .002)
        self.assertEqual(train.lr_factor(500), 1.)
        self.assertAlmostEqual(train.lr_factor(20_000), .55 + .45*math.cos(math.pi*19500/39500))
        self.assertTrue(train.validation_due(20_000))
        self.assertEqual(sum(train.validation_due(i) for i in range(1, 20_001)), 43)
        for k in (0, 20_001):
            with self.assertRaises(ValueError):
                train.lr_factor(k)

    def test_sampler_across_epoch_boundary_and_restart(self):
        n = 15281
        batches = [batch_indices(i, n) for i in range(60)]
        self.assertEqual(tuple(batches[0].shape), (8, 64))
        stream = torch.stack(batches).flatten()
        for epoch in range(2):
            expected = torch.randperm(n, generator=torch.Generator().manual_seed(s.SAMPLE_SEED+epoch))
            self.assertTrue(torch.equal(stream[epoch*n:(epoch+1)*n], expected))
        self.assertTrue(torch.equal(batch_indices(29, n), batches[29]))
        with self.assertRaises(ValueError):
            batch_indices(-1, n)

    def test_val_split_and_units(self):
        indices = torch.cat([torch.arange(rank, 3539, 8) for rank in range(8)])
        self.assertTrue(torch.equal(indices.sort().values, torch.arange(3539)))
        row = torch.tensor([2., 6., 12., .4], dtype=torch.float64)
        self.assertEqual(train.summarize(row, 2, True)["first_step_l1"], 6.)
        self.assertAlmostEqual(train.summarize(row, 2, False)["first_step_l1"], 5.5)
        with self.assertRaises(RuntimeError):
            train.summarize(row, 3, True)


class Hardware(TestCase):
    def setUp(self):
        self.gpus = [[str(i), f"GPU-0000000{i}-0000-0000-0000-000000000000",
                      "NVIDIA H100 80GB HBM3", "80000", "81000", "Disabled"] for i in range(8)]

    def test_idle_cards_and_rank_visibility(self):
        with patch.dict(os.environ, {}, clear=True):
            with patch.object(preflight, "smi", side_effect=[self.gpus, []]):
                selected = preflight.idle_devices()
            self.assertEqual(selected, [r[1] for r in self.gpus])
            for rank in range(8):
                os.environ.update(CUDA_VISIBLE_DEVICES=",".join(selected), LOCAL_RANK=str(rank),
                                  RANK=str(rank), WORLD_SIZE="8", LOCAL_WORLD_SIZE="8")
                self.assertEqual(train.isolate_rank(), rank)
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], selected[rank])

    def test_fail_closed(self):
        with patch.dict(os.environ, {}, clear=True):
            for i, wrong in [(2, "Other GPU"), (3, "8192"), (5, "Enabled")]:
                rows = [r.copy() for r in self.gpus]
                rows[0][i] = wrong
                with patch.object(preflight, "smi", side_effect=[rows, []]), self.assertRaises(RuntimeError):
                    preflight.idle_devices()
            with patch.object(preflight, "smi", side_effect=[self.gpus, [[self.gpus[3][1], "10"]]]):
                with self.assertRaises(RuntimeError):
                    preflight.idle_devices()


class Recovery(TestCase):
    def test_tensor_only_best_and_rolling_recovery(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            meta = dict(task=s.TASK, source="test")
            train.write_json(out / "manifest.json", meta)
            state = dict(manifest=meta, step=50, best_step=50, best=1., rng=[None]*8,
                         model={"net.weight": torch.arange(8.)}, optimizer={"state": {1: 1}})
            torch.save(state, out / "rolling.pt")
            recovered = train.resume(out, meta)
            train.publish(out, recovered)
            policy = torch.load(out/"best.pt", map_location="cpu", weights_only=True)
            self.assertEqual(set(policy), {"net.weight"})
            self.assertTrue(torch.equal(policy["net.weight"], torch.arange(8.)))
            train.publish(out, dict(state, step=100, model={"net.weight": torch.zeros(8)}))
            kept = torch.load(out/"best.pt", weights_only=True)
            self.assertTrue(torch.equal(kept["net.weight"], policy["net.weight"]))
            with self.assertRaises(RuntimeError):
                train.resume(out, dict(meta, source="other"))
            train.write_json(out/"completed.json", dict(done=True))
            with self.assertRaises(RuntimeError):
                train.resume(out, meta)

    def test_metric_recovery(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/"metrics.jsonl"
            line = (json.dumps(dict(step=50)) + "\n").encode()
            path.write_bytes(line + b"partial")
            train.restore_metrics(path, dict(step=50, metrics_bytes=len(line)))
            self.assertEqual(path.read_bytes(), line)
            self.assertEqual(next(path.parent.glob("interrupted-*.jsonl")).read_bytes(), b"partial")
            with self.assertRaises(RuntimeError):
                train.restore_metrics(path, dict(step=100, metrics_bytes=len(line)))


if __name__ == "__main__":
    main()
