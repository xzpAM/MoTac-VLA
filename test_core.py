"""CPU-only tests for data integrity, causal alignment, decoder outputs and control."""
import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import json

import numpy as np
import torch

import settings as s
import data
from adapter.motac_vla.config import Config
from adapter.motac_vla.tactile import encode_live, finger
from build_inputs import convert_episode, projected_targets, use_prefix
from feedback import History, Feedback, objective, STATE_DIM
from policy import command, Policy, device_check
from vendor.turbovla.models.action_head import TurboVLAActionHead
from vendor.turbovla.models.configuration import ActionHeadConfig


def joints(n):
    q = np.tile(np.array([0, 0, 0, -1, 0, 1, 0, .015], dtype=np.float32), (n, 1))
    q[:, 0] = np.arange(n) * .001
    return q


class Core(unittest.TestCase):
    def test_source_index(self):
        original = s.sources()["files"]
        self.assertEqual(set(original), {f"{t}/hdf5/{i}.hdf5" for t in s.TASKS for i in range(100)})
        self.assertEqual(len(s.source_id()), 64)

    def test_history_exact_for_all_tasks(self):
        gen = np.random.default_rng(19)
        q = joints(48)
        q[:, 1] = .13 * gen.standard_normal(len(q))
        t = gen.uniform(-.5, .5, (len(q), 288)).astype("f")
        for task in s.TASKS:
            expected = data.prepare_episode(q, t, rate=s.rate_for(task), task=task)
            h = History(task)
            actual = np.concatenate([h.state(a, b) for a, b in zip(q, t)])
            np.testing.assert_array_equal(expected, actual)
            self.assertEqual(actual.shape, (len(q), STATE_DIM))
            self.assertFalse(actual[0, 8:].any())
            self.assertLessEqual(np.abs(actual[:, 8:57]).max(), s.clip_for(task))
            actual2 = History(task).state(q[-1], t[-1])
            self.assertFalse(actual2[0, 8:].any())

    def test_bad_sensor_is_rejected_before_history_update(self):
        h = History()
        with self.assertRaises(ValueError):
            h.state(joints(1)[0], np.full(288, np.nan))
        self.assertEqual(h.past, [])
        self.assertIsNone(h.anchor)

    def test_target_consistency_and_validity(self):
        q = joints(8)
        q[-1, 7] = .040
        y, valid = projected_targets(q)
        self.assertEqual(valid.sum(axis=1).tolist(), [4, 4, 4, 4, 3, 2, 1])
        np.testing.assert_allclose(y[0, :, 0], [.02, .04, .06, .08], atol=1e-7)
        self.assertEqual(y[-1, 0, 7], 1.)
        self.assertGreater(q[-1, 7], .039)
        y[-1, 3, 0] = 1.
        with self.assertRaises(ValueError):
            data.episode_targets(q[:-1], y, valid)

    def test_hdf5_arrays_to_policy(self):
        n = 6
        rgb = np.zeros((n, 16, 16, 3), np.uint8)
        rgb[:, :, :, 0] = 120
        f = {"step": np.arange(n)*2, "embodiment/joint": joints(n),
             "observation/head/rgb": rgb, "observation/wrist/rgb": rgb[:, :, :, ::-1]}
        for side, z in zip(("left", "right"), (30., 32.)):
            f[f"tactile/{side}_gsmini"] = dict(
                depth=np.full((n, 240, 320), z, dtype="f"),
                marker=np.zeros((n, 2, 64, 2), dtype="f"),
            )
        q, frames, touch, y, m, total = convert_episode(f, "lift_can", 2)
        self.assertEqual((total, len(q)), (6, 5))
        self.assertEqual(frames.shape, (5, 2, 224, 224, 3))
        self.assertEqual(frames[0, 1, 0, 0].tolist(), [0, 0, 120])
        self.assertEqual((touch[0, 0], touch[0, 144]), (.5, .25))
        sample = {k.split("/")[1]: {x: v[0] for x, v in a.items()}
                  for k, a in f.items() if k.startswith("tactile/")}
        live, counts = encode_live(sample)
        self.assertEqual(counts, [64, 64])
        np.testing.assert_array_equal(touch[0], live)
        with self.assertRaises(ValueError):
            finger(np.ones((1, 5, 6)), np.ones((1, 2, 1, 2)))

    def test_can_boundary_is_validated(self):
        q = joints(256)
        q[227, 7] = .039
        q[228, 0] = 1.
        f = {"step": 140 + np.arange(256)*2, "embodiment/joint": q,
             "atom/id": np.zeros(256), "actor/can_d4": np.zeros((256, 7))}
        f["step"][228] = 586
        f["atom/id"][227:229] = [10, 6]
        f["actor/can_d4"][227, [3, 5]] = np.sqrt(.5)
        retained, total = use_prefix(f, "lift_can", 62)
        self.assertEqual((len(retained), total), (228, 256))
        f["step"][228] = 590
        with self.assertRaises(ValueError):
            use_prefix(f, "lift_can", 62)

    def test_action_l1_units_and_padding(self):
        pred = torch.zeros((2, 4, 8))
        pred[..., :7] = torch.arange(1., 5.)[None, :, None] / 50.
        pred[..., 7] = 1 / 390.
        pred[1, 2:] = 9999
        mask = torch.tensor([[True]*4, [True, True, False, False]])
        loss = objective(pred, torch.zeros_like(pred), mask, reduction="none")
        torch.testing.assert_close(loss, torch.ones(2))

    def test_plan_shapes_and_output(self):
        with torch.inference_mode():
            head = Feedback(TurboVLAActionHead(ActionHeadConfig(), 256, 8, 2048)).eval()
            y = head(torch.zeros(2, 8, 256), torch.zeros(2, STATE_DIM))
        self.assertTrue(torch.isfinite(y).all())
        self.assertEqual(y.shape, (2, 4, 8))
        self.assertEqual(head.output[-1].out_features, 7 if s.FIXED else 8)
        self.assertEqual(head.scale.shape, (1, 4, 1))

    def test_one_action_and_finger_semantics(self):
        q, pred = joints(1)[0], np.ones((4, 8), "f")
        pred[1:] *= -1
        for t in s.TASKS:
            out = command(pred, q, .012, Config(), t)
            self.assertTrue(np.all(out[:7] > q[:7]))
            self.assertLessEqual(float((out[:7] - q[:7]).max()), .050001)
            self.assertAlmostEqual(out[7], .012 if s.is_fixed(t) else .015+s.rate_for(t)*.0015, places=7)

    def test_device_and_task_guard(self):
        with patch("torch.cuda.device_count", return_value=2), self.assertRaises(ValueError):
            device_check("cuda:0")
        with patch("torch.cuda.device_count", return_value=1), \
                patch("torch.cuda.get_device_name", return_value="other"), self.assertRaises(ValueError):
            device_check("cuda:0")
        foreign = next(t for t in s.TASKS if t != s.TASK)
        with self.assertRaises(ValueError):
            Policy(Path("weights") / foreign / "best.pt", device="cpu")

    def test_catalogue_binding(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(data, "DATA_ROOT", Path(tmp)):
            a,b = data.paths(s.TASK)
            a.mkdir(parents=True)
            b.mkdir(parents=True)
            for p in (a, b):
                (p/"ready.json").write_text(json.dumps({}))
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                data.load_split()


if __name__ == "__main__":
    unittest.main()
