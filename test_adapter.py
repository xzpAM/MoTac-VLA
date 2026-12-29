"""Test the simulator interface without importing the simulator."""
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from adapter.motac_vla.univtac import from_observation


class Interface(unittest.TestCase):
    def test_evaluator_order_and_dimensions(self):
        a = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
        sensor = dict(depth=np.full((240, 320), 34., dtype=np.float32),
                      marker=np.ones((2, 4, 2), dtype=np.float32))
        obs = dict(observation={"head": {"rgb": a}, "wrist": {"rgb": a + 1}},
                   embodiment={"joint": np.arange(9, dtype=np.float32)[None]},
                   tactile={"left_gsmini": sensor, "right_gsmini": sensor})
        def encode(ext, pixels):
            self.assertEqual(ext, ".jpg")
            return True, pixels
        with patch.dict(sys.modules, {"cv2": SimpleNamespace(imencode=encode)}):
            head, wrist, q, touch = from_observation(obs)
        self.assertEqual(head, a.tobytes())
        self.assertEqual(wrist, (a + 1).tobytes())
        np.testing.assert_array_equal(q, np.arange(8))
        np.testing.assert_array_equal(touch, np.zeros(288))
