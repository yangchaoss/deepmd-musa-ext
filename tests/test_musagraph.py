# SPDX-License-Identifier: LGPL-3.0-or-later
"""Device-agnostic graph capture stays eager on CPU and reusable when captured."""

import unittest

from deepmd_musa_ext.musagraph import MusaGraphRunner


class MusaGraphRunnerTests(unittest.TestCase):
    def test_cpu_capture_is_eager_and_replayable(self):
        state = {"n": 0}

        def step():
            state["n"] += 1
            return state["n"]

        runner = MusaGraphRunner("cpu")
        self.assertEqual(runner.capture(step), 1)
        self.assertEqual(runner.replay(), 2)
        self.assertEqual(runner.replay(), 3)
        receipt = runner.receipt()
        self.assertEqual(receipt["captured"], 1)
        self.assertEqual(receipt["replays"], 2)
        self.assertEqual(receipt["eager"], 1)
        self.assertFalse(receipt["graph"])

    def test_capture_is_single_shot(self):
        runner = MusaGraphRunner("cpu")
        runner.capture(lambda: None)
        with self.assertRaises(RuntimeError):
            runner.capture(lambda: None)

    def test_replay_requires_a_capture(self):
        with self.assertRaises(RuntimeError):
            MusaGraphRunner("cpu").replay()

    def test_unknown_device_falls_back_to_eager(self):
        runner = MusaGraphRunner("npu")
        self.assertEqual(runner.capture(lambda value: value * 2, 21), 42)


if __name__ == "__main__":
    unittest.main()
