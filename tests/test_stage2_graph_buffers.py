# SPDX-License-Identifier: LGPL-3.0-or-later
"""CPU tests for fixed per-bucket input-buffer preparation and refresh."""

import importlib.util
from pathlib import Path
import unittest

import torch

from deepmd_musa_ext.nano.frame_store import FrameBatch


_BENCH_PATH = Path(__file__).resolve().parents[1] / "benchmarks" / "stage2_auto1024.py"
_SPEC = importlib.util.spec_from_file_location("stage2_auto1024_test_module", _BENCH_PATH)
_BENCH = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_BENCH)


def make_batch(coord_value: float = 1.0, *, coord_shape=(2, 3)) -> FrameBatch:
    coord = torch.full(coord_shape, coord_value)
    return FrameBatch(
        fields={"coord": coord, "atype": torch.zeros((1, 2), dtype=torch.long), "optional": None},
        frame_ids=torch.tensor([0]),
        n_node=torch.tensor([2]),
        row_ptr=torch.tensor([0, 1, 2]),
        edge_src=torch.tensor([0, 1]),
        edge_frame=torch.tensor([0, 0]),
        col_idx=torch.tensor([1, 0]),
        shift=torch.zeros((2, 3), dtype=torch.long),
        edge_mask=torch.tensor([True, True]),
        edge_count=2,
        edge_bucket=2,
        destination_order=torch.tensor([0, 1]),
        destination_row_ptr=torch.tensor([0, 1, 2]),
        source_order=torch.tensor([0, 1]),
        source_row_ptr=torch.tensor([0, 1, 2]),
        total_nodes=2,
    )


class Stage2GraphBufferTests(unittest.TestCase):
    def test_bucket_receives_distinct_fixed_device_buffers_and_refill(self):
        source = make_batch(1.0)
        static = _BENCH._static_device_batch(torch, source, torch.device("cpu"))
        self.assertNotEqual(static.fields["coord"].data_ptr(), source.fields["coord"].data_ptr())
        source.fields["coord"].fill_(3.0)
        _BENCH._copy_device_batch(torch, static, source)
        self.assertTrue(torch.equal(static.fields["coord"], source.fields["coord"]))
        self.assertIsNone(static.fields["optional"])

    def test_bucket_refuses_changed_tensor_shape(self):
        static = _BENCH._static_device_batch(
            torch, make_batch(), torch.device("cpu")
        )
        with self.assertRaisesRegex(ValueError, "changed shape"):
            _BENCH._copy_device_batch(torch, static, make_batch(coord_shape=(3, 2)))

if __name__ == "__main__":
    unittest.main()
