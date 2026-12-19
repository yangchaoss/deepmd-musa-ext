from __future__ import annotations

import unittest

import torch

from deepmd_musa_ext.nano.csr_force_fp64 import segment_reduce_csr_fp64


class CSRForceFP64Tests(unittest.TestCase):
    def test_sorted_masked_rows_use_fp64_reference_and_are_repeatable(self):
        data = torch.tensor(
            [[1.0e8, 1.0], [1.0, 2.0], [-1.0e8, 3.0], [4.0, 5.0]],
            dtype=torch.float32,
        )
        dst = torch.tensor([0, 0, 0, 2], dtype=torch.int64)
        order = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
        ptr = torch.tensor([0, 3, 3, 4], dtype=torch.int64)
        mask = torch.tensor([True, True, False, True])

        first = segment_reduce_csr_fp64(data, dst, order, ptr, mask)
        second = segment_reduce_csr_fp64(data, dst, order, ptr, mask)
        expected = torch.tensor([[1.0e8 + 1.0, 3.0], [0.0, 0.0], [4.0, 5.0]])

        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.equal(first, expected))

    def test_backward_gathers_row_gradient_and_masks_inactive_edges(self):
        data = torch.randn(4, 3, dtype=torch.float32, requires_grad=True)
        dst = torch.tensor([1, 0, 1, 2], dtype=torch.int64)
        order = torch.tensor([1, 0, 2, 3], dtype=torch.int64)
        ptr = torch.tensor([0, 1, 3, 4], dtype=torch.int64)
        mask = torch.tensor([True, True, False, True])

        reduced = segment_reduce_csr_fp64(data, dst, order, ptr, mask)
        expected = torch.zeros_like(data)
        row_gradient = 2.0 * reduced.detach()
        for edge_id in range(data.shape[0]):
            if mask[edge_id]:
                expected[edge_id] = row_gradient[dst[edge_id]]
        reduced.square().sum().backward()

        self.assertEqual(tuple(data.grad.shape), tuple(data.shape))
        self.assertTrue(torch.isfinite(data.grad).all())
        self.assertTrue(torch.equal(data.grad, expected))

    def test_rejects_inconsistent_csr_shapes(self):
        with self.assertRaisesRegex(ValueError, "invalid CSR"):
            segment_reduce_csr_fp64(
                torch.ones(2, 1),
                torch.zeros(2, dtype=torch.int64),
                torch.zeros(1, dtype=torch.int64),
                torch.zeros(2, dtype=torch.int64),
                torch.ones(2, dtype=torch.bool),
            )


if __name__ == "__main__":
    unittest.main()
