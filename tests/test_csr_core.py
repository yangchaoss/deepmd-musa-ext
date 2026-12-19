# SPDX-License-Identifier: LGPL-3.0-or-later
"""CPU checks for CSR execution, analytic forces, and optimizer handoff."""

import unittest

import numpy as np
import torch

from deepmd_musa_ext.nano.csr_core import (
    CSRGraphUnsupported,
    CSRPairPotential,
    assign_param_gradients,
    csr_pair_energy_force,
    execute_frame_batch,
)
from deepmd_musa_ext.nano.frame_store import FrameStore, csr_from_rows


class CSRCoreTests(unittest.TestCase):
    def make_batch(self, *, edge_bucket=None):
        fields = {
            "atype": np.zeros((2, 2), dtype=np.int32),
            "coord": np.asarray(
                [[[0.1, 0.0, 0.0], [9.9, 0.0, 0.0]],
                 [[0.2, 0.0, 0.0], [9.8, 0.0, 0.0]]],
                dtype=np.float64,
            ),
            "cell": np.tile(np.eye(3, dtype=np.float64) * 10.0, (2, 1, 1)),
        }
        csr = csr_from_rows([[1], [0]], [[(-1, 0, 0)], [(1, 0, 0)]])
        store = FrameStore(fields, [csr, csr])
        return store.assemble([0, 1], edge_bucket=edge_bucket)

    def test_csr_core_uses_periodic_edges_and_preserves_denominator(self):
        batch = self.make_batch()
        model = CSRPairPotential(1.5, dtype=torch.float64)
        out = model.forward_csr_batch(batch)
        self.assertEqual(batch.n_node.tolist(), [2, 2])
        self.assertEqual(batch.atom_count, 4)
        self.assertEqual(out["energy"].shape, (2,))
        self.assertEqual(out["force"].shape, (2, 2, 3))
        torch.testing.assert_close(out["energy"], torch.tensor([0.03, 0.12], dtype=torch.float64))
        self.assertEqual(int(batch.edge_mask.sum()), batch.edge_count)

    def test_empty_graph_has_zero_energy_force_and_gradient(self):
        fields = {
            "atype": np.zeros((1, 2), dtype=np.int32),
            "coord": np.zeros((1, 2, 3), dtype=np.float64),
            "cell": np.eye(3, dtype=np.float64)[None],
        }
        batch = FrameStore(fields, [csr_from_rows([[], []])]).assemble([0])
        model = CSRPairPotential(dtype=torch.float64)
        output = model.forward_csr_batch(batch)
        torch.testing.assert_close(output["energy"], torch.zeros(1, dtype=torch.float64))
        torch.testing.assert_close(output["force"], torch.zeros((1, 2, 3), dtype=torch.float64))
        grad = torch.autograd.grad(output["energy"].sum() + output["force"].sum(), model.stiffness)[0]
        torch.testing.assert_close(grad, torch.tensor(0.0, dtype=torch.float64))

    def test_edge_padding_does_not_change_energy_force_or_gradient(self):
        batch = self.make_batch()
        padded = self.make_batch(edge_bucket=2048)
        model = CSRPairPotential(1.2, dtype=torch.float64)
        plain = model.forward_csr_batch(batch)
        padded_out = model.forward_csr_batch(padded)
        torch.testing.assert_close(plain["energy"], padded_out["energy"], rtol=0, atol=0)
        torch.testing.assert_close(plain["force"], padded_out["force"], rtol=0, atol=0)
        self.assertEqual(padded.n_node.tolist(), [2, 2])
        self.assertEqual(padded.atom_count, 4)
        self.assertEqual(int(padded.edge_mask.sum()), 4)

        plain_loss = plain["energy"].square().sum() + plain["force"].square().sum()
        plain_grad = torch.autograd.grad(plain_loss, model.stiffness, retain_graph=True)[0]
        padded_loss = padded_out["energy"].square().sum() + padded_out["force"].square().sum()
        padded_grad = torch.autograd.grad(padded_loss, model.stiffness)[0]
        torch.testing.assert_close(plain_grad, padded_grad, rtol=0, atol=0)

    def test_analytic_force_matches_energy_derivative_and_double_backward(self):
        batch = self.make_batch()
        coord = torch.tensor(batch.fields["coord"], dtype=torch.float64, requires_grad=True)
        stiffness = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
        output = csr_pair_energy_force(batch, stiffness, coord_override=coord)
        energy_grad = torch.autograd.grad(output["energy"].sum(), coord, create_graph=True)[0]
        torch.testing.assert_close(output["force"], -energy_grad, rtol=1e-12, atol=1e-12)

        def both(x, k):
            result = csr_pair_energy_force(batch, k, coord_override=x)
            return result["energy"], result["force"]

        self.assertTrue(
            torch.autograd.gradgradcheck(
                both, (coord.detach().requires_grad_(True), stiffness.detach().requires_grad_(True)),
                eps=1e-6, atol=1e-5, rtol=1e-4,
            )
        )

    def test_dispatch_falls_back_only_for_explicitly_unsupported_csr(self):
        batch = self.make_batch()
        calls = []

        def fallback(fields, *, n_node):
            calls.append((fields, n_node))
            return "native"

        class Unsupported:
            def forward_csr_batch(self, _batch):
                raise CSRGraphUnsupported("no CSR descriptor")

        result = execute_frame_batch(Unsupported(), batch, native_fallback=fallback)
        self.assertEqual(result.output, "native")
        self.assertEqual(result.path, "native-fallback")
        self.assertEqual(calls[0][1].tolist(), [2, 2])

        with self.assertRaises(CSRGraphUnsupported):
            execute_frame_batch(object(), batch)

        class Broken:
            def forward_csr_batch(self, _batch):
                raise RuntimeError("bad numerical kernel")

        with self.assertRaisesRegex(RuntimeError, "bad numerical kernel"):
            execute_frame_batch(Broken(), batch, native_fallback=fallback)
        self.assertEqual(len(calls), 1)

    def test_full_119_row_param_grad_handoff_and_fail_closed_rollback(self):
        table = torch.nn.Parameter(torch.zeros((119, 8), dtype=torch.float32))
        weight = torch.nn.Parameter(torch.ones((2, 3), dtype=torch.float32))
        params = {"T": table, "w": weight}
        grads = {"T": torch.zeros_like(table), "w": torch.full_like(weight, 2.0)}
        grads["T"][23] = 1.0
        receipt = assign_param_gradients(params, grads)
        self.assertEqual(receipt.table_rows, 119)
        self.assertEqual(receipt.parameter_count, 2)
        self.assertEqual(tuple(table.grad.shape), (119, 8))
        torch.testing.assert_close(table.grad[23], torch.ones(8))
        torch.testing.assert_close(table.grad[22], torch.zeros(8))
        torch.testing.assert_close(weight.grad, torch.full((2, 3), 2.0))

        previous = {name: parameter.grad for name, parameter in params.items()}
        bad = {"T": torch.zeros((3, 8)), "w": torch.full_like(weight, float("nan"))}
        with self.assertRaises(ValueError):
            assign_param_gradients(params, bad)
        self.assertIs(table.grad, previous["T"])
        self.assertIs(weight.grad, previous["w"])


if __name__ == "__main__":
    unittest.main()
