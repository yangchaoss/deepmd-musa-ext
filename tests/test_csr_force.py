# SPDX-License-Identifier: LGPL-3.0-or-later
"""CPU checks for the optional DeepMD CSR force-adjoint hook."""

import unittest

import torch

from deepmd_musa_ext.nano.csr_core import CSRGraphUnsupported
from deepmd_musa_ext.nano.csr_force import (
    csr_force_graph_scope,
    import_reducer,
    make_csr_edge_energy_deriv,
)


def frame_id_from_n_node(n_node, *, n_total):
    return torch.repeat_interleave(
        torch.arange(n_node.numel(), device=n_node.device),
        n_node.to(dtype=torch.long),
        output_size=n_total,
    )


def segment_sum(values, indices, rows):
    return values.new_zeros((rows, *values.shape[1:])).index_add(0, indices, values)


def native_edge_force_virial(g_e, edge_vec, edge_index, edge_mask, n_node, node_capacity=None):
    rows = int(node_capacity if node_capacity is not None else n_node.sum())
    g = g_e * edge_mask[:, None].to(g_e.dtype)
    src, dst = edge_index[0] % rows, edge_index[1] % rows
    force = segment_sum(g, dst, rows) - segment_sum(g, src, rows)
    atom_virial = segment_sum(-(g[:, :, None] * edge_vec[:, None, :]), src, rows)
    node_frame = frame_id_from_n_node(n_node, n_total=rows)
    virial = segment_sum(atom_virial, node_frame, n_node.shape[0])
    return force, atom_virial, virial


def native_edge_energy_deriv(
    energy,
    edge_vec,
    edge_index,
    edge_mask,
    n_node,
    destination_order=None,
    destination_row_ptr=None,
    source_order=None,
    source_row_ptr=None,
    node_capacity=None,
    *,
    do_atomic_virial=False,
    create_graph=False,
    force_precision=None,
):
    (g_e,) = torch.autograd.grad(
        energy.sum() if energy.dim() else energy,
        edge_vec,
        create_graph=create_graph,
        retain_graph=True,
    )
    force, atom_virial, virial = native_edge_force_virial(
        g_e, edge_vec, edge_index, edge_mask, n_node, node_capacity
    )
    return force, atom_virial if do_atomic_virial else None, virial


def reference_csr_reduce(data, index, order, row_ptr, mask):
    rows = []
    for row in range(row_ptr.numel() - 1):
        begin, end = int(row_ptr[row]), int(row_ptr[row + 1])
        ids = order[begin:end].to(torch.long)
        if ids.numel():
            ids = ids[mask.index_select(0, ids)]
        if ids.numel():
            rows.append(data.index_select(0, ids).sum(dim=0))
        else:
            rows.append(data.new_zeros((data.shape[1],)))
    return torch.stack(rows) if rows else data.new_zeros((0, data.shape[1]))


def csr_view(index, rows, mask):
    # FrameStore places active edges in destination/source row order and leaves
    # E padding at the tail; match the optional reducer's fail-closed contract.
    key = torch.where(mask, index, torch.full_like(index, rows))
    order = torch.argsort(key, stable=True)
    counts = torch.bincount(index[mask], minlength=rows)
    ptr = torch.cat((torch.zeros(1, dtype=torch.long), counts.cumsum(0)))
    return order, ptr


def evaluate(derivative, reducer_enabled):
    edge_vec = torch.tensor(
        [[0.2, 0.3, -0.4], [0.5, -0.1, 0.8], [-0.6, 0.7, 0.1],
         [0.9, 0.2, -0.3], [-0.2, -0.5, 0.4], [0.1, 0.6, 0.5]],
        dtype=torch.float64,
        requires_grad=True,
    )
    theta = torch.tensor(1.7, dtype=torch.float64, requires_grad=True)
    energy = theta * edge_vec.pow(3).sum()
    edge_index = torch.tensor([[0, 1, 2, 0, 1, 2], [1, 2, 0, 2, 0, 1]])
    edge_mask = torch.tensor([True, True, True, True, False, True])
    n_node = torch.tensor([3], dtype=torch.long)
    dst_order, dst_ptr = csr_view(edge_index[1], 3, edge_mask)
    src_order, src_ptr = csr_view(edge_index[0], 3, edge_mask)
    kwargs = dict(
        energy=energy,
        edge_vec=edge_vec,
        edge_index=edge_index,
        edge_mask=edge_mask,
        n_node=n_node,
        destination_order=dst_order,
        destination_row_ptr=dst_ptr,
        source_order=src_order,
        source_row_ptr=src_ptr,
        node_capacity=3,
        do_atomic_virial=True,
        create_graph=True,
    )
    if reducer_enabled:
        with csr_force_graph_scope():
            force, atom_virial, virial = derivative(**kwargs)
    else:
        force, atom_virial, virial = derivative(**kwargs)
    loss = force.square().sum() + atom_virial.square().sum() * 0.07 + virial.square().sum() * 0.03
    first = torch.autograd.grad(loss, theta, create_graph=True)[0]
    second = torch.autograd.grad(first, theta)[0]
    return force, atom_virial, virial, first, second


class CSRForceTests(unittest.TestCase):
    def setUp(self):
        self.derivative = make_csr_edge_energy_deriv(
            native_edge_energy_deriv, reference_csr_reduce
        )

    def test_csr_reduction_matches_native_force_and_double_backward(self):
        native = evaluate(native_edge_energy_deriv, False)
        actual = evaluate(self.derivative, True)
        for native_value, actual_value in zip(native, actual):
            self.assertTrue(torch.allclose(native_value, actual_value, atol=1e-12, rtol=1e-12))

    def test_native_path_is_unchanged_outside_csr_scope(self):
        native = evaluate(native_edge_energy_deriv, False)
        actual = evaluate(self.derivative, False)
        for native_value, actual_value in zip(native, actual):
            self.assertTrue(torch.equal(native_value, actual_value))

    def test_requested_csr_path_rejects_missing_metadata(self):
        edge_vec = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
        energy = edge_vec.square().sum()
        with csr_force_graph_scope(), self.assertRaisesRegex(
            CSRGraphUnsupported, "metadata is incomplete"
        ):
            self.derivative(
                energy,
                edge_vec,
                torch.tensor([[0, 1], [1, 0]]),
                torch.ones(2, dtype=torch.bool),
                torch.tensor([2]),
                node_capacity=2,
                create_graph=True,
            )

    def test_node_capacity_mismatch_fails_closed_to_native_derivative(self):
        calls = []
        sentinel = ("native-force", None, "native-virial")

        def native(*args, **kwargs):
            calls.append((args, kwargs))
            return sentinel

        derivative = make_csr_edge_energy_deriv(native, reference_csr_reduce)
        edge_vec = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
        with csr_force_graph_scope():
            result = derivative(
                edge_vec.square().sum(),
                edge_vec,
                torch.tensor([[0, 1], [1, 0]]),
                torch.ones(2, dtype=torch.bool),
                torch.tensor([2]),
                torch.tensor([0, 1]),
                torch.tensor([0, 1, 2]),
                torch.tensor([0, 1]),
                torch.tensor([0, 1, 2]),
                node_capacity=1,
                create_graph=True,
            )
        self.assertEqual(result, sentinel)
        self.assertEqual(len(calls), 1)

    def test_probe_only_records_actual_bucket_contract_and_falls_back(self):
        calls = []
        receipt = []
        sentinel = ("native-force", None, "native-virial")

        def native(*args, **kwargs):
            calls.append((args, kwargs))
            return sentinel

        derivative = make_csr_edge_energy_deriv(
            native, reference_csr_reduce, probe_only=True, contract_receipt=receipt
        )
        edge_vec = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
        with csr_force_graph_scope():
            result = derivative(
                edge_vec.square().sum(),
                edge_vec,
                torch.tensor([[0, 1], [1, 0]]),
                torch.ones(2, dtype=torch.bool),
                torch.tensor([2]),
                torch.tensor([0, 1]),
                torch.tensor([0, 1, 2]),
                torch.tensor([0, 1]),
                torch.tensor([0, 1, 2]),
                node_capacity=2,
                create_graph=True,
            )
        self.assertEqual(result, sentinel)
        self.assertEqual(len(calls), 1)
        self.assertEqual(receipt[0]["destination_csr_rows"], 2)
        self.assertEqual(receipt[0]["source_csr_rows"], 2)
        self.assertEqual(receipt[0]["node_capacity"], 2)
        self.assertFalse(receipt[0]["eligible"])
        self.assertEqual(receipt[0]["fallback"], "probe-only")

    def test_reducer_loader_rejects_non_importable_spec(self):
        with self.assertRaisesRegex(ValueError, "module:function"):
            import_reducer("musa_ops")


if __name__ == "__main__":
    unittest.main()
