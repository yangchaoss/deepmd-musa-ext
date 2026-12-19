# SPDX-License-Identifier: LGPL-3.0-or-later
"""FrameStore batch assembly and edge-only padding tests."""

import unittest

import numpy as np

from deepmd_musa_ext.nano.frame_store import (
    FrameStore,
    build_periodic_csr,
    csr_from_rows,
    auto1024_batch_size,
)


class FrameStoreTests(unittest.TestCase):
    def make_store(self, nframes, natoms):
        atype = np.tile(np.arange(natoms, dtype=np.int32), (nframes, 1))
        coord = np.arange(nframes * natoms * 3, dtype=np.float32).reshape(nframes, natoms * 3)
        energy = np.arange(nframes, dtype=np.float32).reshape(nframes, 1)
        rows = [[(i + 1) % natoms] for i in range(natoms)]
        csr = csr_from_rows(rows)
        return FrameStore(
            {"atype": atype, "coord": coord, "energy": energy},
            [csr] * nframes,
        )

    def test_auto1024_bucket_shapes_preserve_atoms(self):
        self.assertEqual(auto1024_batch_size(108), 10)
        self.assertEqual(auto1024_batch_size(72), 15)
        for nframes, natoms in ((10, 108), (15, 72)):
            store = self.make_store(nframes, natoms)
            batch = store.assemble(range(nframes))
            self.assertEqual(batch.fields["coord"].shape, (nframes, natoms * 3))
            self.assertEqual(batch.n_node.tolist(), [natoms] * nframes)
            self.assertEqual(batch.atom_count, nframes * natoms)
            self.assertEqual(int(batch.edge_mask.sum()), nframes * natoms)
            self.assertEqual(batch.edge_bucket % 1024, 0)
            self.assertLess(batch.edge_bucket - batch.edge_count, 1024)
            self.assertEqual(
                batch.edge_frame[: batch.edge_count].tolist(),
                [frame for frame in range(nframes) for _ in range(natoms)],
            )
            self.assertTrue(np.all(batch.edge_frame[batch.edge_count :] == 0))
            self.assertFalse(batch.edge_mask[-1])
            self.assertEqual(int(batch.row_ptr[-1]), batch.edge_count)

    def test_explicit_edge_bucket_pads_edges_only(self):
        store = self.make_store(10, 108)
        batch = store.assemble(range(10), edge_bucket=2048)
        self.assertEqual(batch.atom_count, 1080)
        self.assertEqual(len(batch.n_node), 10)
        self.assertEqual(len(batch.edge_mask), 2048)
        self.assertEqual(int(batch.edge_mask.sum()), 1080)
        self.assertFalse(batch.edge_mask[1080:].any())
        self.assertEqual(batch.col_idx[1080:].tolist(), [0] * (2048 - 1080))
        self.assertEqual(batch.edge_src[1080:].tolist(), [0] * (2048 - 1080))
        self.assertEqual(batch.edge_frame[:1080].tolist(), [i // 108 for i in range(1080)])
        self.assertEqual(batch.edge_frame[1080:].tolist(), [0] * (2048 - 1080))
        self.assertEqual(int(batch.row_ptr[-1]), 1080)

    def test_exact_edge_capacity_disables_padding_without_atom_axis_changes(self):
        store = self.make_store(10, 108)
        batch = store.assemble(range(10), edge_bucket=1080)
        self.assertEqual(batch.edge_count, 1080)
        self.assertEqual(batch.edge_bucket, 1080)
        self.assertTrue(batch.edge_mask.all())
        self.assertEqual(batch.atom_count, 1080)
        self.assertEqual(batch.n_node.tolist(), [108] * 10)

    def test_default_edge_bucket_limits_padding(self):
        store = FrameStore(
            {"atype": np.zeros((1, 3), dtype=np.int32)},
            [csr_from_rows([[1, 2], [0], [0]])],
        )
        batch = store.assemble([0])
        self.assertEqual(batch.edge_bucket, 1024)
        self.assertLess(batch.edge_bucket - batch.edge_count, 1024)

    def test_periodic_csr_wraps(self):
        coord = np.asarray([[0.1, 0, 0], [9.9, 0, 0]], dtype=np.float64)
        csr = build_periodic_csr(coord, np.eye(3) * 10, 0.5)
        self.assertEqual(csr.row_ptr.tolist(), [0, 1, 2])
        self.assertEqual(csr.col_idx.tolist(), [1, 0])
        self.assertEqual(csr.shift.tolist(), [[-1, 0, 0], [1, 0, 0]])

    def test_periodic_csr_keeps_all_images_inside_cutoff(self):
        coord = np.asarray([[0.0, 0, 0], [5.0, 0, 0]], dtype=np.float64)
        csr = build_periodic_csr(coord, np.eye(3) * 10, 6.0)
        self.assertEqual(csr.row_ptr.tolist(), [0, 2, 4])
        self.assertEqual(csr.col_idx.tolist(), [1, 1, 0, 0])
        self.assertEqual(
            csr.shift.tolist(),
            [[-1, 0, 0], [0, 0, 0], [0, 0, 0], [1, 0, 0]],
        )

    def test_periodic_csr_allows_nonzero_self_images_but_not_central_self(self):
        coord = np.zeros((1, 3), dtype=np.float64)
        csr = build_periodic_csr(coord, np.eye(3) * 2, 2.1)
        self.assertEqual(csr.row_ptr.tolist(), [0, 6])
        self.assertEqual(csr.col_idx.tolist(), [0] * 6)
        self.assertEqual(len({tuple(row) for row in csr.shift.tolist()}), 6)
        store = FrameStore({"atype": np.zeros((1, 1), dtype=np.int32)}, [csr])
        self.assertEqual(store.assemble([0]).edge_count, 6)
        with self.assertRaises(ValueError):
            csr_from_rows([[0]], [[(0, 0, 0)]])

    def test_rejects_bad_edges_or_capacity(self):
        with self.assertRaises(ValueError):
            csr_from_rows([[1], [2]])
        store = self.make_store(10, 108)
        with self.assertRaises(ValueError):
            store.assemble(range(10), edge_bucket=1000)
        with self.assertRaises(ValueError):
            store.assemble(range(10), edge_bucket=2047)
        with self.assertRaises(ValueError):
            store.assemble([0.5])

    def test_concatenated_row_sources_match_each_frame(self):
        csr = csr_from_rows([[1, 2], [0], [0, 1]])
        store = FrameStore(
            {"atype": np.zeros((2, 3), dtype=np.int32)}, [csr, csr]
        )
        batch = store.assemble([1, 0], edge_bucket=1024)
        self.assertEqual(batch.row_ptr.tolist(), [0, 2, 3, 5, 7, 8, 10])
        self.assertEqual(batch.edge_src[:10].tolist(), [0, 0, 1, 2, 2, 3, 3, 4, 5, 5])
        self.assertEqual(batch.col_idx[:10].tolist(), [1, 2, 0, 0, 1, 4, 5, 3, 3, 4])
        self.assertEqual(batch.edge_frame[:10].tolist(), [0] * 5 + [1] * 5)
        self.assertEqual(batch.n_node.tolist(), [3, 3])
        self.assertEqual(batch.atom_count, 6)

    def test_prebuilds_both_csr_directions_and_keeps_padding_out_of_rows(self):
        csr = csr_from_rows([[1, 2], [0], [0, 1]])
        store = FrameStore(
            {"atype": np.zeros((2, 3), dtype=np.int32)}, [csr, csr]
        )
        batch = store.assemble([0, 1], edge_bucket=1024)
        self.assertEqual(batch.destination_order[:10].tolist(), list(range(10)))
        self.assertEqual(batch.destination_row_ptr.tolist(), batch.row_ptr.tolist())
        self.assertEqual(batch.source_order[:10].tolist(), [2, 3, 0, 4, 1, 7, 8, 5, 9, 6])
        self.assertEqual(batch.source_row_ptr.tolist(), [0, 2, 4, 5, 7, 9, 10])
        self.assertEqual(batch.source_order[batch.edge_count:].tolist(), list(range(10, 1024)))
        self.assertEqual(batch.edge_frame[:10].tolist(), [0] * 5 + [1] * 5)
        self.assertTrue(np.all(batch.edge_frame[batch.edge_count :] == 0))
        self.assertEqual(batch.atom_count, 6)
        self.assertEqual(batch.n_node.tolist(), [3, 3])

    def test_rejects_malformed_csr_frame(self):
        malformed = type("CSR", (), {
            "row_ptr": np.asarray([0, 2, 1, 1]),
            "col_idx": np.asarray([1], dtype=np.int32),
            "shift": np.zeros((1, 3), dtype=np.int32),
        })()
        with self.assertRaises(ValueError):
            FrameStore({"atype": np.zeros((1, 3), dtype=np.int32)}, [malformed])


if __name__ == "__main__":
    unittest.main()
