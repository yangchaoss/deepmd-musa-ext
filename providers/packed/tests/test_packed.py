# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare packed CSR to a fresh, independently sorted reference including false edges."""

import torch
from deepmd_musa_replay.engine import _copy, _shape

from deepmd_musa_ext.packed import pack, unpack


def reference(index, mask, n):
    key = torch.where(mask, index, n)
    order = torch.argsort(key, stable=True)
    ptr = torch.searchsorted(key[order], torch.arange(n + 1))
    return order, ptr


def test_reused_csr():
    gen = torch.Generator().manual_seed(177)
    seen = 0
    for n in (1, 72, 108):
        for cap in (17, 6144):
            buf = None
            for e in (cap, 1, cap // 2, cap - 3, cap):
                for fill in (0.0, 0.83, 1.0):
                    idx = torch.randint(n, (2, e), generator=gen)
                    mask = torch.rand(e, generator=gen) < fill
                    perm = reference(idx[1], mask, n)[0]
                    idx = idx[:, perm]
                    mask = mask[perm]
                    r = torch.randn((e, 3), generator=gen)
                    local = torch.tensor([n])
                    dst, dp = reference(idx[1], mask, n)
                    src, sp = reference(idx[0], mask, n)
                    payload = pack(local, dst, dp, src, sp, cap)
                    inputs = (torch.arange(n), local, payload, idx, r, mask)
                    if buf is None:
                        buf = tuple(
                            torch.empty(_shape(i, x, cap), dtype=x.dtype)
                            for i, x in enumerate(inputs)
                        )
                    _copy(buf, inputs)
                    l, dptr, sptr, dorder, sorder = unpack(buf[2], n, cap)
                    assert torch.equal(l, local) and not buf[5][e:].any()
                    assert torch.equal(buf[4][:e], r) and (buf[4][e:] == 1).all()
                    for i, (order, ptr) in enumerate(((sorder, sptr), (dorder, dptr))):
                        expected, offset = reference(buf[3][i], buf[5], n)
                        assert torch.equal(order, expected) and torch.equal(ptr, offset)
                    seen += 1
    assert seen == 90


if __name__ == "__main__":
    test_reused_csr()
    print("packed CSR: 90 cases passed")
