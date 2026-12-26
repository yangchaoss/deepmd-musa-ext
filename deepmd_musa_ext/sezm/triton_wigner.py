# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fast 2D coalesced Triton kernels for ``sezm_triton::wigner_monomials*`` on MUSA."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

_EXP_CACHE: dict[tuple[tuple[int, ...], str, int], torch.Tensor] = {}


def _get_exp_tensor(exponents: list[int], device: torch.device, cache: bool = True) -> torch.Tensor:
    key = (tuple(exponents), device.type, device.index or 0)
    t = _EXP_CACHE.get(key) if cache else None
    if t is None:
        m = len(exponents) // 4
        t = torch.tensor(exponents, device=device, dtype=torch.int32).view(m, 4).contiguous()
        if cache:
            _EXP_CACHE[key] = t
    return t


@triton.jit
def _wm_fwd_2d_k(
    q_ptr,
    exp_ptr,
    out_ptr,
    n_edge,
    M: tl.constexpr,
    MAXP: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    offs_e = (tl.program_id(0) * BLOCK_E + tl.arange(0, BLOCK_E)).to(tl.int64)
    offs_m = tl.arange(0, BLOCK_M)
    me = offs_e < n_edge
    mm = offs_m < M
    q0 = tl.load(q_ptr + offs_e * 4 + 0, mask=me, other=0.0)[:, None]
    q1 = tl.load(q_ptr + offs_e * 4 + 1, mask=me, other=0.0)[:, None]
    q2 = tl.load(q_ptr + offs_e * 4 + 2, mask=me, other=0.0)[:, None]
    q3 = tl.load(q_ptr + offs_e * 4 + 3, mask=me, other=0.0)[:, None]
    e0 = tl.load(exp_ptr + offs_m * 4 + 0, mask=mm, other=0)[None, :]
    e1 = tl.load(exp_ptr + offs_m * 4 + 1, mask=mm, other=0)[None, :]
    e2 = tl.load(exp_ptr + offs_m * 4 + 2, mask=mm, other=0)[None, :]
    e3 = tl.load(exp_ptr + offs_m * 4 + 3, mask=mm, other=0)[None, :]
    one = tl.full((BLOCK_E, BLOCK_M), 1.0, dtype=tl.float32)
    zero = tl.zeros((BLOCK_E, BLOCK_M), dtype=tl.float32)
    a = tl.where(e0 == 0, one, zero)
    b = tl.where(e1 == 0, one, zero)
    c = tl.where(e2 == 0, one, zero)
    d = tl.where(e3 == 0, one, zero)
    pa = one
    pb = one
    pc = one
    pd = one
    for power in tl.static_range(1, MAXP + 1):
        pa *= q0
        pb *= q1
        pc *= q2
        pd *= q3
        a = tl.where(e0 == power, pa, a)
        b = tl.where(e1 == power, pb, b)
        c = tl.where(e2 == power, pc, c)
        d = tl.where(e3 == power, pd, d)
    tl.store(
        out_ptr + offs_e[:, None] * M + offs_m[None, :],
        (a * b) * (c * d),
        mask=me[:, None] & mm[None, :],
    )


@triton.jit
def _wm_bwd2_noatom_k(
    g_ptr,
    q_ptr,
    h_ptr,
    exp_ptr,
    gg_ptr,
    gq_ptr,
    n_edge,
    M: tl.constexpr,
    MAXP: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    offs_e = (tl.program_id(0) * BLOCK_E + tl.arange(0, BLOCK_E)).to(tl.int64)
    offs_m = tl.arange(0, BLOCK_M)
    mask_e = offs_e < n_edge
    mask_m = offs_m < M
    mask = mask_e[:, None] & mask_m[None, :]
    q0 = tl.load(q_ptr + offs_e * 4 + 0, mask=mask_e, other=0.0)[:, None]
    q1 = tl.load(q_ptr + offs_e * 4 + 1, mask=mask_e, other=0.0)[:, None]
    q2 = tl.load(q_ptr + offs_e * 4 + 2, mask=mask_e, other=0.0)[:, None]
    q3 = tl.load(q_ptr + offs_e * 4 + 3, mask=mask_e, other=0.0)[:, None]
    v0 = tl.load(h_ptr + offs_e * 4 + 0, mask=mask_e, other=0.0)[:, None]
    v1 = tl.load(h_ptr + offs_e * 4 + 1, mask=mask_e, other=0.0)[:, None]
    v2 = tl.load(h_ptr + offs_e * 4 + 2, mask=mask_e, other=0.0)[:, None]
    v3 = tl.load(h_ptr + offs_e * 4 + 3, mask=mask_e, other=0.0)[:, None]
    e0 = tl.load(exp_ptr + offs_m * 4 + 0, mask=mask_m, other=0)[None, :]
    e1 = tl.load(exp_ptr + offs_m * 4 + 1, mask=mask_m, other=0)[None, :]
    e2 = tl.load(exp_ptr + offs_m * 4 + 2, mask=mask_m, other=0)[None, :]
    e3 = tl.load(exp_ptr + offs_m * 4 + 3, mask=mask_m, other=0)[None, :]

    one = tl.full((BLOCK_E, BLOCK_M), 1.0, dtype=tl.float32)
    zero = tl.zeros((BLOCK_E, BLOCK_M), dtype=tl.float32)
    a = tl.where(e0 == 0, one, zero)
    b = tl.where(e1 == 0, one, zero)
    c = tl.where(e2 == 0, one, zero)
    d = tl.where(e3 == 0, one, zero)
    am1 = zero
    bm1 = zero
    cm1 = zero
    dm1 = zero
    am2 = zero
    bm2 = zero
    cm2 = zero
    dm2 = zero
    pa = one
    pb = one
    pc = one
    pd = one
    pa_prev = zero
    pb_prev = zero
    pc_prev = zero
    pd_prev = zero
    for power in tl.static_range(1, MAXP + 1):
        pa_prev2 = pa_prev
        pb_prev2 = pb_prev
        pc_prev2 = pc_prev
        pd_prev2 = pd_prev
        pa_prev = pa
        pb_prev = pb
        pc_prev = pc
        pd_prev = pd
        pa *= q0
        pb *= q1
        pc *= q2
        pd *= q3
        a = tl.where(e0 == power, pa, a)
        b = tl.where(e1 == power, pb, b)
        c = tl.where(e2 == power, pc, c)
        d = tl.where(e3 == power, pd, d)
        am1 = tl.where(e0 == power, pa_prev, am1)
        bm1 = tl.where(e1 == power, pb_prev, bm1)
        cm1 = tl.where(e2 == power, pc_prev, cm1)
        dm1 = tl.where(e3 == power, pd_prev, dm1)
        am2 = tl.where(e0 == power, pa_prev2, am2)
        bm2 = tl.where(e1 == power, pb_prev2, bm2)
        cm2 = tl.where(e2 == power, pc_prev2, cm2)
        dm2 = tl.where(e3 == power, pd_prev2, dm2)

    ef0 = e0.to(tl.float32)
    ef1 = e1.to(tl.float32)
    ef2 = e2.to(tl.float32)
    ef3 = e3.to(tl.float32)
    d0 = ef0 * am1 * ((b * c) * d)
    d1 = ef1 * bm1 * ((a * c) * d)
    d2 = ef2 * cm1 * ((a * b) * d)
    d3 = ef3 * dm1 * ((a * b) * c)

    h00 = ef0 * (ef0 - 1.0) * am2 * ((b * c) * d)
    h11 = ef1 * (ef1 - 1.0) * bm2 * ((a * c) * d)
    h22 = ef2 * (ef2 - 1.0) * cm2 * ((a * b) * d)
    h33 = ef3 * (ef3 - 1.0) * dm2 * ((a * b) * c)
    h01 = ef0 * ef1 * am1 * bm1 * (c * d)
    h02 = ef0 * ef2 * am1 * cm1 * (b * d)
    h03 = ef0 * ef3 * am1 * dm1 * (b * c)
    h12 = ef1 * ef2 * bm1 * cm1 * (a * d)
    h13 = ef1 * ef3 * bm1 * dm1 * (a * c)
    h23 = ef2 * ef3 * cm1 * dm1 * (a * b)

    g_offsets = offs_e[:, None] * M + offs_m[None, :]
    g = tl.load(g_ptr + g_offsets, mask=mask, other=0.0)
    tl.store(gg_ptr + g_offsets, v0 * d0 + v1 * d1 + v2 * d2 + v3 * d3, mask=mask)
    tl.store(gq_ptr + offs_e * 4 + 0, tl.sum(g * (v0 * h00 + v1 * h01 + v2 * h02 + v3 * h03), axis=1), mask=mask_e)
    tl.store(gq_ptr + offs_e * 4 + 1, tl.sum(g * (v0 * h01 + v1 * h11 + v2 * h12 + v3 * h13), axis=1), mask=mask_e)
    tl.store(gq_ptr + offs_e * 4 + 2, tl.sum(g * (v0 * h02 + v1 * h12 + v2 * h22 + v3 * h23), axis=1), mask=mask_e)
    tl.store(gq_ptr + offs_e * 4 + 3, tl.sum(g * (v0 * h03 + v1 * h13 + v2 * h23 + v3 * h33), axis=1), mask=mask_e)


@triton.jit
def _wm_bwd2_chunk_k(
    g_ptr,
    q_ptr,
    h_ptr,
    exp_ptr,
    gg_ptr,
    gq_ptr,
    n_edge,
    M: tl.constexpr,
    MAXP: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    offs_e = (tl.program_id(0) * BLOCK_E + tl.arange(0, BLOCK_E)).to(tl.int64)
    mask_e = offs_e < n_edge
    q0 = tl.load(q_ptr + offs_e * 4 + 0, mask=mask_e, other=0.0)[:, None]
    q1 = tl.load(q_ptr + offs_e * 4 + 1, mask=mask_e, other=0.0)[:, None]
    q2 = tl.load(q_ptr + offs_e * 4 + 2, mask=mask_e, other=0.0)[:, None]
    q3 = tl.load(q_ptr + offs_e * 4 + 3, mask=mask_e, other=0.0)[:, None]
    v0 = tl.load(h_ptr + offs_e * 4 + 0, mask=mask_e, other=0.0)[:, None]
    v1 = tl.load(h_ptr + offs_e * 4 + 1, mask=mask_e, other=0.0)[:, None]
    v2 = tl.load(h_ptr + offs_e * 4 + 2, mask=mask_e, other=0.0)[:, None]
    v3 = tl.load(h_ptr + offs_e * 4 + 3, mask=mask_e, other=0.0)[:, None]

    acc0 = tl.zeros((BLOCK_E,), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_E,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_E,), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_E,), dtype=tl.float32)

    one = tl.full((BLOCK_E, BLOCK_M), 1.0, dtype=tl.float32)
    zero = tl.zeros((BLOCK_E, BLOCK_M), dtype=tl.float32)

    for m0 in tl.static_range(0, M, BLOCK_M):
        offs_m = m0 + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        mask = mask_e[:, None] & mask_m[None, :]
        e0 = tl.load(exp_ptr + offs_m * 4 + 0, mask=mask_m, other=0)[None, :]
        e1 = tl.load(exp_ptr + offs_m * 4 + 1, mask=mask_m, other=0)[None, :]
        e2 = tl.load(exp_ptr + offs_m * 4 + 2, mask=mask_m, other=0)[None, :]
        e3 = tl.load(exp_ptr + offs_m * 4 + 3, mask=mask_m, other=0)[None, :]

        a = tl.where(e0 == 0, one, zero)
        b = tl.where(e1 == 0, one, zero)
        c = tl.where(e2 == 0, one, zero)
        d = tl.where(e3 == 0, one, zero)
        am1 = zero
        bm1 = zero
        cm1 = zero
        dm1 = zero
        am2 = zero
        bm2 = zero
        cm2 = zero
        dm2 = zero
        pa = one
        pb = one
        pc = one
        pd = one
        pa_prev = zero
        pb_prev = zero
        pc_prev = zero
        pd_prev = zero
        for power in tl.static_range(1, MAXP + 1):
            pa_prev2 = pa_prev
            pb_prev2 = pb_prev
            pc_prev2 = pc_prev
            pd_prev2 = pd_prev
            pa_prev = pa
            pb_prev = pb
            pc_prev = pc
            pd_prev = pd
            pa *= q0
            pb *= q1
            pc *= q2
            pd *= q3
            a = tl.where(e0 == power, pa, a)
            b = tl.where(e1 == power, pb, b)
            c = tl.where(e2 == power, pc, c)
            d = tl.where(e3 == power, pd, d)
            am1 = tl.where(e0 == power, pa_prev, am1)
            bm1 = tl.where(e1 == power, pb_prev, bm1)
            cm1 = tl.where(e2 == power, pc_prev, cm1)
            dm1 = tl.where(e3 == power, pd_prev, dm1)
            am2 = tl.where(e0 == power, pa_prev2, am2)
            bm2 = tl.where(e1 == power, pb_prev2, bm2)
            cm2 = tl.where(e2 == power, pc_prev2, cm2)
            dm2 = tl.where(e3 == power, pd_prev2, dm2)

        ef0 = e0.to(tl.float32)
        ef1 = e1.to(tl.float32)
        ef2 = e2.to(tl.float32)
        ef3 = e3.to(tl.float32)
        cd = c * d
        ab = a * b
        bc_d = b * cd
        ac_d = a * cd
        ab_d = ab * d
        ab_c = ab * c
        g_offsets = offs_e[:, None] * M + offs_m[None, :]
        g = tl.load(g_ptr + g_offsets, mask=mask, other=0.0)
        tl.store(
            gg_ptr + g_offsets,
            v0 * (ef0 * am1 * bc_d) + v1 * (ef1 * bm1 * ac_d) + v2 * (ef2 * cm1 * ab_d) + v3 * (ef3 * dm1 * ab_c),
            mask=mask,
        )

        h01 = ef0 * ef1 * am1 * bm1 * cd
        h02 = ef0 * ef2 * am1 * cm1 * (b * d)
        h03 = ef0 * ef3 * am1 * dm1 * (b * c)
        acc0 += tl.sum(g * (v0 * (ef0 * (ef0 - 1.0) * am2 * bc_d) + v1 * h01 + v2 * h02 + v3 * h03), axis=1)

        h12 = ef1 * ef2 * bm1 * cm1 * (a * d)
        h13 = ef1 * ef3 * bm1 * dm1 * (a * c)
        acc1 += tl.sum(g * (v0 * h01 + v1 * (ef1 * (ef1 - 1.0) * bm2 * ac_d) + v2 * h12 + v3 * h13), axis=1)

        h23 = ef2 * ef3 * cm1 * dm1 * ab
        acc2 += tl.sum(g * (v0 * h02 + v1 * h12 + v2 * (ef2 * (ef2 - 1.0) * cm2 * ab_d) + v3 * h23), axis=1)
        acc3 += tl.sum(g * (v0 * h03 + v1 * h13 + v2 * h23 + v3 * (ef3 * (ef3 - 1.0) * dm2 * ab_c)), axis=1)

    tl.store(gq_ptr + offs_e * 4 + 0, acc0, mask=mask_e)
    tl.store(gq_ptr + offs_e * 4 + 1, acc1, mask=mask_e)
    tl.store(gq_ptr + offs_e * 4 + 2, acc2, mask=mask_e)
    tl.store(gq_ptr + offs_e * 4 + 3, acc3, mask=mask_e)


_WIGNER_LIBS: list[object] = []


def register_wigner_ops() -> bool:
    """Register fast MUSA PrivateUse1 overrides for ``sezm_triton::wigner_monomials*``."""
    if _WIGNER_LIBS:
        return True
    try:
        import deepmd.pt_expt.kernels.triton.sezm.wigner_monomials as wm_mod
    except Exception:
        return False

    orig_fwd = wm_mod._forward_impl
    orig_bwd2 = wm_mod._backward2_impl if hasattr(wm_mod, "_backward2_impl") else None

    def _fast_fwd(q: torch.Tensor, exponents: list[int], max_power: int) -> torch.Tensor:
        m = len(exponents) // 4
        if q.device.type != "musa" or q.dtype is not torch.float32 or m == 0 or m > 128:
            return orig_fwd(q, exponents, max_power)
        qc = q.contiguous()
        n_edge = qc.shape[0]
        out = torch.empty((n_edge, m), device=qc.device, dtype=torch.float32)
        if n_edge == 0:
            return out
        exp_t = _get_exp_tensor(exponents, qc.device, cache=(type(qc) is torch.Tensor))
        bm = max(16, triton.next_power_of_2(m))
        be = 8
        _wm_fwd_2d_k[(triton.cdiv(n_edge, be),)](
            qc, exp_t, out, n_edge, M=m, MAXP=int(max_power), BLOCK_E=be, BLOCK_M=bm, num_warps=8,
        )
        return out

    def _fast_bwd2(
        grad_out: torch.Tensor,
        q: torch.Tensor,
        h: torch.Tensor,
        exponents: list[int],
        max_power: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m = len(exponents) // 4
        if q.device.type != "musa" or q.dtype is not torch.float32 or m == 0 or m > 128:
            if orig_bwd2 is not None:
                return orig_bwd2(grad_out, q, h, exponents, max_power)
            raise RuntimeError("wigner_monomials_bwd2 fallback is unavailable in this DeepMD version")
        gc = grad_out.contiguous()
        qc = q.contiguous()
        hc = h.contiguous()
        n_edge = qc.shape[0]
        gg = torch.empty_like(gc)
        gq = torch.empty_like(qc)
        if n_edge == 0:
            return gg, gq
        exp_t = _get_exp_tensor(exponents, qc.device, cache=(type(qc) is torch.Tensor))
        if m > 32:
            be = 8
            _wm_bwd2_chunk_k[(triton.cdiv(n_edge, be),)](
                gc, qc, hc, exp_t, gg, gq, n_edge, M=m, MAXP=int(max_power), BLOCK_E=be, BLOCK_M=32, num_warps=8,
            )
        else:
            bm = max(16, triton.next_power_of_2(m))
            be = 4
            _wm_bwd2_noatom_k[(triton.cdiv(n_edge, be),)](
                gc, qc, hc, exp_t, gg, gq, n_edge, M=m, MAXP=int(max_power), BLOCK_E=be, BLOCK_M=bm, num_warps=4,
            )
        return gg, gq

    lib = torch.library.Library("sezm_triton", "IMPL", "PrivateUse1")
    lib.impl("wigner_monomials", _fast_fwd, "PrivateUse1")
    lib.impl("wigner_monomials_bwd2", _fast_bwd2, "PrivateUse1")
    _WIGNER_LIBS.append(lib)
    return True


def reset_for_tests() -> None:
    """Clear cached exponent tensors between tests."""
    _EXP_CACHE.clear()
