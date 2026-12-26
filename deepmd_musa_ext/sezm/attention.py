# SPDX-License-Identifier: LGPL-3.0-or-later
"""PrivateUse1 implementations for ``dpa4_flash_atten_*`` and ``dpa4_segment_softmax_*``."""
from __future__ import annotations

import torch

from . import _abi

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


if _HAS_TRITON:
    @triton.jit
    def _fbwd_l_helper(
        l: tl.constexpr, n_j: tl.constexpr, base: tl.constexpr,
        m_off: tl.constexpr, p_off: tl.constexpr, xm_idx: tl.constexpr, xp_idx: tl.constexpr,
        e, me, c, node, a, gp_ptr, xl_ptr, runs_ptr, resc_ptr, gxl_ptr, gruns_ptr, ga_acc,
        CF: tl.constexpr, ROW_W: tl.constexpr, OUT_W: tl.constexpr, NW: tl.constexpr, BLOCK_E: tl.constexpr,
    ):
        x0 = tl.load(xl_ptr + e[:, None] * ROW_W + l * CF + c[None, :], mask=me[:, None], other=0.0)
        xm = tl.load(xl_ptr + e[:, None] * ROW_W + xm_idx * CF + c[None, :], mask=me[:, None], other=0.0)
        xp = tl.load(xl_ptr + e[:, None] * ROW_W + xp_idx * CF + c[None, :], mask=me[:, None], other=0.0)
        gx0 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
        gxm = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
        gxp = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
        for j in tl.static_range(n_j):
            col = base + j
            gpv = tl.load(gp_ptr + node[:, None] * OUT_W + col * CF + c[None, :], mask=me[:, None], other=0.0) * tl.load(resc_ptr + col)
            w0 = tl.load(runs_ptr + e * NW + col, mask=me, other=0.0)
            wm = tl.load(runs_ptr + e * NW + m_off + j, mask=me, other=0.0)
            wp = tl.load(runs_ptr + e * NW + p_off + j, mask=me, other=0.0)
            gx0 += w0[:, None] * gpv
            gxm += wm[:, None] * gpv
            gxp += wp[:, None] * gpv
            tl.store(gruns_ptr + e * NW + col, tl.sum(gpv * x0, axis=1) * a, mask=me)
            tl.store(gruns_ptr + e * NW + m_off + j, tl.sum(gpv * xm, axis=1) * a, mask=me)
            tl.store(gruns_ptr + e * NW + p_off + j, tl.sum(gpv * xp, axis=1) * a, mask=me)
            ga_acc += tl.sum((w0[:, None] * x0 + wm[:, None] * xm + wp[:, None] * xp) * gpv, axis=1)
        tl.store(gxl_ptr + e[:, None] * ROW_W + l * CF + c[None, :], gx0 * a[:, None], mask=me[:, None])
        tl.store(gxl_ptr + e[:, None] * ROW_W + xm_idx * CF + c[None, :], gxm * a[:, None], mask=me[:, None])
        tl.store(gxl_ptr + e[:, None] * ROW_W + xp_idx * CF + c[None, :], gxp * a[:, None], mask=me[:, None])
        return ga_acc

    @triton.jit
    def _fbwd_gen_k(
        gp_ptr, xl_ptr, runs_ptr, resc_ptr, alpha_ptr, dst_ptr,
        gxl_ptr, gruns_ptr, galpha_ptr, n_edge,
        L: tl.constexpr, CF: tl.constexpr, BLOCK_E: tl.constexpr,
    ):
        DIM: tl.constexpr = (L + 1) * (L + 1)
        ROW_W: tl.constexpr = (3 * L + 1) * CF
        OUT_W: tl.constexpr = DIM * CF
        NW: tl.constexpr = 3 * DIM - 2
        pid = tl.program_id(0)
        e = pid * BLOCK_E + tl.arange(0, BLOCK_E)
        me = e < n_edge
        c = tl.arange(0, CF)
        node = tl.load(dst_ptr + e, mask=me, other=0)
        a = tl.load(alpha_ptr + e, mask=me, other=0.0)
        r0 = tl.load(runs_ptr + e * NW + 0, mask=me, other=0.0)
        gp0 = tl.load(gp_ptr + node[:, None] * OUT_W + c[None, :], mask=me[:, None], other=0.0) * tl.load(resc_ptr + 0)
        x0 = tl.load(xl_ptr + e[:, None] * ROW_W + c[None, :], mask=me[:, None], other=0.0)
        tl.store(gxl_ptr + e[:, None] * ROW_W + c[None, :], (r0[:, None] * gp0) * a[:, None], mask=me[:, None])
        tl.store(gruns_ptr + e * NW + 0, tl.sum(gp0 * x0, axis=1) * a, mask=me)
        ga_acc = tl.sum((r0[:, None] * x0) * gp0, axis=1)
        ga_acc = _fbwd_l_helper(1, 3, 1, DIM, 2 * DIM - 1, L + 1, 2 * L + 1, e, me, c, node, a, gp_ptr, xl_ptr, runs_ptr, resc_ptr, gxl_ptr, gruns_ptr, ga_acc, CF, ROW_W, OUT_W, NW, BLOCK_E)
        ga_acc = _fbwd_l_helper(2, 5, 4, DIM + 3, 2 * DIM + 2, L + 2, 2 * L + 2, e, me, c, node, a, gp_ptr, xl_ptr, runs_ptr, resc_ptr, gxl_ptr, gruns_ptr, ga_acc, CF, ROW_W, OUT_W, NW, BLOCK_E)
        if L == 3:
            ga_acc = _fbwd_l_helper(3, 7, 9, DIM + 8, 2 * DIM + 7, L + 3, 2 * L + 3, e, me, c, node, a, gp_ptr, xl_ptr, runs_ptr, resc_ptr, gxl_ptr, gruns_ptr, ga_acc, CF, ROW_W, OUT_W, NW, BLOCK_E)
        tl.store(galpha_ptr + e, ga_acc, mask=me)

    @triton.jit
    def _f2_edge_l_helper(
        l: tl.constexpr, n_j: tl.constexpr, base: tl.constexpr,
        m_off: tl.constexpr, p_off: tl.constexpr, xm_idx: tl.constexpr, xp_idx: tl.constexpr,
        e, me, c, node, a, ha, gp_ptr, xl_ptr, hx_ptr, runs_ptr, hruns_ptr, resc_ptr,
        dx_ptr, dr_ptr, da_acc, CF: tl.constexpr, ROW_W: tl.constexpr, OUT_W: tl.constexpr, NW: tl.constexpr, BLOCK_E: tl.constexpr,
    ):
        x0 = tl.load(xl_ptr + e[:, None] * ROW_W + l * CF + c[None, :], mask=me[:, None], other=0.0)
        hx0 = tl.load(hx_ptr + e[:, None] * ROW_W + l * CF + c[None, :], mask=me[:, None], other=0.0)
        xm = tl.load(xl_ptr + e[:, None] * ROW_W + xm_idx * CF + c[None, :], mask=me[:, None], other=0.0)
        hxm = tl.load(hx_ptr + e[:, None] * ROW_W + xm_idx * CF + c[None, :], mask=me[:, None], other=0.0)
        xp = tl.load(xl_ptr + e[:, None] * ROW_W + xp_idx * CF + c[None, :], mask=me[:, None], other=0.0)
        hxp = tl.load(hx_ptr + e[:, None] * ROW_W + xp_idx * CF + c[None, :], mask=me[:, None], other=0.0)
        dx0 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
        dxm = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
        dxp = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
        k0 = ha[:, None] * x0 + a[:, None] * hx0
        km = ha[:, None] * xm + a[:, None] * hxm
        kp = ha[:, None] * xp + a[:, None] * hxp
        for j in tl.static_range(n_j):
            col = base + j
            gpr = tl.load(gp_ptr + node[:, None] * OUT_W + col * CF + c[None, :], mask=me[:, None], other=0.0) * tl.load(resc_ptr + col)
            r0 = tl.load(runs_ptr + e * NW + col, mask=me, other=0.0)
            hr0 = tl.load(hruns_ptr + e * NW + col, mask=me, other=0.0)
            rm = tl.load(runs_ptr + e * NW + m_off + j, mask=me, other=0.0)
            hrm = tl.load(hruns_ptr + e * NW + m_off + j, mask=me, other=0.0)
            rp = tl.load(runs_ptr + e * NW + p_off + j, mask=me, other=0.0)
            hrp = tl.load(hruns_ptr + e * NW + p_off + j, mask=me, other=0.0)
            dx0 += gpr * (r0 * ha + hr0 * a)[:, None]
            dxm += gpr * (rm * ha + hrm * a)[:, None]
            dxp += gpr * (rp * ha + hrp * a)[:, None]
            tl.store(dr_ptr + e * NW + col, tl.sum(gpr * k0, axis=1), mask=me)
            tl.store(dr_ptr + e * NW + m_off + j, tl.sum(gpr * km, axis=1), mask=me)
            tl.store(dr_ptr + e * NW + p_off + j, tl.sum(gpr * kp, axis=1), mask=me)
            dav = (
                r0[:, None] * hx0 + hr0[:, None] * x0
                + rm[:, None] * hxm + hrm[:, None] * xm
                + rp[:, None] * hxp + hrp[:, None] * xp
            )
            da_acc += tl.sum(gpr * dav, axis=1)
        tl.store(dx_ptr + e[:, None] * ROW_W + l * CF + c[None, :], dx0, mask=me[:, None])
        tl.store(dx_ptr + e[:, None] * ROW_W + xm_idx * CF + c[None, :], dxm, mask=me[:, None])
        tl.store(dx_ptr + e[:, None] * ROW_W + xp_idx * CF + c[None, :], dxp, mask=me[:, None])
        return da_acc

    @triton.jit
    def _f2_edge_gen_k(
        gp_ptr, xl_ptr, hx_ptr, runs_ptr, hruns_ptr, resc_ptr, alpha_ptr, ha_ptr, dst_ptr,
        dx_ptr, dr_ptr, da_ptr, n_edge, L: tl.constexpr, CF: tl.constexpr, BLOCK_E: tl.constexpr,
    ):
        DIM: tl.constexpr = (L + 1) * (L + 1)
        ROW_W: tl.constexpr = (3 * L + 1) * CF
        OUT_W: tl.constexpr = DIM * CF
        NW: tl.constexpr = 3 * DIM - 2
        pid = tl.program_id(0)
        e = pid * BLOCK_E + tl.arange(0, BLOCK_E)
        me = e < n_edge
        c = tl.arange(0, CF)
        node = tl.load(dst_ptr + e, mask=me, other=0)
        a = tl.load(alpha_ptr + e, mask=me, other=0.0)
        ha = tl.load(ha_ptr + e, mask=me, other=0.0)
        r0 = tl.load(runs_ptr + e * NW + 0, mask=me, other=0.0)
        hr0 = tl.load(hruns_ptr + e * NW + 0, mask=me, other=0.0)
        gp0 = tl.load(gp_ptr + node[:, None] * OUT_W + c[None, :], mask=me[:, None], other=0.0) * tl.load(resc_ptr + 0)
        x0 = tl.load(xl_ptr + e[:, None] * ROW_W + c[None, :], mask=me[:, None], other=0.0)
        hx0 = tl.load(hx_ptr + e[:, None] * ROW_W + c[None, :], mask=me[:, None], other=0.0)
        tl.store(dx_ptr + e[:, None] * ROW_W + c[None, :], gp0 * (r0 * ha + hr0 * a)[:, None], mask=me[:, None])
        tl.store(dr_ptr + e * NW + 0, tl.sum(gp0 * (ha[:, None] * x0 + a[:, None] * hx0), axis=1), mask=me)
        da_acc = tl.sum(gp0 * (r0[:, None] * hx0 + hr0[:, None] * x0), axis=1)
        da_acc = _f2_edge_l_helper(1, 3, 1, DIM, 2 * DIM - 1, L + 1, 2 * L + 1, e, me, c, node, a, ha, gp_ptr, xl_ptr, hx_ptr, runs_ptr, hruns_ptr, resc_ptr, dx_ptr, dr_ptr, da_acc, CF, ROW_W, OUT_W, NW, BLOCK_E)
        da_acc = _f2_edge_l_helper(2, 5, 4, DIM + 3, 2 * DIM + 2, L + 2, 2 * L + 2, e, me, c, node, a, ha, gp_ptr, xl_ptr, hx_ptr, runs_ptr, hruns_ptr, resc_ptr, dx_ptr, dr_ptr, da_acc, CF, ROW_W, OUT_W, NW, BLOCK_E)
        if L == 3:
            da_acc = _f2_edge_l_helper(3, 7, 9, DIM + 8, 2 * DIM + 7, L + 3, 2 * L + 3, e, me, c, node, a, ha, gp_ptr, xl_ptr, hx_ptr, runs_ptr, hruns_ptr, resc_ptr, dx_ptr, dr_ptr, da_acc, CF, ROW_W, OUT_W, NW, BLOCK_E)
        tl.store(da_ptr + e, da_acc, mask=me)

    @triton.jit
    def _flash_bwd_l_helper(
        l: tl.constexpr, n_j: tl.constexpr, base: tl.constexpr,
        m_off: tl.constexpr, p_off: tl.constexpr, xm_idx: tl.constexpr, xp_idx: tl.constexpr,
        e, me, c, node, a, gp_ptr, xl_ptr, runs_ptr, resc_ptr, gxl_ptr, gruns_ptr, ga_acc,
        BLOCK_E: tl.constexpr,
    ):
        x0 = tl.load(xl_ptr + e[:, None] * 320 + l * 32 + c[None, :], mask=me[:, None], other=0.0)
        xm = tl.load(xl_ptr + e[:, None] * 320 + xm_idx * 32 + c[None, :], mask=me[:, None], other=0.0)
        xp = tl.load(xl_ptr + e[:, None] * 320 + xp_idx * 32 + c[None, :], mask=me[:, None], other=0.0)
        gx0 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
        gxm = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
        gxp = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
        for j in tl.static_range(n_j):
            col = base + j
            gpv = tl.load(gp_ptr + node[:, None] * 512 + col * 32 + c[None, :], mask=me[:, None], other=0.0) * tl.load(resc_ptr + col)
            w0 = tl.load(runs_ptr + e * 46 + col, mask=me, other=0.0)
            wm = tl.load(runs_ptr + e * 46 + m_off + j, mask=me, other=0.0)
            wp = tl.load(runs_ptr + e * 46 + p_off + j, mask=me, other=0.0)
            gx0 += w0[:, None] * gpv
            gxm += wm[:, None] * gpv
            gxp += wp[:, None] * gpv
            tl.store(gruns_ptr + e * 46 + col, tl.sum(gpv * x0, axis=1) * a, mask=me)
            tl.store(gruns_ptr + e * 46 + m_off + j, tl.sum(gpv * xm, axis=1) * a, mask=me)
            tl.store(gruns_ptr + e * 46 + p_off + j, tl.sum(gpv * xp, axis=1) * a, mask=me)
            ga_acc += tl.sum((w0[:, None] * x0 + wm[:, None] * xm + wp[:, None] * xp) * gpv, axis=1)
        tl.store(gxl_ptr + e[:, None] * 320 + l * 32 + c[None, :], gx0 * a[:, None], mask=me[:, None])
        tl.store(gxl_ptr + e[:, None] * 320 + xm_idx * 32 + c[None, :], gxm * a[:, None], mask=me[:, None])
        tl.store(gxl_ptr + e[:, None] * 320 + xp_idx * 32 + c[None, :], gxp * a[:, None], mask=me[:, None])
        return ga_acc

    @triton.jit
    def _flash_bwd_l3_k(
        gp_ptr, xl_ptr, runs_ptr, resc_ptr, alpha_ptr, dst_ptr,
        gxl_ptr, gruns_ptr, galpha_ptr,
        n_edge, BLOCK_E: tl.constexpr,
    ):
        pid = tl.program_id(0)
        e = pid * BLOCK_E + tl.arange(0, BLOCK_E)
        me = e < n_edge
        c = tl.arange(0, 32)
        node = tl.load(dst_ptr + e, mask=me, other=0)
        a = tl.load(alpha_ptr + e, mask=me, other=0.0)

        r0 = tl.load(runs_ptr + e * 46 + 0, mask=me, other=0.0)
        gp0 = tl.load(gp_ptr + node[:, None] * 512 + 0 * 32 + c[None, :], mask=me[:, None], other=0.0) * tl.load(resc_ptr + 0)
        x0 = tl.load(xl_ptr + e[:, None] * 320 + 0 * 32 + c[None, :], mask=me[:, None], other=0.0)
        tl.store(gxl_ptr + e[:, None] * 320 + 0 * 32 + c[None, :], (r0[:, None] * gp0) * a[:, None], mask=me[:, None])
        tl.store(gruns_ptr + e * 46 + 0, tl.sum(gp0 * x0, axis=1) * a, mask=me)
        ga_acc = tl.sum((r0[:, None] * x0) * gp0, axis=1)

        ga_acc = _flash_bwd_l_helper(1, 3, 1, 16, 31, 4, 7, e, me, c, node, a, gp_ptr, xl_ptr, runs_ptr, resc_ptr, gxl_ptr, gruns_ptr, ga_acc, BLOCK_E)
        ga_acc = _flash_bwd_l_helper(2, 5, 4, 19, 34, 5, 8, e, me, c, node, a, gp_ptr, xl_ptr, runs_ptr, resc_ptr, gxl_ptr, gruns_ptr, ga_acc, BLOCK_E)
        ga_acc = _flash_bwd_l_helper(3, 7, 9, 24, 39, 6, 9, e, me, c, node, a, gp_ptr, xl_ptr, runs_ptr, resc_ptr, gxl_ptr, gruns_ptr, ga_acc, BLOCK_E)
        tl.store(galpha_ptr + e, ga_acc, mask=me)

    @triton.jit
    def _flash_2nd_edge_l_helper(
        l: tl.constexpr, n_j: tl.constexpr, base: tl.constexpr,
        m_off: tl.constexpr, p_off: tl.constexpr, xm_idx: tl.constexpr, xp_idx: tl.constexpr,
        e, me, c, node, a, ha, gp_ptr, xl_ptr, hx_ptr, runs_ptr, hruns_ptr, resc_ptr,
        dx_ptr, dr_ptr, da_acc, BLOCK_E: tl.constexpr,
    ):
        x0 = tl.load(xl_ptr + e[:, None] * 320 + l * 32 + c[None, :], mask=me[:, None], other=0.0)
        hx0 = tl.load(hx_ptr + e[:, None] * 320 + l * 32 + c[None, :], mask=me[:, None], other=0.0)
        xm = tl.load(xl_ptr + e[:, None] * 320 + xm_idx * 32 + c[None, :], mask=me[:, None], other=0.0)
        hxm = tl.load(hx_ptr + e[:, None] * 320 + xm_idx * 32 + c[None, :], mask=me[:, None], other=0.0)
        xp = tl.load(xl_ptr + e[:, None] * 320 + xp_idx * 32 + c[None, :], mask=me[:, None], other=0.0)
        hxp = tl.load(hx_ptr + e[:, None] * 320 + xp_idx * 32 + c[None, :], mask=me[:, None], other=0.0)
        dx0 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
        dxm = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
        dxp = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
        k0 = ha[:, None] * x0 + a[:, None] * hx0
        km = ha[:, None] * xm + a[:, None] * hxm
        kp = ha[:, None] * xp + a[:, None] * hxp
        for j in tl.static_range(n_j):
            col = base + j
            gpr = tl.load(gp_ptr + node[:, None] * 512 + col * 32 + c[None, :], mask=me[:, None], other=0.0) * tl.load(resc_ptr + col)
            r0 = tl.load(runs_ptr + e * 46 + col, mask=me, other=0.0)
            hr0 = tl.load(hruns_ptr + e * 46 + col, mask=me, other=0.0)
            rm = tl.load(runs_ptr + e * 46 + m_off + j, mask=me, other=0.0)
            hrm = tl.load(hruns_ptr + e * 46 + m_off + j, mask=me, other=0.0)
            rp = tl.load(runs_ptr + e * 46 + p_off + j, mask=me, other=0.0)
            hrp = tl.load(hruns_ptr + e * 46 + p_off + j, mask=me, other=0.0)
            dx0 += gpr * (r0 * ha + hr0 * a)[:, None]
            dxm += gpr * (rm * ha + hrm * a)[:, None]
            dxp += gpr * (rp * ha + hrp * a)[:, None]
            tl.store(dr_ptr + e * 46 + col, tl.sum(gpr * k0, axis=1), mask=me)
            tl.store(dr_ptr + e * 46 + m_off + j, tl.sum(gpr * km, axis=1), mask=me)
            tl.store(dr_ptr + e * 46 + p_off + j, tl.sum(gpr * kp, axis=1), mask=me)
            dav = (
                r0[:, None] * hx0 + hr0[:, None] * x0
                + rm[:, None] * hxm + hrm[:, None] * xm
                + rp[:, None] * hxp + hrp[:, None] * xp
            )
            da_acc += tl.sum(gpr * dav, axis=1)
        tl.store(dx_ptr + e[:, None] * 320 + l * 32 + c[None, :], dx0, mask=me[:, None])
        tl.store(dx_ptr + e[:, None] * 320 + xm_idx * 32 + c[None, :], dxm, mask=me[:, None])
        tl.store(dx_ptr + e[:, None] * 320 + xp_idx * 32 + c[None, :], dxp, mask=me[:, None])
        return da_acc

    @triton.jit
    def _flash_2nd_edge_l3_k(
        gp_ptr, xl_ptr, hx_ptr, runs_ptr, hruns_ptr, resc_ptr, alpha_ptr, ha_ptr, dst_ptr,
        dx_ptr, dr_ptr, da_ptr, n_edge, BLOCK_E: tl.constexpr,
    ):
        pid = tl.program_id(0)
        e = pid * BLOCK_E + tl.arange(0, BLOCK_E)
        me = e < n_edge
        c = tl.arange(0, 32)
        node = tl.load(dst_ptr + e, mask=me, other=0)
        a = tl.load(alpha_ptr + e, mask=me, other=0.0)
        ha = tl.load(ha_ptr + e, mask=me, other=0.0)

        r0 = tl.load(runs_ptr + e * 46 + 0, mask=me, other=0.0)
        hr0 = tl.load(hruns_ptr + e * 46 + 0, mask=me, other=0.0)
        gp0 = tl.load(gp_ptr + node[:, None] * 512 + 0 * 32 + c[None, :], mask=me[:, None], other=0.0) * tl.load(resc_ptr + 0)
        x0 = tl.load(xl_ptr + e[:, None] * 320 + 0 * 32 + c[None, :], mask=me[:, None], other=0.0)
        hx0 = tl.load(hx_ptr + e[:, None] * 320 + 0 * 32 + c[None, :], mask=me[:, None], other=0.0)
        tl.store(dx_ptr + e[:, None] * 320 + 0 * 32 + c[None, :], gp0 * (r0 * ha + hr0 * a)[:, None], mask=me[:, None])
        tl.store(dr_ptr + e * 46 + 0, tl.sum(gp0 * (ha[:, None] * x0 + a[:, None] * hx0), axis=1), mask=me)
        da_acc = tl.sum(gp0 * (r0[:, None] * hx0 + hr0[:, None] * x0), axis=1)

        da_acc = _flash_2nd_edge_l_helper(1, 3, 1, 16, 31, 4, 7, e, me, c, node, a, ha, gp_ptr, xl_ptr, hx_ptr, runs_ptr, hruns_ptr, resc_ptr, dx_ptr, dr_ptr, da_acc, BLOCK_E)
        da_acc = _flash_2nd_edge_l_helper(2, 5, 4, 19, 34, 5, 8, e, me, c, node, a, ha, gp_ptr, xl_ptr, hx_ptr, runs_ptr, hruns_ptr, resc_ptr, dx_ptr, dr_ptr, da_acc, BLOCK_E)
        da_acc = _flash_2nd_edge_l_helper(3, 7, 9, 24, 39, 6, 9, e, me, c, node, a, ha, gp_ptr, xl_ptr, hx_ptr, runs_ptr, hruns_ptr, resc_ptr, dx_ptr, dr_ptr, da_acc, BLOCK_E)
        tl.store(da_ptr + e, da_acc, mask=me)

    @triton.jit
    def _gather_node_body_l(
        l: tl.constexpr, n_j: tl.constexpr, base: tl.constexpr,
        m_off: tl.constexpr, p_off: tl.constexpr, xm_idx: tl.constexpr, xp_idx: tl.constexpr,
        CF: tl.constexpr, n, start, end, c,
        xl_ptr, hx_ptr, runs_ptr, hruns_ptr, resc_ptr, alpha_ptr, ha_ptr,
        order_ptr, dgp_ptr, BLOCK_K: tl.constexpr,
    ):
        j_offs = tl.arange(0, 8)
        j_mask = j_offs < n_j
        acc = tl.zeros((8, CF), dtype=tl.float32)
        for k in range(start, end, BLOCK_K):
            idx = k + tl.arange(0, BLOCK_K)
            mk = idx < end
            e = tl.load(order_ptr + idx, mask=mk, other=0)
            a = tl.load(alpha_ptr + e, mask=mk, other=0.0)
            ha = tl.load(ha_ptr + e, mask=mk, other=0.0)
            x0 = tl.load(xl_ptr + e[:, None] * (10 * CF) + l * CF + c[None, :], mask=mk[:, None], other=0.0)
            hx0 = tl.load(hx_ptr + e[:, None] * (10 * CF) + l * CF + c[None, :], mask=mk[:, None], other=0.0)
            xm = tl.load(xl_ptr + e[:, None] * (10 * CF) + xm_idx * CF + c[None, :], mask=mk[:, None], other=0.0)
            hxm = tl.load(hx_ptr + e[:, None] * (10 * CF) + xm_idx * CF + c[None, :], mask=mk[:, None], other=0.0)
            xp = tl.load(xl_ptr + e[:, None] * (10 * CF) + xp_idx * CF + c[None, :], mask=mk[:, None], other=0.0)
            hxp = tl.load(hx_ptr + e[:, None] * (10 * CF) + xp_idx * CF + c[None, :], mask=mk[:, None], other=0.0)
            ax0 = a[:, None] * x0
            ahx0 = a[:, None] * hx0 + ha[:, None] * x0
            axm = a[:, None] * xm
            ahxm = a[:, None] * hxm + ha[:, None] * xm
            axp = a[:, None] * xp
            ahxp = a[:, None] * hxp + ha[:, None] * xp
            for j in tl.static_range(n_j):
                col = base + j
                r0 = tl.load(runs_ptr + e * 46 + col, mask=mk, other=0.0)[:, None]
                hr0 = tl.load(hruns_ptr + e * 46 + col, mask=mk, other=0.0)[:, None]
                rm = tl.load(runs_ptr + e * 46 + m_off + j, mask=mk, other=0.0)[:, None]
                hrm = tl.load(hruns_ptr + e * 46 + m_off + j, mask=mk, other=0.0)[:, None]
                rp = tl.load(runs_ptr + e * 46 + p_off + j, mask=mk, other=0.0)[:, None]
                hrp = tl.load(hruns_ptr + e * 46 + p_off + j, mask=mk, other=0.0)[:, None]
                vj = tl.sum(r0 * ahx0 + hr0 * ax0 + rm * ahxm + hrm * axm + rp * ahxp + hrp * axp, axis=0)
                acc = tl.where((j_offs == j)[:, None], acc + vj[None, :], acc)
        sc = tl.load(resc_ptr + base + j_offs, mask=j_mask, other=0.0)[:, None]
        tl.store(dgp_ptr + n * (16 * CF) + (base + j_offs[:, None]) * CF + c[None, :], acc * sc, mask=j_mask[:, None])

    @triton.jit
    def _flash_2nd_gather_node_1k(
        xl_ptr, hx_ptr, runs_ptr, hruns_ptr, resc_ptr, alpha_ptr, ha_ptr,
        order_ptr, rowptr_ptr, dgp_ptr,
        n_node, CF: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        n = tl.program_id(0)
        l_id = tl.program_id(1)
        if n >= n_node:
            return
        start = tl.load(rowptr_ptr + n)
        end = tl.load(rowptr_ptr + n + 1)
        c = tl.arange(0, CF)
        if l_id == 0:
            acc = tl.zeros((CF,), dtype=tl.float32)
            for k in range(start, end, BLOCK_K):
                idx = k + tl.arange(0, BLOCK_K)
                mk = idx < end
                e = tl.load(order_ptr + idx, mask=mk, other=0)
                a = tl.load(alpha_ptr + e, mask=mk, other=0.0)
                ha = tl.load(ha_ptr + e, mask=mk, other=0.0)
                x0 = tl.load(xl_ptr + e[:, None] * (10 * CF) + c[None, :], mask=mk[:, None], other=0.0)
                hx0 = tl.load(hx_ptr + e[:, None] * (10 * CF) + c[None, :], mask=mk[:, None], other=0.0)
                r0 = tl.load(runs_ptr + e * 46 + 0, mask=mk, other=0.0)[:, None]
                hr0 = tl.load(hruns_ptr + e * 46 + 0, mask=mk, other=0.0)[:, None]
                acc += tl.sum(r0 * (a[:, None] * hx0 + ha[:, None] * x0) + hr0 * (a[:, None] * x0), axis=0)
            tl.store(dgp_ptr + n * (16 * CF) + c, acc * tl.load(resc_ptr + 0))
        elif l_id == 1:
            _gather_node_body_l(1, 3, 1, 16, 31, 4, 7, CF, n, start, end, c, xl_ptr, hx_ptr, runs_ptr, hruns_ptr, resc_ptr, alpha_ptr, ha_ptr, order_ptr, dgp_ptr, BLOCK_K)
        elif l_id == 2:
            _gather_node_body_l(2, 5, 4, 19, 34, 5, 8, CF, n, start, end, c, xl_ptr, hx_ptr, runs_ptr, hruns_ptr, resc_ptr, alpha_ptr, ha_ptr, order_ptr, dgp_ptr, BLOCK_K)
        else:
            _gather_node_body_l(3, 7, 9, 24, 39, 6, 9, CF, n, start, end, c, xl_ptr, hx_ptr, runs_ptr, hruns_ptr, resc_ptr, alpha_ptr, ha_ptr, order_ptr, dgp_ptr, BLOCK_K)

    @triton.jit
    def _gather_edge_l_helper(
        l: tl.constexpr, n_j: tl.constexpr, base: tl.constexpr,
        m_off: tl.constexpr, p_off: tl.constexpr, xm_idx: tl.constexpr, xp_idx: tl.constexpr,
        e, me, c, a, ha, xl_ptr, hx_ptr, runs_ptr, hruns_ptr, eout_ptr,
    ):
        x0 = tl.load(xl_ptr + e[:, None] * 320 + l * 32 + c[None, :], mask=me[:, None], other=0.0)
        hx0 = tl.load(hx_ptr + e[:, None] * 320 + l * 32 + c[None, :], mask=me[:, None], other=0.0)
        xm = tl.load(xl_ptr + e[:, None] * 320 + xm_idx * 32 + c[None, :], mask=me[:, None], other=0.0)
        hxm = tl.load(hx_ptr + e[:, None] * 320 + xm_idx * 32 + c[None, :], mask=me[:, None], other=0.0)
        xp = tl.load(xl_ptr + e[:, None] * 320 + xp_idx * 32 + c[None, :], mask=me[:, None], other=0.0)
        hxp = tl.load(hx_ptr + e[:, None] * 320 + xp_idx * 32 + c[None, :], mask=me[:, None], other=0.0)
        c0 = a[:, None] * hx0 + ha[:, None] * x0
        ax0 = a[:, None] * x0
        cm = a[:, None] * hxm + ha[:, None] * xm
        axm = a[:, None] * xm
        cp = a[:, None] * hxp + ha[:, None] * xp
        axp = a[:, None] * xp
        for j in tl.static_range(n_j):
            col = base + j
            r0 = tl.load(runs_ptr + e * 46 + col, mask=me, other=0.0)[:, None]
            hr0 = tl.load(hruns_ptr + e * 46 + col, mask=me, other=0.0)[:, None]
            rm = tl.load(runs_ptr + e * 46 + m_off + j, mask=me, other=0.0)[:, None]
            hrm = tl.load(hruns_ptr + e * 46 + m_off + j, mask=me, other=0.0)[:, None]
            rp = tl.load(runs_ptr + e * 46 + p_off + j, mask=me, other=0.0)[:, None]
            hrp = tl.load(hruns_ptr + e * 46 + p_off + j, mask=me, other=0.0)[:, None]
            v = r0 * c0 + hr0 * ax0 + rm * cm + hrm * axm + rp * cp + hrp * axp
            tl.store(eout_ptr + e[:, None] * 512 + col * 32 + c[None, :], v, mask=me[:, None])

    @triton.jit
    def _flash_2nd_gather_edge_k(
        xl_ptr, hx_ptr, runs_ptr, hruns_ptr, alpha_ptr, ha_ptr,
        eout_ptr, n_edge, BLOCK_E: tl.constexpr,
    ):
        pid = tl.program_id(0)
        e = pid * BLOCK_E + tl.arange(0, BLOCK_E)
        me = e < n_edge
        c = tl.arange(0, 32)
        a = tl.load(alpha_ptr + e, mask=me, other=0.0)
        ha = tl.load(ha_ptr + e, mask=me, other=0.0)

        x0 = tl.load(xl_ptr + e[:, None] * 320 + 0 * 32 + c[None, :], mask=me[:, None], other=0.0)
        hx0 = tl.load(hx_ptr + e[:, None] * 320 + 0 * 32 + c[None, :], mask=me[:, None], other=0.0)
        r0 = tl.load(runs_ptr + e * 46 + 0, mask=me, other=0.0)[:, None]
        hr0 = tl.load(hruns_ptr + e * 46 + 0, mask=me, other=0.0)[:, None]
        v0 = r0 * (a[:, None] * hx0 + ha[:, None] * x0) + hr0 * (a[:, None] * x0)
        tl.store(eout_ptr + e[:, None] * 512 + 0 * 32 + c[None, :], v0, mask=me[:, None])

        _gather_edge_l_helper(1, 3, 1, 16, 31, 4, 7, e, me, c, a, ha, xl_ptr, hx_ptr, runs_ptr, hruns_ptr, eout_ptr)
        _gather_edge_l_helper(2, 5, 4, 19, 34, 5, 8, e, me, c, a, ha, xl_ptr, hx_ptr, runs_ptr, hruns_ptr, eout_ptr)
        _gather_edge_l_helper(3, 7, 9, 24, 39, 6, 9, e, me, c, a, ha, xl_ptr, hx_ptr, runs_ptr, hruns_ptr, eout_ptr)

    @triton.jit
    def _segsum_scale_node_k(
        eout_ptr, order_ptr, rowptr_ptr, resc_ptr, out_ptr,
        n_node, BLOCK_K: tl.constexpr,
    ):
        n = tl.program_id(0)
        d = tl.program_id(1)
        if n >= n_node:
            return
        start = tl.load(rowptr_ptr + n)
        end = tl.load(rowptr_ptr + n + 1)
        c = tl.arange(0, 32)
        acc = tl.zeros((32,), dtype=tl.float32)
        for k in range(start, end, BLOCK_K):
            idx = k + tl.arange(0, BLOCK_K)
            mk = idx < end
            e = tl.load(order_ptr + idx, mask=mk, other=0)
            vals = tl.load(eout_ptr + e[:, None] * 512 + d * 32 + c[None, :], mask=mk[:, None], other=0.0)
            acc += tl.sum(vals, axis=0)
        sc = tl.load(resc_ptr + d)
        tl.store(out_ptr + n * 512 + d * 32 + c, acc * sc)

SCHEMAS: dict[str, str] = {
    "dpa4_flash_atten_fwd": (
        "dpa4_flash_atten_fwd(Tensor x_local, Tensor wigner_dt, Tensor rescale, Tensor alpha, "
        "Tensor order, Tensor row_ptr, Tensor dst, int lmax, int n_head) -> Tensor"
    ),
    "dpa4_flash_atten_bwd": (
        "dpa4_flash_atten_bwd(Tensor grad_pre_gate, Tensor x_local, Tensor wigner_dt, Tensor rescale, Tensor alpha, "
        "Tensor order, Tensor row_ptr, Tensor dst, int lmax, int n_head) -> (Tensor, Tensor, Tensor)"
    ),
    "dpa4_flash_atten_bwd2": (
        "dpa4_flash_atten_bwd2(Tensor gp, Tensor x_local, Tensor? h_gxl, Tensor runs, Tensor? h_gruns, "
        "Tensor rescale, Tensor alpha, Tensor? h_galpha, Tensor order, Tensor row_ptr, Tensor dst, "
        "int lmax, int n_head) -> (Tensor, Tensor, Tensor, Tensor)"
    ),
    "dpa4_segment_softmax_fwd": (
        "dpa4_segment_softmax_fwd(Tensor logits, Tensor edge_env, Tensor null_logit, "
        "Tensor order, Tensor row_ptr, Tensor dst) -> (Tensor, Tensor)"
    ),
    "dpa4_segment_softmax_bwd": (
        "dpa4_segment_softmax_bwd(Tensor galpha, Tensor logits, Tensor edge_env, Tensor null_logit, "
        "Tensor alpha, Tensor alpha_null, Tensor order, Tensor row_ptr) -> (Tensor, Tensor, Tensor)"
    ),
    "dpa4_segment_softmax_bwd2": (
        "dpa4_segment_softmax_bwd2(Tensor? h_logit, Tensor? h_env, Tensor? h_null, "
        "Tensor galpha, Tensor alpha, Tensor alpha_null, Tensor edge_env, "
        "Tensor order, Tensor row_ptr) -> (Tensor, Tensor, Tensor, Tensor)"
    ),
}


def dpa4_flash_atten_fwd(x_local, runs, rescale, alpha, order, row_ptr, dst, lmax, n_head):
    h = _abi.libs()
    runs_c = runs.contiguous()
    resc_c = rescale.to(torch.float32).contiguous()
    alpha_c = alpha.to(torch.float32).contiguous()
    o_c = order.contiguous()
    rp_c = row_ptr.contiguous()
    _, F, _, Cf = x_local.shape
    N = rp_c.numel() - 1
    DIM = (lmax + 1) * (lmax + 1)
    out = torch.empty((N, DIM, F * Cf), device=x_local.device, dtype=torch.float32)
    rc = h["fa"].flash_fwd_f32_launch(
        lmax, x_local.data_ptr(), runs_c.data_ptr(), resc_c.data_ptr(), alpha_c.data_ptr(),
        o_c.data_ptr(), rp_c.data_ptr(), out.data_ptr(),
        N, F, Cf, n_head, x_local.stride(0), x_local.stride(1), x_local.stride(2), _abi.stream(),
    )
    assert rc == 0, f"flash_fwd rc={rc}"
    return out


def dpa4_flash_atten_bwd(gp, x_local, runs, rescale, alpha, order, row_ptr, dst, lmax, n_head):
    h = _abi.libs()
    gp_c = gp.contiguous()
    runs_c = runs.contiguous()
    rescale_c = rescale.contiguous()
    alpha_c = alpha.contiguous()
    dst_c = dst.contiguous()
    order_c = order.contiguous()
    row_ptr_c = row_ptr.contiguous()
    E, F, _, Cf = x_local.shape
    gxl = torch.empty(x_local.shape, device=x_local.device, dtype=x_local.dtype)
    gruns = torch.empty(runs.shape, device=runs.device, dtype=runs.dtype)
    galpha = torch.empty(alpha.shape, device=alpha.device, dtype=alpha.dtype)
    if (
        _HAS_TRITON and lmax in (2, 3) and F == 1 and Cf in (32, 64) and n_head == 1 and E > 0
        and x_local.dtype == torch.float32 and x_local.is_contiguous()
        and gp_c.dtype == torch.float32 and runs_c.dtype == torch.float32
        and rescale_c.dtype == torch.float32 and alpha_c.dtype == torch.float32
    ):
        if lmax == 3 and Cf == 32:
            be = 16
            _flash_bwd_l3_k[(triton.cdiv(E, be),)](
                gp_c, x_local, runs_c, rescale_c, alpha_c, dst_c,
                gxl, gruns, galpha, E, BLOCK_E=be, num_warps=4,
            )
            return gxl, gruns, galpha
        if Cf == 64:
            be = 8
            _fbwd_gen_k[(triton.cdiv(E, be),)](
                gp_c, x_local, runs_c, rescale_c, alpha_c, dst_c,
                gxl, gruns, galpha, E, L=lmax, CF=Cf, BLOCK_E=be, num_warps=4,
            )
            return gxl, gruns, galpha
    rc = h["fa"].flash_bwd_f32_launch(
        lmax, gp_c.data_ptr(), x_local.data_ptr(), runs_c.data_ptr(), rescale_c.data_ptr(), alpha_c.data_ptr(),
        dst_c.data_ptr(), gxl.data_ptr(), gruns.data_ptr(), galpha.data_ptr(),
        E, F, Cf, n_head, x_local.stride(0), x_local.stride(1), x_local.stride(2), _abi.stream(),
    )
    assert rc == 0, f"flash_bwd rc={rc}"
    return gxl, gruns, galpha


def dpa4_flash_atten_bwd2(gp, x_local, h_gxl, runs, h_gruns, rescale, alpha, h_galpha, order, row_ptr, dst, lmax, n_head):
    h = _abi.libs()
    gp_c = gp.contiguous()
    runs_c = runs.contiguous()
    rescale_c = rescale.contiguous()
    alpha_c = alpha.contiguous()
    order_c = order.contiguous()
    row_ptr_c = row_ptr.contiguous()
    dst_c = dst.contiguous()
    E, F, _, Cf = x_local.shape
    N = row_ptr_c.numel() - 1
    DIM = (lmax + 1) * (lmax + 1)
    hx = h_gxl.contiguous() if h_gxl is not None else torch.zeros_like(x_local)
    hr = h_gruns.contiguous() if h_gruns is not None else torch.zeros_like(runs_c)
    ha = h_galpha.contiguous() if h_galpha is not None else torch.zeros_like(alpha_c)
    d_gp = torch.empty((N, DIM, F * Cf), device=x_local.device, dtype=torch.float32)
    stream = _abi.stream()
    use_triton_l3_base = (
        _HAS_TRITON and lmax == 3 and F == 1 and n_head == 1 and E > 0
        and x_local.dtype == torch.float32 and x_local.is_contiguous()
        and gp_c.dtype == torch.float32 and runs_c.dtype == torch.float32
        and rescale_c.dtype == torch.float32 and alpha_c.dtype == torch.float32
    )
    use_triton_l3 = use_triton_l3_base and Cf == 32
    if use_triton_l3_base and Cf in (32, 64):
        if N > 0:
            bk = 8 if Cf == 32 else 4
            nw = 4 if Cf == 32 else 2
            _flash_2nd_gather_node_1k[(N, 4)](
                x_local, hx, runs_c, hr, rescale_c, alpha_c, ha, order_c, row_ptr_c, d_gp,
                N, CF=Cf, BLOCK_K=bk, num_warps=nw,
            )
    else:
        rc = h["fa"].flash_2nd_gather_f32_launch(
            lmax, x_local.data_ptr(), hx.data_ptr(), runs_c.data_ptr(), hr.data_ptr(), rescale_c.data_ptr(),
            alpha_c.data_ptr(), ha.data_ptr(), order_c.data_ptr(), row_ptr_c.data_ptr(), d_gp.data_ptr(),
            N, F, Cf, n_head, x_local.stride(0), x_local.stride(1), x_local.stride(2), stream,
        )
        assert rc == 0, f"flash_2nd_gather rc={rc}"
    dx = torch.empty(x_local.shape, device=x_local.device, dtype=x_local.dtype)
    dr = torch.empty(runs.shape, device=runs.device, dtype=runs.dtype)
    da = torch.empty(alpha.shape, device=alpha.device, dtype=alpha.dtype)
    if (
        _HAS_TRITON and lmax in (2, 3) and F == 1 and Cf == 64 and n_head == 1 and E > 0
        and x_local.dtype == torch.float32 and x_local.is_contiguous()
        and gp_c.dtype == torch.float32 and runs_c.dtype == torch.float32
        and rescale_c.dtype == torch.float32 and alpha_c.dtype == torch.float32
    ):
        be = 8
        _f2_edge_gen_k[(triton.cdiv(E, be),)](
            gp_c, x_local, hx, runs_c, hr, rescale_c, alpha_c, ha, dst_c,
            dx, dr, da, E, L=lmax, CF=Cf, BLOCK_E=be, num_warps=4,
        )
        return d_gp, dx, dr, da
    if use_triton_l3:
        be = 16
        _flash_2nd_edge_l3_k[(triton.cdiv(E, be),)](
            gp_c, x_local, hx, runs_c, hr, rescale_c, alpha_c, ha, dst_c,
            dx, dr, da, E, BLOCK_E=be, num_warps=4,
        )
        return d_gp, dx, dr, da
    rc = h["fa"].flash_2nd_edge_f32_launch(
        lmax, gp_c.data_ptr(), x_local.data_ptr(), hx.data_ptr(), runs_c.data_ptr(), hr.data_ptr(), rescale_c.data_ptr(),
        alpha_c.data_ptr(), ha.data_ptr(), dst_c.data_ptr(), dx.data_ptr(), dr.data_ptr(), da.data_ptr(),
        E, F, Cf, n_head, x_local.stride(0), x_local.stride(1), x_local.stride(2), stream,
    )
    assert rc == 0, f"flash_2nd_edge rc={rc}"
    return d_gp, dx, dr, da


def dpa4_segment_softmax_fwd(logits, env, null_logit, order, row_ptr, dst):
    h = _abi.libs()
    lg_c = logits.contiguous()
    ev_c = env.contiguous()
    nl_c = null_logit.contiguous()
    o_c = order.contiguous()
    rp_c = row_ptr.contiguous()
    dst.contiguous()
    N = rp_c.numel() - 1
    C = lg_c.size(1)
    if C == 1 and N > 0:
        from .triton_softmax import seg_sm_fwd_c1

        return seg_sm_fwd_c1(lg_c, ev_c, nl_c, o_c, rp_c, N)
    alpha = torch.empty(lg_c.shape, device=lg_c.device, dtype=lg_c.dtype)
    alpha_null = torch.empty((N, C), device=lg_c.device, dtype=torch.float32)
    rc = h["ss"].seg_softmax_fwd_f32_launch(
        lg_c.data_ptr(), ev_c.data_ptr(), nl_c.data_ptr(), o_c.data_ptr(), rp_c.data_ptr(),
        alpha.data_ptr(), alpha_null.data_ptr(), N, C, _abi.stream(),
    )
    assert rc == 0, f"seg_softmax_fwd rc={rc}"
    return alpha, alpha_null


def dpa4_segment_softmax_bwd(galpha, logits, env, null_logit, alpha, alpha_null, order, row_ptr):
    h = _abi.libs()
    ga_c = galpha.contiguous()
    logits.contiguous()
    null_logit.contiguous()
    alpha_c = alpha.contiguous()
    alpha_null_c = alpha_null.contiguous()
    env_c = env.contiguous()
    order_c = order.contiguous()
    row_ptr_c = row_ptr.contiguous()
    N = row_ptr_c.numel() - 1
    C = ga_c.size(1)
    if C == 1 and N > 0:
        from .triton_softmax import seg_sm_bwd_c1

        return seg_sm_bwd_c1(alpha_c, alpha_null_c, ga_c, env_c, order_c, row_ptr_c, N)
    glogit = torch.empty(ga_c.shape, device=ga_c.device, dtype=ga_c.dtype)
    genv = torch.empty(env.shape, device=env.device, dtype=env.dtype)
    gnull = torch.empty((N, C), device=ga_c.device, dtype=torch.float32)
    rc = h["ss"].seg_softmax_bwd_f32_launch(
        alpha_c.data_ptr(), alpha_null_c.data_ptr(), ga_c.data_ptr(), env_c.data_ptr(),
        order_c.data_ptr(), row_ptr_c.data_ptr(),
        glogit.data_ptr(), genv.data_ptr(), gnull.data_ptr(), N, C, _abi.stream(),
    )
    assert rc == 0, f"seg_softmax_bwd rc={rc}"
    return glogit, genv, gnull.sum(dim=0)


def dpa4_segment_softmax_bwd2(h_glogit, h_genv, h_gnull, ga_c, alpha, alpha_null, env, order, row_ptr):
    h = _abi.libs()
    ga_c = ga_c.contiguous()
    alpha_c = alpha.contiguous()
    alpha_null_c = alpha_null.contiguous()
    env_c = env.contiguous()
    order_c = order.contiguous()
    row_ptr_c = row_ptr.contiguous()
    N = row_ptr_c.numel() - 1
    C = alpha_c.size(1)
    hl = h_glogit.contiguous() if h_glogit is not None else torch.zeros_like(alpha_c)
    he = h_genv.contiguous() if h_genv is not None else torch.zeros_like(env_c)
    hn = h_gnull.contiguous() if h_gnull is not None else torch.zeros((C,), device=alpha.device, dtype=torch.float32)
    if C == 1 and N > 0:
        from .triton_softmax import seg_sm_bwd2_c1

        return seg_sm_bwd2_c1(alpha_c, alpha_null_c, ga_c, hl, he, hn, env_c, order_c, row_ptr_c, N)
    dgalpha = torch.empty(alpha.shape, device=alpha.device, dtype=alpha.dtype)
    dlogit = torch.empty(alpha.shape, device=alpha.device, dtype=alpha.dtype)
    denv = torch.empty(env.shape, device=env.device, dtype=env.dtype)
    dnull = torch.empty((N, C), device=alpha.device, dtype=torch.float32)
    rc = h["ss"].seg_softmax_2nd_f32_launch(
        alpha_c.data_ptr(), alpha_null_c.data_ptr(), ga_c.data_ptr(),
        hl.data_ptr(), he.data_ptr(), hn.data_ptr(), env_c.data_ptr(),
        order_c.data_ptr(), row_ptr_c.data_ptr(),
        dgalpha.data_ptr(), dlogit.data_ptr(), denv.data_ptr(), dnull.data_ptr(), N, C, _abi.stream(),
    )
    assert rc == 0, f"seg_softmax_2nd rc={rc}"
    return dgalpha, dlogit, denv, dnull.sum(dim=0)


class _SegSoftmaxBwdFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, galpha, alpha, alpha_null, env, order, row_ptr):
        glogit, genv, gnull = torch.ops.deepmd.dpa4_segment_softmax_bwd(
            galpha, alpha, alpha_null, env, order, row_ptr
        )
        ctx.save_for_backward(alpha, alpha_null, galpha.contiguous(), env, order, row_ptr)
        return glogit, genv, gnull

    @staticmethod
    def backward(ctx, h_glogit, h_genv, h_gnull):
        alpha, alpha_null, ga_c, env, order, row_ptr = ctx.saved_tensors
        dgalpha, dlogit, denv, _ = torch.ops.deepmd.dpa4_segment_softmax_bwd2(
            alpha, alpha_null, ga_c, h_glogit, h_genv, h_gnull, env, order, row_ptr
        )
        return dgalpha, dlogit, None, denv, None, None


class _SegSoftmaxFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, env, null_logit, order, row_ptr, dst):
        alpha, alpha_null = torch.ops.deepmd.dpa4_segment_softmax_fwd(
            logits, env, null_logit, order, row_ptr
        )
        ctx.save_for_backward(alpha, alpha_null, env.contiguous(), order.contiguous(), row_ptr.contiguous())
        return alpha

    @staticmethod
    def backward(ctx, grad_alpha):
        alpha, alpha_null, ev_c, o_c, rp_c = ctx.saved_tensors
        glogit, genv, gnull = _SegSoftmaxBwdFn.apply(
            grad_alpha, alpha, alpha_null, ev_c, o_c, rp_c
        )
        return glogit, genv, gnull, None, None, None


def musa_segment_softmax(logits, edge_env, null_logit, order, row_ptr, dst):
    return _SegSoftmaxFn.apply(logits, edge_env, null_logit, order, row_ptr, dst)


class _FlashAttenBwdFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gp, x_local, runs, rescale, alpha, order, row_ptr, dst, lmax, n_head):
        gp_c = gp.contiguous()
        gxl, gruns, galpha = torch.ops.deepmd.dpa4_flash_atten_bwd(
            gp_c, x_local, runs, rescale, alpha, dst, lmax, n_head
        )
        ctx.save_for_backward(gp_c, x_local, runs, rescale, alpha, order, row_ptr, dst)
        ctx.lmax = lmax
        ctx.n_head = n_head
        return gxl, gruns, galpha

    @staticmethod
    def backward(ctx, h_gxl, h_gruns, h_galpha):
        gp_c, xl, runs, resc, alpha, order, row_ptr, dst = ctx.saved_tensors
        d_gp, dx, dr, da = torch.ops.deepmd.dpa4_flash_atten_bwd2(
            gp_c, xl, h_gxl, runs, h_gruns, resc, alpha, h_galpha, order, row_ptr, dst, ctx.lmax, ctx.n_head
        )
        return d_gp, dx, dr, None, da, None, None, None, None, None


class _FlashAttenFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_local, runs, rescale, alpha, order, row_ptr, dst, lmax, n_head):
        assert runs.dim() == 2, f"Expected packed runs (E, NW), got {runs.shape}"
        runs_c = runs.contiguous()
        resc_c = rescale.to(torch.float32).contiguous()
        alpha_c = alpha.to(torch.float32).contiguous()
        o_c = order.contiguous()
        rp_c = row_ptr.contiguous()
        dst_c = dst.contiguous()
        out = torch.ops.deepmd.dpa4_flash_atten_fwd(
            x_local, runs_c, resc_c, alpha_c, o_c, rp_c, lmax, n_head
        )
        ctx.save_for_backward(x_local, runs_c, resc_c, alpha_c, o_c, rp_c, dst_c)
        ctx.lmax = lmax
        ctx.n_head = n_head
        return out

    @staticmethod
    def backward(ctx, grad_out):
        xl, runs_c, resc_c, alpha_c, o_c, rp_c, dst_c = ctx.saved_tensors
        gxl, gruns, galpha = _FlashAttenBwdFn.apply(
            grad_out, xl, runs_c, resc_c, alpha_c, o_c, rp_c, dst_c, ctx.lmax, ctx.n_head
        )
        return gxl, gruns, None, galpha, None, None, None, None, None


def musa_flash_atten_aggregate(x_local, wigner_dt, rescale, alpha, order, row_ptr, dst, lmax, n_head):
    if wigner_dt.dim() == 3:
        m0 = torch.cat([wigner_dt[:, l * l:(l + 1) * (l + 1), l * l + l] for l in range(lmax + 1)], dim=1)
        mm1 = torch.cat([wigner_dt[:, l * l:(l + 1) * (l + 1), l * l + l - 1] for l in range(1, lmax + 1)], dim=1)
        mp1 = torch.cat([wigner_dt[:, l * l:(l + 1) * (l + 1), l * l + l + 1] for l in range(1, lmax + 1)], dim=1)
        wigner_dt = torch.cat([m0, mm1, mp1], dim=1)
    return _FlashAttenFn.apply(x_local, wigner_dt, rescale, alpha, order, row_ptr, dst, lmax, n_head)


IMPLS = {
    "dpa4_flash_atten_fwd": dpa4_flash_atten_fwd,
    "dpa4_flash_atten_bwd": dpa4_flash_atten_bwd,
    "dpa4_flash_atten_bwd2": dpa4_flash_atten_bwd2,
    "dpa4_segment_softmax_fwd": dpa4_segment_softmax_fwd,
    "dpa4_segment_softmax_bwd": dpa4_segment_softmax_bwd,
    "dpa4_segment_softmax_bwd2": dpa4_segment_softmax_bwd2,
}
