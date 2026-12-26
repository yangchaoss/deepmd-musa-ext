# SPDX-License-Identifier: LGPL-3.0-or-later
"""Triton kernels for rotate-mix backward (L=3, rank=1, n_focus=1, cf=32)."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rm_fwd_l3_r1_bf16_k(
    x_ptr,
    src_ptr,
    wig_ptr,
    kc_ptr,
    cb_ptr,
    u_ptr,
    u1_ptr,
    n_edge,
    x_sn,
    x_sd,
    SPLIT_U: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    e = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    me = e < n_edge
    c = tl.arange(0, 32)
    s = tl.load(src_ptr + e, mask=me, other=0)
    cb = tl.load(cb_ptr + c)

    x0 = tl.load(x_ptr + s[:, None] * x_sn + 0 * x_sd + c[None, :], mask=me[:, None], other=0.0)
    xl0 = tl.load(wig_ptr + e * 46 + 0, mask=me, other=0.0)[:, None] * x0

    xl1 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    xl4 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    xl7 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    for j in tl.static_range(3):
        xv = tl.load(x_ptr + s[:, None] * x_sn + (1 + j) * x_sd + c[None, :], mask=me[:, None], other=0.0)
        xl1 += tl.load(wig_ptr + e * 46 + (1 + j), mask=me, other=0.0)[:, None] * xv
        xl4 += tl.load(wig_ptr + e * 46 + (16 + j), mask=me, other=0.0)[:, None] * xv
        xl7 += tl.load(wig_ptr + e * 46 + (31 + j), mask=me, other=0.0)[:, None] * xv

    xl2 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    xl5 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    xl8 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    for j in tl.static_range(5):
        xv = tl.load(x_ptr + s[:, None] * x_sn + (4 + j) * x_sd + c[None, :], mask=me[:, None], other=0.0)
        xl2 += tl.load(wig_ptr + e * 46 + (4 + j), mask=me, other=0.0)[:, None] * xv
        xl5 += tl.load(wig_ptr + e * 46 + (19 + j), mask=me, other=0.0)[:, None] * xv
        xl8 += tl.load(wig_ptr + e * 46 + (34 + j), mask=me, other=0.0)[:, None] * xv

    xl3 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    xl6 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    xl9 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    for j in tl.static_range(7):
        xv = tl.load(x_ptr + s[:, None] * x_sn + (9 + j) * x_sd + c[None, :], mask=me[:, None], other=0.0)
        xl3 += tl.load(wig_ptr + e * 46 + (9 + j), mask=me, other=0.0)[:, None] * xv
        xl6 += tl.load(wig_ptr + e * 46 + (24 + j), mask=me, other=0.0)[:, None] * xv
        xl9 += tl.load(wig_ptr + e * 46 + (39 + j), mask=me, other=0.0)[:, None] * xv

    xl0c = xl0 * cb[None, :]
    xl1c = xl1 * cb[None, :]
    xl2c = xl2 * cb[None, :]
    xl3c = xl3 * cb[None, :]
    M0: tl.constexpr = 128 if SPLIT_U else 320
    M1: tl.constexpr = 192 if SPLIT_U else 320
    for o in tl.static_range(4):
        u = (
            tl.load(kc_ptr + e * 25 + (0 * 4 + o), mask=me, other=0.0)[:, None] * xl0c
            + tl.load(kc_ptr + e * 25 + (1 * 4 + o), mask=me, other=0.0)[:, None] * xl1c
            + tl.load(kc_ptr + e * 25 + (2 * 4 + o), mask=me, other=0.0)[:, None] * xl2c
            + tl.load(kc_ptr + e * 25 + (3 * 4 + o), mask=me, other=0.0)[:, None] * xl3c
        )
        tl.store(u_ptr + e[:, None] * M0 + o * 32 + c[None, :], u.to(tl.bfloat16), mask=me[:, None])

    xl4c = xl4 * cb[None, :]
    xl5c = xl5 * cb[None, :]
    xl6c = xl6 * cb[None, :]
    xl7c = xl7 * cb[None, :]
    xl8c = xl8 * cb[None, :]
    xl9c = xl9 * cb[None, :]
    for o in tl.static_range(3):
        k0 = tl.load(kc_ptr + e * 25 + (16 + 0 * 3 + o), mask=me, other=0.0)[:, None]
        k1 = tl.load(kc_ptr + e * 25 + (16 + 1 * 3 + o), mask=me, other=0.0)[:, None]
        k2 = tl.load(kc_ptr + e * 25 + (16 + 2 * 3 + o), mask=me, other=0.0)[:, None]
        um = k0 * xl4c + k1 * xl5c + k2 * xl6c
        up = k0 * xl7c + k1 * xl8c + k2 * xl9c
        tl.store((u1_ptr if SPLIT_U else u_ptr) + e[:, None] * M1 + (o if SPLIT_U else (4 + o)) * 32 + c[None, :], um.to(tl.bfloat16), mask=me[:, None])
        tl.store((u1_ptr if SPLIT_U else u_ptr) + e[:, None] * M1 + ((3 + o) if SPLIT_U else (7 + o)) * 32 + c[None, :], up.to(tl.bfloat16), mask=me[:, None])


def rm_fwd_l3_r1_bf16(x, src, wig, kc, cb, u_bf16, u1_bf16=None) -> None:
    """Launch Triton rotate-mix forward emitting bfloat16 directly for L=3, rank=1, n_focus=1, cf=32."""
    n_edge = src.shape[0]
    if n_edge == 0:
        return
    split_u = u1_bf16 is not None
    be = 8
    _rm_fwd_l3_r1_bf16_k[(triton.cdiv(n_edge, be),)](
        x, src, wig, kc, cb, u_bf16, u1_bf16 if split_u else u_bf16,
        n_edge, x.stride(0), x.stride(1),
        SPLIT_U=split_u, BLOCK_E=be, num_warps=4,
    )


@triton.jit
def _rm_fwd_h_l3_r1_bf16_k(
    x_ptr,
    hgx_ptr,
    src_ptr,
    wig_ptr,
    hgw_ptr,
    kc_ptr,
    hkc_ptr,
    cb_ptr,
    hu_ptr,
    hu1_ptr,
    n_edge,
    x_sn,
    x_sd,
    h_sn,
    h_sd,
    HAS_HGW: tl.constexpr,
    HAS_HKC: tl.constexpr,
    SPLIT_U: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    e = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    me = e < n_edge
    c = tl.arange(0, 32)
    s = tl.load(src_ptr + e, mask=me, other=0)
    cb = tl.load(cb_ptr + c)

    x0 = tl.load(x_ptr + s[:, None] * x_sn + 0 * x_sd + c[None, :], mask=me[:, None], other=0.0)
    hx0 = tl.load(hgx_ptr + s[:, None] * h_sn + 0 * h_sd + c[None, :], mask=me[:, None], other=0.0)
    w0 = tl.load(wig_ptr + e * 46 + 0, mask=me, other=0.0)[:, None]
    xl0 = w0 * x0
    hxl0 = w0 * hx0
    if HAS_HGW:
        hxl0 += tl.load(hgw_ptr + e * 46 + 0, mask=me, other=0.0)[:, None] * x0

    xl1 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    xl4 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    xl7 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    hxl1 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    hxl4 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    hxl7 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    for j in tl.static_range(3):
        xv = tl.load(x_ptr + s[:, None] * x_sn + (1 + j) * x_sd + c[None, :], mask=me[:, None], other=0.0)
        hv = tl.load(hgx_ptr + s[:, None] * h_sn + (1 + j) * h_sd + c[None, :], mask=me[:, None], other=0.0)
        w_0 = tl.load(wig_ptr + e * 46 + (1 + j), mask=me, other=0.0)[:, None]
        w_m = tl.load(wig_ptr + e * 46 + (16 + j), mask=me, other=0.0)[:, None]
        w_p = tl.load(wig_ptr + e * 46 + (31 + j), mask=me, other=0.0)[:, None]
        if HAS_HKC:
            xl1 += w_0 * xv
            xl4 += w_m * xv
            xl7 += w_p * xv
        hxl1 += w_0 * hv
        hxl4 += w_m * hv
        hxl7 += w_p * hv
        if HAS_HGW:
            hxl1 += tl.load(hgw_ptr + e * 46 + (1 + j), mask=me, other=0.0)[:, None] * xv
            hxl4 += tl.load(hgw_ptr + e * 46 + (16 + j), mask=me, other=0.0)[:, None] * xv
            hxl7 += tl.load(hgw_ptr + e * 46 + (31 + j), mask=me, other=0.0)[:, None] * xv

    xl2 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    xl5 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    xl8 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    hxl2 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    hxl5 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    hxl8 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    for j in tl.static_range(5):
        xv = tl.load(x_ptr + s[:, None] * x_sn + (4 + j) * x_sd + c[None, :], mask=me[:, None], other=0.0)
        hv = tl.load(hgx_ptr + s[:, None] * h_sn + (4 + j) * h_sd + c[None, :], mask=me[:, None], other=0.0)
        w_0 = tl.load(wig_ptr + e * 46 + (4 + j), mask=me, other=0.0)[:, None]
        w_m = tl.load(wig_ptr + e * 46 + (19 + j), mask=me, other=0.0)[:, None]
        w_p = tl.load(wig_ptr + e * 46 + (34 + j), mask=me, other=0.0)[:, None]
        if HAS_HKC:
            xl2 += w_0 * xv
            xl5 += w_m * xv
            xl8 += w_p * xv
        hxl2 += w_0 * hv
        hxl5 += w_m * hv
        hxl8 += w_p * hv
        if HAS_HGW:
            hxl2 += tl.load(hgw_ptr + e * 46 + (4 + j), mask=me, other=0.0)[:, None] * xv
            hxl5 += tl.load(hgw_ptr + e * 46 + (19 + j), mask=me, other=0.0)[:, None] * xv
            hxl8 += tl.load(hgw_ptr + e * 46 + (34 + j), mask=me, other=0.0)[:, None] * xv

    xl3 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    xl6 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    xl9 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    hxl3 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    hxl6 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    hxl9 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    for j in tl.static_range(7):
        xv = tl.load(x_ptr + s[:, None] * x_sn + (9 + j) * x_sd + c[None, :], mask=me[:, None], other=0.0)
        hv = tl.load(hgx_ptr + s[:, None] * h_sn + (9 + j) * h_sd + c[None, :], mask=me[:, None], other=0.0)
        w_0 = tl.load(wig_ptr + e * 46 + (9 + j), mask=me, other=0.0)[:, None]
        w_m = tl.load(wig_ptr + e * 46 + (24 + j), mask=me, other=0.0)[:, None]
        w_p = tl.load(wig_ptr + e * 46 + (39 + j), mask=me, other=0.0)[:, None]
        if HAS_HKC:
            xl3 += w_0 * xv
            xl6 += w_m * xv
            xl9 += w_p * xv
        hxl3 += w_0 * hv
        hxl6 += w_m * hv
        hxl9 += w_p * hv
        if HAS_HGW:
            hxl3 += tl.load(hgw_ptr + e * 46 + (9 + j), mask=me, other=0.0)[:, None] * xv
            hxl6 += tl.load(hgw_ptr + e * 46 + (24 + j), mask=me, other=0.0)[:, None] * xv
            hxl9 += tl.load(hgw_ptr + e * 46 + (39 + j), mask=me, other=0.0)[:, None] * xv

    xl0c = xl0 * cb[None, :]
    xl1c = xl1 * cb[None, :]
    xl2c = xl2 * cb[None, :]
    xl3c = xl3 * cb[None, :]
    hxl0c = hxl0 * cb[None, :]
    hxl1c = hxl1 * cb[None, :]
    hxl2c = hxl2 * cb[None, :]
    hxl3c = hxl3 * cb[None, :]
    M0: tl.constexpr = 128 if SPLIT_U else 320
    M1: tl.constexpr = 192 if SPLIT_U else 320
    for o in tl.static_range(4):
        hu = (
            tl.load(kc_ptr + e * 25 + (0 * 4 + o), mask=me, other=0.0)[:, None] * hxl0c
            + tl.load(kc_ptr + e * 25 + (1 * 4 + o), mask=me, other=0.0)[:, None] * hxl1c
            + tl.load(kc_ptr + e * 25 + (2 * 4 + o), mask=me, other=0.0)[:, None] * hxl2c
            + tl.load(kc_ptr + e * 25 + (3 * 4 + o), mask=me, other=0.0)[:, None] * hxl3c
        )
        if HAS_HKC:
            hu += (
                tl.load(hkc_ptr + e * 25 + (0 * 4 + o), mask=me, other=0.0)[:, None] * xl0c
                + tl.load(hkc_ptr + e * 25 + (1 * 4 + o), mask=me, other=0.0)[:, None] * xl1c
                + tl.load(hkc_ptr + e * 25 + (2 * 4 + o), mask=me, other=0.0)[:, None] * xl2c
                + tl.load(hkc_ptr + e * 25 + (3 * 4 + o), mask=me, other=0.0)[:, None] * xl3c
            )
        tl.store(hu_ptr + e[:, None] * M0 + o * 32 + c[None, :], hu.to(tl.bfloat16), mask=me[:, None])

    xl4c = xl4 * cb[None, :]
    xl5c = xl5 * cb[None, :]
    xl6c = xl6 * cb[None, :]
    xl7c = xl7 * cb[None, :]
    xl8c = xl8 * cb[None, :]
    xl9c = xl9 * cb[None, :]
    hxl4c = hxl4 * cb[None, :]
    hxl5c = hxl5 * cb[None, :]
    hxl6c = hxl6 * cb[None, :]
    hxl7c = hxl7 * cb[None, :]
    hxl8c = hxl8 * cb[None, :]
    hxl9c = hxl9 * cb[None, :]
    for o in tl.static_range(3):
        k0 = tl.load(kc_ptr + e * 25 + (16 + 0 * 3 + o), mask=me, other=0.0)[:, None]
        k1 = tl.load(kc_ptr + e * 25 + (16 + 1 * 3 + o), mask=me, other=0.0)[:, None]
        k2 = tl.load(kc_ptr + e * 25 + (16 + 2 * 3 + o), mask=me, other=0.0)[:, None]
        hum = k0 * hxl4c + k1 * hxl5c + k2 * hxl6c
        hup = k0 * hxl7c + k1 * hxl8c + k2 * hxl9c
        if HAS_HKC:
            hk0 = tl.load(hkc_ptr + e * 25 + (16 + 0 * 3 + o), mask=me, other=0.0)[:, None]
            hk1 = tl.load(hkc_ptr + e * 25 + (16 + 1 * 3 + o), mask=me, other=0.0)[:, None]
            hk2 = tl.load(hkc_ptr + e * 25 + (16 + 2 * 3 + o), mask=me, other=0.0)[:, None]
            hum += hk0 * xl4c + hk1 * xl5c + hk2 * xl6c
            hup += hk0 * xl7c + hk1 * xl8c + hk2 * xl9c
        tl.store((hu1_ptr if SPLIT_U else hu_ptr) + e[:, None] * M1 + (o if SPLIT_U else (4 + o)) * 32 + c[None, :], hum.to(tl.bfloat16), mask=me[:, None])
        tl.store((hu1_ptr if SPLIT_U else hu_ptr) + e[:, None] * M1 + ((3 + o) if SPLIT_U else (7 + o)) * 32 + c[None, :], hup.to(tl.bfloat16), mask=me[:, None])


def rm_fwd_h_l3_r1_bf16(x, hgx, src, wig, hgw, kc, hkc, cb, hu_bf16, hu1_bf16=None) -> None:
    """Launch Triton rotate-mix tangent forward emitting h_gu0 in bfloat16 directly."""
    n_edge = src.shape[0]
    if n_edge == 0:
        return
    split_u = hu1_bf16 is not None
    be = 8
    _rm_fwd_h_l3_r1_bf16_k[(triton.cdiv(n_edge, be),)](
        x, hgx, src, wig, hgw if hgw is not None else wig,
        kc, hkc if hkc is not None else kc, cb, hu_bf16, hu1_bf16 if split_u else hu_bf16,
        n_edge, x.stride(0), x.stride(1), hgx.stride(0), hgx.stride(1),
        HAS_HGW=(hgw is not None), HAS_HKC=(hkc is not None), SPLIT_U=split_u,
        BLOCK_E=be, num_warps=4,
    )


@triton.jit
def _rm_bwd2_mix_l3_r1_k(
    gu_ptr, gu1_ptr, x_ptr, hgx_ptr, src_ptr, wig_ptr, hgw_ptr, kc_ptr, hkc_ptr, cb_ptr,
    gkc_ptr, pcb_ptr, n_edge, x_sn, x_sd, h_sn, h_sd,
    HAS_HGW: tl.constexpr, HAS_HKC: tl.constexpr, SPLIT_U: tl.constexpr, BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    e = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    me = e < n_edge
    c = tl.arange(0, 32)
    s = tl.load(src_ptr + e, mask=me, other=0)
    cb = tl.load(cb_ptr + c)

    M0: tl.constexpr = 128 if SPLIT_U else 320
    M1: tl.constexpr = 192 if SPLIT_U else 320
    U1_P = gu1_ptr if SPLIT_U else gu_ptr
    gy0 = tl.load(gu_ptr + e[:, None] * M0 + 0 * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy1 = tl.load(gu_ptr + e[:, None] * M0 + 1 * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy2 = tl.load(gu_ptr + e[:, None] * M0 + 2 * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy3 = tl.load(gu_ptr + e[:, None] * M0 + 3 * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy4 = tl.load(U1_P + e[:, None] * M1 + (0 if SPLIT_U else 4) * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy5 = tl.load(U1_P + e[:, None] * M1 + (1 if SPLIT_U else 5) * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy6 = tl.load(U1_P + e[:, None] * M1 + (2 if SPLIT_U else 6) * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy7 = tl.load(U1_P + e[:, None] * M1 + (3 if SPLIT_U else 7) * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy8 = tl.load(U1_P + e[:, None] * M1 + (4 if SPLIT_U else 8) * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy9 = tl.load(U1_P + e[:, None] * M1 + (5 if SPLIT_U else 9) * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)

    x0 = tl.load(x_ptr + s[:, None] * x_sn + 0 * x_sd + c[None, :], mask=me[:, None], other=0.0)
    hx0 = tl.load(hgx_ptr + s[:, None] * h_sn + 0 * h_sd + c[None, :], mask=me[:, None], other=0.0)
    w0 = tl.load(wig_ptr + e * 46 + 0, mask=me, other=0.0)[:, None]
    xl0 = w0 * hx0 + (tl.load(hgw_ptr + e * 46 + 0, mask=me, other=0.0)[:, None] * x0 if HAS_HGW else 0.0)
    xlx0 = w0 * x0

    xl1 = tl.zeros((BLOCK_E, 32), dtype=tl.float32); xl4 = tl.zeros((BLOCK_E, 32), dtype=tl.float32); xl7 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    xlx1 = tl.zeros((BLOCK_E, 32), dtype=tl.float32); xlx4 = tl.zeros((BLOCK_E, 32), dtype=tl.float32); xlx7 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    for j in tl.static_range(3):
        xv = tl.load(x_ptr + s[:, None] * x_sn + (1 + j) * x_sd + c[None, :], mask=me[:, None], other=0.0)
        hv = tl.load(hgx_ptr + s[:, None] * h_sn + (1 + j) * h_sd + c[None, :], mask=me[:, None], other=0.0)
        w_0 = tl.load(wig_ptr + e * 46 + (1 + j), mask=me, other=0.0)[:, None]
        w_m = tl.load(wig_ptr + e * 46 + (16 + j), mask=me, other=0.0)[:, None]
        w_p = tl.load(wig_ptr + e * 46 + (31 + j), mask=me, other=0.0)[:, None]
        xl1 += w_0 * hv; xl4 += w_m * hv; xl7 += w_p * hv
        if HAS_HKC:
            xlx1 += w_0 * xv; xlx4 += w_m * xv; xlx7 += w_p * xv
        if HAS_HGW:
            xl1 += tl.load(hgw_ptr + e * 46 + (1 + j), mask=me, other=0.0)[:, None] * xv
            xl4 += tl.load(hgw_ptr + e * 46 + (16 + j), mask=me, other=0.0)[:, None] * xv
            xl7 += tl.load(hgw_ptr + e * 46 + (31 + j), mask=me, other=0.0)[:, None] * xv

    xl2 = tl.zeros((BLOCK_E, 32), dtype=tl.float32); xl5 = tl.zeros((BLOCK_E, 32), dtype=tl.float32); xl8 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    xlx2 = tl.zeros((BLOCK_E, 32), dtype=tl.float32); xlx5 = tl.zeros((BLOCK_E, 32), dtype=tl.float32); xlx8 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    for j in tl.static_range(5):
        xv = tl.load(x_ptr + s[:, None] * x_sn + (4 + j) * x_sd + c[None, :], mask=me[:, None], other=0.0)
        hv = tl.load(hgx_ptr + s[:, None] * h_sn + (4 + j) * h_sd + c[None, :], mask=me[:, None], other=0.0)
        w_0 = tl.load(wig_ptr + e * 46 + (4 + j), mask=me, other=0.0)[:, None]
        w_m = tl.load(wig_ptr + e * 46 + (19 + j), mask=me, other=0.0)[:, None]
        w_p = tl.load(wig_ptr + e * 46 + (34 + j), mask=me, other=0.0)[:, None]
        xl2 += w_0 * hv; xl5 += w_m * hv; xl8 += w_p * hv
        if HAS_HKC:
            xlx2 += w_0 * xv; xlx5 += w_m * xv; xlx8 += w_p * xv
        if HAS_HGW:
            xl2 += tl.load(hgw_ptr + e * 46 + (4 + j), mask=me, other=0.0)[:, None] * xv
            xl5 += tl.load(hgw_ptr + e * 46 + (19 + j), mask=me, other=0.0)[:, None] * xv
            xl8 += tl.load(hgw_ptr + e * 46 + (34 + j), mask=me, other=0.0)[:, None] * xv

    xl3 = tl.zeros((BLOCK_E, 32), dtype=tl.float32); xl6 = tl.zeros((BLOCK_E, 32), dtype=tl.float32); xl9 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    xlx3 = tl.zeros((BLOCK_E, 32), dtype=tl.float32); xlx6 = tl.zeros((BLOCK_E, 32), dtype=tl.float32); xlx9 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    for j in tl.static_range(7):
        xv = tl.load(x_ptr + s[:, None] * x_sn + (9 + j) * x_sd + c[None, :], mask=me[:, None], other=0.0)
        hv = tl.load(hgx_ptr + s[:, None] * h_sn + (9 + j) * h_sd + c[None, :], mask=me[:, None], other=0.0)
        w_0 = tl.load(wig_ptr + e * 46 + (9 + j), mask=me, other=0.0)[:, None]
        w_m = tl.load(wig_ptr + e * 46 + (24 + j), mask=me, other=0.0)[:, None]
        w_p = tl.load(wig_ptr + e * 46 + (39 + j), mask=me, other=0.0)[:, None]
        xl3 += w_0 * hv; xl6 += w_m * hv; xl9 += w_p * hv
        if HAS_HKC:
            xlx3 += w_0 * xv; xlx6 += w_m * xv; xlx9 += w_p * xv
        if HAS_HGW:
            xl3 += tl.load(hgw_ptr + e * 46 + (9 + j), mask=me, other=0.0)[:, None] * xv
            xl6 += tl.load(hgw_ptr + e * 46 + (24 + j), mask=me, other=0.0)[:, None] * xv
            xl9 += tl.load(hgw_ptr + e * 46 + (39 + j), mask=me, other=0.0)[:, None] * xv

    xls_s = (xl0, xl1, xl2, xl3); gys_s = (gy0, gy1, gy2, gy3)
    for i in tl.static_range(4):
        xi_cb = xls_s[i] * cb[None, :]
        for o in tl.static_range(4):
            tl.store(gkc_ptr + e * 25 + (i * 4 + o), tl.sum(xi_cb * gys_s[o], axis=1), mask=me)
    xls_m = (xl4, xl5, xl6); xls_p = (xl7, xl8, xl9)
    gys_m = (gy4, gy5, gy6); gys_p = (gy7, gy8, gy9)
    for i in tl.static_range(3):
        xm_cb = xls_m[i] * cb[None, :]; xp_cb = xls_p[i] * cb[None, :]
        for o in tl.static_range(3):
            tl.store(gkc_ptr + e * 25 + (16 + i * 3 + o), tl.sum(xm_cb * gys_m[o] + xp_cb * gys_p[o], axis=1), mask=me)

    pcb_acc = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    xlxs_s = (xlx0, xlx1, xlx2, xlx3)
    for l in tl.static_range(4):
        raw0 = (
            tl.load(kc_ptr + e * 25 + (l * 4 + 0), mask=me, other=0.0)[:, None] * gy0
            + tl.load(kc_ptr + e * 25 + (l * 4 + 1), mask=me, other=0.0)[:, None] * gy1
            + tl.load(kc_ptr + e * 25 + (l * 4 + 2), mask=me, other=0.0)[:, None] * gy2
            + tl.load(kc_ptr + e * 25 + (l * 4 + 3), mask=me, other=0.0)[:, None] * gy3
        )
        pcb_acc += raw0 * xls_s[l]
        if HAS_HKC:
            hraw0 = (
                tl.load(hkc_ptr + e * 25 + (l * 4 + 0), mask=me, other=0.0)[:, None] * gy0
                + tl.load(hkc_ptr + e * 25 + (l * 4 + 1), mask=me, other=0.0)[:, None] * gy1
                + tl.load(hkc_ptr + e * 25 + (l * 4 + 2), mask=me, other=0.0)[:, None] * gy2
                + tl.load(hkc_ptr + e * 25 + (l * 4 + 3), mask=me, other=0.0)[:, None] * gy3
            )
            pcb_acc += hraw0 * xlxs_s[l]
    xlxs_m = (xlx4, xlx5, xlx6); xlxs_p = (xlx7, xlx8, xlx9)
    for l_idx in tl.static_range(3):
        k0 = tl.load(kc_ptr + e * 25 + (16 + l_idx * 3 + 0), mask=me, other=0.0)[:, None]
        k1 = tl.load(kc_ptr + e * 25 + (16 + l_idx * 3 + 1), mask=me, other=0.0)[:, None]
        k2 = tl.load(kc_ptr + e * 25 + (16 + l_idx * 3 + 2), mask=me, other=0.0)[:, None]
        pcb_acc += (k0 * gy4 + k1 * gy5 + k2 * gy6) * xls_m[l_idx] + (k0 * gy7 + k1 * gy8 + k2 * gy9) * xls_p[l_idx]
        if HAS_HKC:
            hk0 = tl.load(hkc_ptr + e * 25 + (16 + l_idx * 3 + 0), mask=me, other=0.0)[:, None]
            hk1 = tl.load(hkc_ptr + e * 25 + (16 + l_idx * 3 + 1), mask=me, other=0.0)[:, None]
            hk2 = tl.load(hkc_ptr + e * 25 + (16 + l_idx * 3 + 2), mask=me, other=0.0)[:, None]
            pcb_acc += (hk0 * gy4 + hk1 * gy5 + hk2 * gy6) * xlxs_m[l_idx] + (hk0 * gy7 + hk1 * gy8 + hk2 * gy9) * xlxs_p[l_idx]
    tl.store(pcb_ptr + e[:, None] * 32 + c[None, :], pcb_acc, mask=me[:, None])


@triton.jit
def _bwd2_rot_only_helper(
    l: tl.constexpr, n_j: tl.constexpr, base: tl.constexpr, m_off: tl.constexpr, p_off: tl.constexpr,
    e, me, c, s, cb, x_ptr, x_sn, x_sd, hgx_ptr, h_sn, h_sd, wig_ptr, hgw_ptr, kc_ptr, hkc_ptr,
    gxe_ptr, gw_ptr, gy0, gy1, gy2, gy3, gy4, gy5, gy6, gy7, gy8, gy9,
    HAS_HGW: tl.constexpr, HAS_HKC: tl.constexpr, BLOCK_E: tl.constexpr,
):
    raw0 = (
        tl.load(kc_ptr + e * 25 + (l * 4 + 0), mask=me, other=0.0)[:, None] * gy0
        + tl.load(kc_ptr + e * 25 + (l * 4 + 1), mask=me, other=0.0)[:, None] * gy1
        + tl.load(kc_ptr + e * 25 + (l * 4 + 2), mask=me, other=0.0)[:, None] * gy2
        + tl.load(kc_ptr + e * 25 + (l * 4 + 3), mask=me, other=0.0)[:, None] * gy3
    )
    g0k = raw0 * cb[None, :]
    k0 = tl.load(kc_ptr + e * 25 + (16 + (l - 1) * 3 + 0), mask=me, other=0.0)[:, None]
    k1 = tl.load(kc_ptr + e * 25 + (16 + (l - 1) * 3 + 1), mask=me, other=0.0)[:, None]
    k2 = tl.load(kc_ptr + e * 25 + (16 + (l - 1) * 3 + 2), mask=me, other=0.0)[:, None]
    gmk = (k0 * gy4 + k1 * gy5 + k2 * gy6) * cb[None, :]
    gpk = (k0 * gy7 + k1 * gy8 + k2 * gy9) * cb[None, :]
    if HAS_HKC:
        hraw0 = (
            tl.load(hkc_ptr + e * 25 + (l * 4 + 0), mask=me, other=0.0)[:, None] * gy0
            + tl.load(hkc_ptr + e * 25 + (l * 4 + 1), mask=me, other=0.0)[:, None] * gy1
            + tl.load(hkc_ptr + e * 25 + (l * 4 + 2), mask=me, other=0.0)[:, None] * gy2
            + tl.load(hkc_ptr + e * 25 + (l * 4 + 3), mask=me, other=0.0)[:, None] * gy3
        )
        g0h = hraw0 * cb[None, :]
        hk0 = tl.load(hkc_ptr + e * 25 + (16 + (l - 1) * 3 + 0), mask=me, other=0.0)[:, None]
        hk1 = tl.load(hkc_ptr + e * 25 + (16 + (l - 1) * 3 + 1), mask=me, other=0.0)[:, None]
        hk2 = tl.load(hkc_ptr + e * 25 + (16 + (l - 1) * 3 + 2), mask=me, other=0.0)[:, None]
        gmh = (hk0 * gy4 + hk1 * gy5 + hk2 * gy6) * cb[None, :]
        gph = (hk0 * gy7 + hk1 * gy8 + hk2 * gy9) * cb[None, :]
    else:
        g0h = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
        gmh = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
        gph = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    for j in tl.static_range(n_j):
        col = base + j
        xv = tl.load(x_ptr + s[:, None] * x_sn + col * x_sd + c[None, :], mask=me[:, None], other=0.0)
        hv = tl.load(hgx_ptr + s[:, None] * h_sn + col * h_sd + c[None, :], mask=me[:, None], other=0.0)
        tl.store(gw_ptr + e * 46 + col, tl.sum(g0k * hv + g0h * xv, axis=1), mask=me)
        tl.store(gw_ptr + e * 46 + m_off + j, tl.sum(gmk * hv + gmh * xv, axis=1), mask=me)
        tl.store(gw_ptr + e * 46 + p_off + j, tl.sum(gpk * hv + gph * xv, axis=1), mask=me)
        gxr = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
        if HAS_HGW:
            gxr += tl.load(hgw_ptr + e * 46 + col, mask=me, other=0.0)[:, None] * g0k
            gxr += tl.load(hgw_ptr + e * 46 + m_off + j, mask=me, other=0.0)[:, None] * gmk
            gxr += tl.load(hgw_ptr + e * 46 + p_off + j, mask=me, other=0.0)[:, None] * gpk
        if HAS_HKC:
            gxr += tl.load(wig_ptr + e * 46 + col, mask=me, other=0.0)[:, None] * g0h
            gxr += tl.load(wig_ptr + e * 46 + m_off + j, mask=me, other=0.0)[:, None] * gmh
            gxr += tl.load(wig_ptr + e * 46 + p_off + j, mask=me, other=0.0)[:, None] * gph
        tl.store(gxe_ptr + e[:, None] * 512 + col * 32 + c[None, :], gxr, mask=me[:, None])


@triton.jit
def _rm_bwd2_rot_l3_r1_k(
    gu_ptr, gu1_ptr, x_ptr, hgx_ptr, src_ptr, wig_ptr, hgw_ptr, kc_ptr, hkc_ptr, cb_ptr,
    gxe_ptr, gw_ptr, n_edge, x_sn, x_sd, h_sn, h_sd,
    HAS_HGW: tl.constexpr, HAS_HKC: tl.constexpr, SPLIT_U: tl.constexpr, BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    e = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    me = e < n_edge
    c = tl.arange(0, 32)
    s = tl.load(src_ptr + e, mask=me, other=0)
    cb = tl.load(cb_ptr + c)

    M0: tl.constexpr = 128 if SPLIT_U else 320
    M1: tl.constexpr = 192 if SPLIT_U else 320
    U1_P = gu1_ptr if SPLIT_U else gu_ptr
    gy0 = tl.load(gu_ptr + e[:, None] * M0 + 0 * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy1 = tl.load(gu_ptr + e[:, None] * M0 + 1 * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy2 = tl.load(gu_ptr + e[:, None] * M0 + 2 * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy3 = tl.load(gu_ptr + e[:, None] * M0 + 3 * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy4 = tl.load(U1_P + e[:, None] * M1 + (0 if SPLIT_U else 4) * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy5 = tl.load(U1_P + e[:, None] * M1 + (1 if SPLIT_U else 5) * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy6 = tl.load(U1_P + e[:, None] * M1 + (2 if SPLIT_U else 6) * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy7 = tl.load(U1_P + e[:, None] * M1 + (3 if SPLIT_U else 7) * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy8 = tl.load(U1_P + e[:, None] * M1 + (4 if SPLIT_U else 8) * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy9 = tl.load(U1_P + e[:, None] * M1 + (5 if SPLIT_U else 9) * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)

    raw0_0 = (
        tl.load(kc_ptr + e * 25 + 0, mask=me, other=0.0)[:, None] * gy0
        + tl.load(kc_ptr + e * 25 + 1, mask=me, other=0.0)[:, None] * gy1
        + tl.load(kc_ptr + e * 25 + 2, mask=me, other=0.0)[:, None] * gy2
        + tl.load(kc_ptr + e * 25 + 3, mask=me, other=0.0)[:, None] * gy3
    )
    g0k_0 = raw0_0 * cb[None, :]
    if HAS_HKC:
        hraw0_0 = (
            tl.load(hkc_ptr + e * 25 + 0, mask=me, other=0.0)[:, None] * gy0
            + tl.load(hkc_ptr + e * 25 + 1, mask=me, other=0.0)[:, None] * gy1
            + tl.load(hkc_ptr + e * 25 + 2, mask=me, other=0.0)[:, None] * gy2
            + tl.load(hkc_ptr + e * 25 + 3, mask=me, other=0.0)[:, None] * gy3
        )
        g0h_0 = hraw0_0 * cb[None, :]
    else:
        g0h_0 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    x0 = tl.load(x_ptr + s[:, None] * x_sn + 0 * x_sd + c[None, :], mask=me[:, None], other=0.0)
    hx0 = tl.load(hgx_ptr + s[:, None] * h_sn + 0 * h_sd + c[None, :], mask=me[:, None], other=0.0)
    tl.store(gw_ptr + e * 46 + 0, tl.sum(g0k_0 * hx0 + g0h_0 * x0, axis=1), mask=me)
    gxr0 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    if HAS_HGW: gxr0 += tl.load(hgw_ptr + e * 46 + 0, mask=me, other=0.0)[:, None] * g0k_0
    if HAS_HKC: gxr0 += tl.load(wig_ptr + e * 46 + 0, mask=me, other=0.0)[:, None] * g0h_0
    tl.store(gxe_ptr + e[:, None] * 512 + 0 * 32 + c[None, :], gxr0, mask=me[:, None])

    _bwd2_rot_only_helper(1, 3, 1, 16, 31, e, me, c, s, cb, x_ptr, x_sn, x_sd, hgx_ptr, h_sn, h_sd, wig_ptr, hgw_ptr, kc_ptr, hkc_ptr,
                          gxe_ptr, gw_ptr, gy0, gy1, gy2, gy3, gy4, gy5, gy6, gy7, gy8, gy9, HAS_HGW, HAS_HKC, BLOCK_E)
    _bwd2_rot_only_helper(2, 5, 4, 19, 34, e, me, c, s, cb, x_ptr, x_sn, x_sd, hgx_ptr, h_sn, h_sd, wig_ptr, hgw_ptr, kc_ptr, hkc_ptr,
                          gxe_ptr, gw_ptr, gy0, gy1, gy2, gy3, gy4, gy5, gy6, gy7, gy8, gy9, HAS_HGW, HAS_HKC, BLOCK_E)
    _bwd2_rot_only_helper(3, 7, 9, 24, 39, e, me, c, s, cb, x_ptr, x_sn, x_sd, hgx_ptr, h_sn, h_sd, wig_ptr, hgw_ptr, kc_ptr, hkc_ptr,
                          gxe_ptr, gw_ptr, gy0, gy1, gy2, gy3, gy4, gy5, gy6, gy7, gy8, gy9, HAS_HGW, HAS_HKC, BLOCK_E)


def rm_bwd2_l3_r1(gu, x, hgx, src, wig, hgw, kc, hkc, cb, gxe, gw, gkc, pcb, gu1=None) -> None:
    """Launch split Triton rotate-mix bwd2 (mix + rot) for L=3, rank=1, n_focus=1, cf=32."""
    n_edge = src.shape[0]
    if n_edge == 0:
        return
    be = 8
    grid = (triton.cdiv(n_edge, be),)
    hw = hgw if hgw is not None else wig
    hk = hkc if hkc is not None else kc
    has_hgw = hgw is not None
    has_hkc = hkc is not None
    split_u = gu1 is not None
    gu1_arg = gu1 if split_u else gu
    _rm_bwd2_mix_l3_r1_k[grid](
        gu, gu1_arg, x, hgx, src, wig, hw, kc, hk, cb, gkc, pcb,
        n_edge, x.stride(0), x.stride(1), hgx.stride(0), hgx.stride(1),
        HAS_HGW=has_hgw, HAS_HKC=has_hkc, SPLIT_U=split_u, BLOCK_E=be, num_warps=4,
    )
    _rm_bwd2_rot_l3_r1_k[grid](
        gu, gu1_arg, x, hgx, src, wig, hw, kc, hk, cb, gxe, gw,
        n_edge, x.stride(0), x.stride(1), hgx.stride(0), hgx.stride(1),
        HAS_HGW=has_hgw, HAS_HKC=has_hkc, SPLIT_U=split_u, BLOCK_E=be, num_warps=4,
    )


@triton.jit
def _sum_e32_s1_k(x_ptr, part_ptr, n_edge, BLOCK_E: tl.constexpr):
    pid = tl.program_id(0)
    e = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    me = e < n_edge
    c = tl.arange(0, 32)
    v = tl.load(x_ptr + e[:, None] * 32 + c[None, :], mask=me[:, None], other=0.0)
    tl.store(part_ptr + pid * 32 + c, tl.sum(v, axis=0))


@triton.jit
def _sum_e32_s2_k(part_ptr, out_ptr, n_parts, BLOCK_P: tl.constexpr):
    c = tl.arange(0, 32)
    acc = tl.zeros((32,), dtype=tl.float32)
    for p in range(0, n_parts, BLOCK_P):
        idx = p + tl.arange(0, BLOCK_P)
        mp = idx < n_parts
        v = tl.load(part_ptr + idx[:, None] * 32 + c[None, :], mask=mp[:, None], other=0.0)
        acc += tl.sum(v, axis=0)
    tl.store(out_ptr + c, acc)


def sum_e32(pcb, out_shape) -> torch.Tensor:
    """Fast 2-stage Triton sum over dim=0 for (E, ..., 32) float32 tensors."""
    return sum_e_cw(pcb, out_shape, 32)


@triton.jit
def _sum_ecw_s1_k(x_ptr, part_ptr, n_edge, CW: tl.constexpr, BLOCK_E: tl.constexpr):
    pid = tl.program_id(0)
    e = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    me = e < n_edge
    c = tl.arange(0, CW)
    v = tl.load(x_ptr + e[:, None] * CW + c[None, :], mask=me[:, None], other=0.0)
    tl.store(part_ptr + pid * CW + c, tl.sum(v, axis=0))


@triton.jit
def _sum_ecw_s2_k(part_ptr, out_ptr, n_parts, CW: tl.constexpr, BLOCK_P: tl.constexpr):
    c = tl.arange(0, CW)
    acc = tl.zeros((CW,), dtype=tl.float32)
    for p in range(0, n_parts, BLOCK_P):
        idx = p + tl.arange(0, BLOCK_P)
        mp = idx < n_parts
        v = tl.load(part_ptr + idx[:, None] * CW + c[None, :], mask=mp[:, None], other=0.0)
        acc += tl.sum(v, axis=0)
    tl.store(out_ptr + c, acc)


def sum_e_cw(pcb, out_shape, cw: int) -> torch.Tensor:
    """Fast 2-stage Triton sum over dim=0 for (E, ..., CW) float32 tensors (CW=32 or 64)."""
    n_edge = pcb.shape[0]
    out = torch.empty(out_shape, device=pcb.device, dtype=torch.float32)
    if n_edge == 0:
        out.zero_()
        return out
    be = 1024 if cw == 32 else 512
    n_parts = triton.cdiv(n_edge, be)
    part = torch.empty((n_parts, cw), device=pcb.device, dtype=torch.float32)
    _sum_ecw_s1_k[(n_parts,)](pcb, part, n_edge, CW=cw, BLOCK_E=be, num_warps=4)
    _sum_ecw_s2_k[(1,)](part, out, n_parts, CW=cw, BLOCK_P=256, num_warps=4)
    return out


@triton.jit
def _rm_fwd_bf16_gen_k(
    x_ptr, src_ptr, wig_ptr, kc_ptr, cb_ptr, u_ptr, u1_ptr,
    n_edge, x_sn, x_sd,
    L: tl.constexpr, CF: tl.constexpr, SPLIT_U: tl.constexpr, BLOCK_E: tl.constexpr,
):
    RED: tl.constexpr = 3 * L + 1
    NS0: tl.constexpr = L + 1
    DIM: tl.constexpr = NS0 * NS0
    NW: tl.constexpr = 3 * DIM - 2
    KC_S: tl.constexpr = NS0 * NS0 + L * L
    ROW_W: tl.constexpr = RED * CF

    pid = tl.program_id(0)
    e = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    me = e < n_edge
    c = tl.arange(0, CF)
    s = tl.load(src_ptr + e, mask=me, other=0)
    cb = tl.load(cb_ptr + c)

    x0 = tl.load(x_ptr + s[:, None] * x_sn + 0 * x_sd + c[None, :], mask=me[:, None], other=0.0)
    xl0 = tl.load(wig_ptr + e * NW + 0, mask=me, other=0.0)[:, None] * x0

    xl1 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    xl_m1 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    xl_p1 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    for j in tl.static_range(3):
        xv = tl.load(x_ptr + s[:, None] * x_sn + (1 + j) * x_sd + c[None, :], mask=me[:, None], other=0.0)
        xl1 += tl.load(wig_ptr + e * NW + (1 + j), mask=me, other=0.0)[:, None] * xv
        xl_m1 += tl.load(wig_ptr + e * NW + (DIM + j), mask=me, other=0.0)[:, None] * xv
        xl_p1 += tl.load(wig_ptr + e * NW + (2 * DIM - 1 + j), mask=me, other=0.0)[:, None] * xv

    xl2 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    xl_m2 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    xl_p2 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    for j in tl.static_range(5):
        xv = tl.load(x_ptr + s[:, None] * x_sn + (4 + j) * x_sd + c[None, :], mask=me[:, None], other=0.0)
        xl2 += tl.load(wig_ptr + e * NW + (4 + j), mask=me, other=0.0)[:, None] * xv
        xl_m2 += tl.load(wig_ptr + e * NW + (DIM + 3 + j), mask=me, other=0.0)[:, None] * xv
        xl_p2 += tl.load(wig_ptr + e * NW + (2 * DIM + 2 + j), mask=me, other=0.0)[:, None] * xv

    xl0c = xl0 * cb[None, :]; xl1c = xl1 * cb[None, :]; xl2c = xl2 * cb[None, :]
    xl_m1c = xl_m1 * cb[None, :]; xl_m2c = xl_m2 * cb[None, :]
    xl_p1c = xl_p1 * cb[None, :]; xl_p2c = xl_p2 * cb[None, :]

    if L == 2:
        M0: tl.constexpr = (L + 1) * CF if SPLIT_U else ROW_W
        M1: tl.constexpr = (2 * L) * CF if SPLIT_U else ROW_W
        for o in tl.static_range(3):
            u = (
                tl.load(kc_ptr + e * KC_S + (0 * 3 + o), mask=me, other=0.0)[:, None] * xl0c
                + tl.load(kc_ptr + e * KC_S + (1 * 3 + o), mask=me, other=0.0)[:, None] * xl1c
                + tl.load(kc_ptr + e * KC_S + (2 * 3 + o), mask=me, other=0.0)[:, None] * xl2c
            )
            tl.store(u_ptr + e[:, None] * M0 + o * CF + c[None, :], u.to(tl.bfloat16), mask=me[:, None])
        for o in tl.static_range(2):
            k0 = tl.load(kc_ptr + e * KC_S + (9 + 0 * 2 + o), mask=me, other=0.0)[:, None]
            k1 = tl.load(kc_ptr + e * KC_S + (9 + 1 * 2 + o), mask=me, other=0.0)[:, None]
            tl.store((u1_ptr if SPLIT_U else u_ptr) + e[:, None] * M1 + (o if SPLIT_U else (3 + o)) * CF + c[None, :], (k0 * xl_m1c + k1 * xl_m2c).to(tl.bfloat16), mask=me[:, None])
            tl.store((u1_ptr if SPLIT_U else u_ptr) + e[:, None] * M1 + ((2 + o) if SPLIT_U else (5 + o)) * CF + c[None, :], (k0 * xl_p1c + k1 * xl_p2c).to(tl.bfloat16), mask=me[:, None])
    else:
        M0: tl.constexpr = (L + 1) * CF if SPLIT_U else ROW_W
        M1: tl.constexpr = (2 * L) * CF if SPLIT_U else ROW_W
        xl3 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
        xl_m3 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
        xl_p3 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
        for j in tl.static_range(7):
            xv = tl.load(x_ptr + s[:, None] * x_sn + (9 + j) * x_sd + c[None, :], mask=me[:, None], other=0.0)
            xl3 += tl.load(wig_ptr + e * NW + (9 + j), mask=me, other=0.0)[:, None] * xv
            xl_m3 += tl.load(wig_ptr + e * NW + (DIM + 8 + j), mask=me, other=0.0)[:, None] * xv
            xl_p3 += tl.load(wig_ptr + e * NW + (2 * DIM + 7 + j), mask=me, other=0.0)[:, None] * xv
        xl3c = xl3 * cb[None, :]; xl_m3c = xl_m3 * cb[None, :]; xl_p3c = xl_p3 * cb[None, :]
        for o in tl.static_range(4):
            u = (
                tl.load(kc_ptr + e * KC_S + (0 * 4 + o), mask=me, other=0.0)[:, None] * xl0c
                + tl.load(kc_ptr + e * KC_S + (1 * 4 + o), mask=me, other=0.0)[:, None] * xl1c
                + tl.load(kc_ptr + e * KC_S + (2 * 4 + o), mask=me, other=0.0)[:, None] * xl2c
                + tl.load(kc_ptr + e * KC_S + (3 * 4 + o), mask=me, other=0.0)[:, None] * xl3c
            )
            tl.store(u_ptr + e[:, None] * M0 + o * CF + c[None, :], u.to(tl.bfloat16), mask=me[:, None])
        for o in tl.static_range(3):
            k0 = tl.load(kc_ptr + e * KC_S + (16 + 0 * 3 + o), mask=me, other=0.0)[:, None]
            k1 = tl.load(kc_ptr + e * KC_S + (16 + 1 * 3 + o), mask=me, other=0.0)[:, None]
            k2 = tl.load(kc_ptr + e * KC_S + (16 + 2 * 3 + o), mask=me, other=0.0)[:, None]
            tl.store((u1_ptr if SPLIT_U else u_ptr) + e[:, None] * M1 + (o if SPLIT_U else (4 + o)) * CF + c[None, :], (k0 * xl_m1c + k1 * xl_m2c + k2 * xl_m3c).to(tl.bfloat16), mask=me[:, None])
            tl.store((u1_ptr if SPLIT_U else u_ptr) + e[:, None] * M1 + ((3 + o) if SPLIT_U else (7 + o)) * CF + c[None, :], (k0 * xl_p1c + k1 * xl_p2c + k2 * xl_p3c).to(tl.bfloat16), mask=me[:, None])


def rm_fwd_r1_bf16(x, src, wig, kc, cb, u_bf16, lmax: int, cf: int, u1_bf16=None) -> None:
    """Launch Triton rotate-mix forward emitting bfloat16 directly for L in (2,3), rank=1, n_focus=1, cf in (32,64)."""
    n_edge = src.shape[0]
    if n_edge == 0:
        return
    if lmax == 3 and cf == 32:
        rm_fwd_l3_r1_bf16(x, src, wig, kc, cb, u_bf16, u1_bf16=u1_bf16)
        return
    split_u = u1_bf16 is not None
    be = 4
    _rm_fwd_bf16_gen_k[(triton.cdiv(n_edge, be),)](
        x, src, wig, kc, cb, u_bf16, u1_bf16 if split_u else u_bf16,
        n_edge, x.stride(0), x.stride(1),
        L=lmax, CF=cf, SPLIT_U=split_u, BLOCK_E=be, num_warps=4,
    )


@triton.jit
def _bwd_l_gen_helper(
    l: tl.constexpr, n_j: tl.constexpr, base: tl.constexpr, m_off: tl.constexpr, p_off: tl.constexpr,
    L: tl.constexpr, CF: tl.constexpr, DIM: tl.constexpr, NW: tl.constexpr, KC_S: tl.constexpr,
    e, me, c, s, cb, x_ptr, x_sn, x_sd, wig_ptr, kc_ptr, gxe_ptr, gw_ptr,
    xl_s, xl_m, xl_p, gy_s0, gy_s1, gy_s2, gy_s3, gy_m0, gy_m1, gy_m2, gy_p0, gy_p1, gy_p2,
    pcb_acc, BLOCK_E: tl.constexpr, COMPUTE_GW: tl.constexpr = True,
):
    NS0: tl.constexpr = L + 1
    raw0 = (
        tl.load(kc_ptr + e * KC_S + (l * NS0 + 0), mask=me, other=0.0)[:, None] * gy_s0
        + tl.load(kc_ptr + e * KC_S + (l * NS0 + 1), mask=me, other=0.0)[:, None] * gy_s1
        + tl.load(kc_ptr + e * KC_S + (l * NS0 + 2), mask=me, other=0.0)[:, None] * gy_s2
    )
    if L == 3:
        raw0 += tl.load(kc_ptr + e * KC_S + (l * NS0 + 3), mask=me, other=0.0)[:, None] * gy_s3
    pcb_acc += raw0 * xl_s
    g0v = raw0 * cb[None, :]

    k0 = tl.load(kc_ptr + e * KC_S + (NS0 * NS0 + (l - 1) * L + 0), mask=me, other=0.0)[:, None]
    k1 = tl.load(kc_ptr + e * KC_S + (NS0 * NS0 + (l - 1) * L + 1), mask=me, other=0.0)[:, None]
    rawm = k0 * gy_m0 + k1 * gy_m1
    rawp = k0 * gy_p0 + k1 * gy_p1
    if L == 3:
        k2 = tl.load(kc_ptr + e * KC_S + (NS0 * NS0 + (l - 1) * L + 2), mask=me, other=0.0)[:, None]
        rawm += k2 * gy_m2
        rawp += k2 * gy_p2
    pcb_acc += rawm * xl_m + rawp * xl_p
    gmv = rawm * cb[None, :]
    gpv = rawp * cb[None, :]

    for j in tl.static_range(n_j):
        col = base + j
        xv = tl.load(x_ptr + s[:, None] * x_sn + col * x_sd + c[None, :], mask=me[:, None], other=0.0)
        w_0 = tl.load(wig_ptr + e * NW + col, mask=me, other=0.0)
        w_m = tl.load(wig_ptr + e * NW + m_off + j, mask=me, other=0.0)
        w_p = tl.load(wig_ptr + e * NW + p_off + j, mask=me, other=0.0)
        gxr = w_0[:, None] * g0v + w_m[:, None] * gmv + w_p[:, None] * gpv
        tl.store(gxe_ptr + e[:, None] * (DIM * CF) + col * CF + c[None, :], gxr, mask=me[:, None])
        if COMPUTE_GW:
            tl.store(gw_ptr + e * NW + col, tl.sum(g0v * xv, axis=1), mask=me)
            tl.store(gw_ptr + e * NW + m_off + j, tl.sum(gmv * xv, axis=1), mask=me)
            tl.store(gw_ptr + e * NW + p_off + j, tl.sum(gpv * xv, axis=1), mask=me)
    return pcb_acc


@triton.jit
def _rm_bwd_gen_k(
    gu_ptr, gu1_ptr, x_ptr, src_ptr, wig_ptr, kc_ptr, cb_ptr,
    gxe_ptr, gw_ptr, gkc_ptr, pcb_ptr,
    n_edge, x_sn, x_sd,
    L: tl.constexpr, CF: tl.constexpr, SPLIT_U: tl.constexpr, BLOCK_E: tl.constexpr,
    COMPUTE_GW: tl.constexpr = True,
):
    NS0: tl.constexpr = L + 1
    RED: tl.constexpr = 3 * L + 1
    DIM: tl.constexpr = NS0 * NS0
    NW: tl.constexpr = 3 * DIM - 2
    KC_S: tl.constexpr = NS0 * NS0 + L * L
    ROW_W: tl.constexpr = RED * CF

    pid = tl.program_id(0)
    e = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    me = e < n_edge
    c = tl.arange(0, CF)
    s = tl.load(src_ptr + e, mask=me, other=0)
    cb = tl.load(cb_ptr + c)

    x0 = tl.load(x_ptr + s[:, None] * x_sn + 0 * x_sd + c[None, :], mask=me[:, None], other=0.0)
    w0 = tl.load(wig_ptr + e * NW + 0, mask=me, other=0.0)
    xl0 = w0[:, None] * x0

    xl1 = tl.zeros((BLOCK_E, CF), dtype=tl.float32); xlm1 = tl.zeros((BLOCK_E, CF), dtype=tl.float32); xlp1 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    for j in tl.static_range(3):
        xv = tl.load(x_ptr + s[:, None] * x_sn + (1 + j) * x_sd + c[None, :], mask=me[:, None], other=0.0)
        xl1 += tl.load(wig_ptr + e * NW + (1 + j), mask=me, other=0.0)[:, None] * xv
        xlm1 += tl.load(wig_ptr + e * NW + (DIM + j), mask=me, other=0.0)[:, None] * xv
        xlp1 += tl.load(wig_ptr + e * NW + (2 * DIM - 1 + j), mask=me, other=0.0)[:, None] * xv

    xl2 = tl.zeros((BLOCK_E, CF), dtype=tl.float32); xlm2 = tl.zeros((BLOCK_E, CF), dtype=tl.float32); xlp2 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    for j in tl.static_range(5):
        xv = tl.load(x_ptr + s[:, None] * x_sn + (4 + j) * x_sd + c[None, :], mask=me[:, None], other=0.0)
        xl2 += tl.load(wig_ptr + e * NW + (4 + j), mask=me, other=0.0)[:, None] * xv
        xlm2 += tl.load(wig_ptr + e * NW + (DIM + 3 + j), mask=me, other=0.0)[:, None] * xv
        xlp2 += tl.load(wig_ptr + e * NW + (2 * DIM + 2 + j), mask=me, other=0.0)[:, None] * xv

    M0: tl.constexpr = NS0 * CF if SPLIT_U else ROW_W
    M1: tl.constexpr = (2 * L) * CF if SPLIT_U else ROW_W
    U1_P = gu1_ptr if SPLIT_U else gu_ptr
    gy_s0 = tl.load(gu_ptr + e[:, None] * M0 + 0 * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_s1 = tl.load(gu_ptr + e[:, None] * M0 + 1 * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_s2 = tl.load(gu_ptr + e[:, None] * M0 + 2 * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_s3 = tl.load(gu_ptr + e[:, None] * M0 + 3 * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32) if L == 3 else tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    gy_m0 = tl.load(U1_P + e[:, None] * M1 + (0 if SPLIT_U else NS0 + 0) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_m1 = tl.load(U1_P + e[:, None] * M1 + (1 if SPLIT_U else NS0 + 1) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_m2 = tl.load(U1_P + e[:, None] * M1 + (2 if SPLIT_U else NS0 + 2) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32) if L == 3 else tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    gy_p0 = tl.load(U1_P + e[:, None] * M1 + (L + 0 if SPLIT_U else NS0 + L + 0) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_p1 = tl.load(U1_P + e[:, None] * M1 + (L + 1 if SPLIT_U else NS0 + L + 1) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_p2 = tl.load(U1_P + e[:, None] * M1 + (L + 2 if SPLIT_U else NS0 + L + 2) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32) if L == 3 else tl.zeros((BLOCK_E, CF), dtype=tl.float32)

    if L == 2:
        xls_s = (xl0, xl1, xl2); gys_s = (gy_s0, gy_s1, gy_s2)
        for i in tl.static_range(3):
            xi_cb = xls_s[i] * cb[None, :]
            for o in tl.static_range(3):
                tl.store(gkc_ptr + e * KC_S + (i * 3 + o), tl.sum(xi_cb * gys_s[o], axis=1), mask=me)
        xls_m = (xlm1, xlm2); xls_p = (xlp1, xlp2)
        gys_m = (gy_m0, gy_m1); gys_p = (gy_p0, gy_p1)
        for i in tl.static_range(2):
            xm_cb = xls_m[i] * cb[None, :]; xp_cb = xls_p[i] * cb[None, :]
            for o in tl.static_range(2):
                tl.store(gkc_ptr + e * KC_S + (9 + i * 2 + o), tl.sum(xm_cb * gys_m[o] + xp_cb * gys_p[o], axis=1), mask=me)
        pcb_acc = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
        raw0_0 = (
            tl.load(kc_ptr + e * KC_S + 0, mask=me, other=0.0)[:, None] * gy_s0
            + tl.load(kc_ptr + e * KC_S + 1, mask=me, other=0.0)[:, None] * gy_s1
            + tl.load(kc_ptr + e * KC_S + 2, mask=me, other=0.0)[:, None] * gy_s2
        )
        pcb_acc += raw0_0 * xl0
        g0_0 = raw0_0 * cb[None, :]
        tl.store(gxe_ptr + e[:, None] * (DIM * CF) + 0 * CF + c[None, :], w0[:, None] * g0_0, mask=me[:, None])
        if COMPUTE_GW:
            tl.store(gw_ptr + e * NW + 0, tl.sum(g0_0 * x0, axis=1), mask=me)
        pcb_acc = _bwd_l_gen_helper(1, 3, 1, DIM, 2 * DIM - 1, L, CF, DIM, NW, KC_S, e, me, c, s, cb, x_ptr, x_sn, x_sd, wig_ptr, kc_ptr, gxe_ptr, gw_ptr,
                                    xl1, xlm1, xlp1, gy_s0, gy_s1, gy_s2, gy_s3, gy_m0, gy_m1, gy_m2, gy_p0, gy_p1, gy_p2, pcb_acc, BLOCK_E, COMPUTE_GW)
        pcb_acc = _bwd_l_gen_helper(2, 5, 4, DIM + 3, 2 * DIM + 2, L, CF, DIM, NW, KC_S, e, me, c, s, cb, x_ptr, x_sn, x_sd, wig_ptr, kc_ptr, gxe_ptr, gw_ptr,
                                    xl2, xlm2, xlp2, gy_s0, gy_s1, gy_s2, gy_s3, gy_m0, gy_m1, gy_m2, gy_p0, gy_p1, gy_p2, pcb_acc, BLOCK_E, COMPUTE_GW)
        tl.store(pcb_ptr + e[:, None] * CF + c[None, :], pcb_acc, mask=me[:, None])
    else:
        xl3 = tl.zeros((BLOCK_E, CF), dtype=tl.float32); xlm3 = tl.zeros((BLOCK_E, CF), dtype=tl.float32); xlp3 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
        for j in tl.static_range(7):
            xv = tl.load(x_ptr + s[:, None] * x_sn + (9 + j) * x_sd + c[None, :], mask=me[:, None], other=0.0)
            xl3 += tl.load(wig_ptr + e * NW + (9 + j), mask=me, other=0.0)[:, None] * xv
            xlm3 += tl.load(wig_ptr + e * NW + (DIM + 8 + j), mask=me, other=0.0)[:, None] * xv
            xlp3 += tl.load(wig_ptr + e * NW + (2 * DIM + 7 + j), mask=me, other=0.0)[:, None] * xv
        xls_s = (xl0, xl1, xl2, xl3); gys_s = (gy_s0, gy_s1, gy_s2, gy_s3)
        for i in tl.static_range(4):
            xi_cb = xls_s[i] * cb[None, :]
            for o in tl.static_range(4):
                tl.store(gkc_ptr + e * KC_S + (i * 4 + o), tl.sum(xi_cb * gys_s[o], axis=1), mask=me)
        xls_m = (xlm1, xlm2, xlm3); xls_p = (xlp1, xlp2, xlp3)
        gys_m = (gy_m0, gy_m1, gy_m2); gys_p = (gy_p0, gy_p1, gy_p2)
        for i in tl.static_range(3):
            xm_cb = xls_m[i] * cb[None, :]; xp_cb = xls_p[i] * cb[None, :]
            for o in tl.static_range(3):
                tl.store(gkc_ptr + e * KC_S + (16 + i * 3 + o), tl.sum(xm_cb * gys_m[o] + xp_cb * gys_p[o], axis=1), mask=me)
        pcb_acc = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
        raw0_0 = (
            tl.load(kc_ptr + e * KC_S + 0, mask=me, other=0.0)[:, None] * gy_s0
            + tl.load(kc_ptr + e * KC_S + 1, mask=me, other=0.0)[:, None] * gy_s1
            + tl.load(kc_ptr + e * KC_S + 2, mask=me, other=0.0)[:, None] * gy_s2
            + tl.load(kc_ptr + e * KC_S + 3, mask=me, other=0.0)[:, None] * gy_s3
        )
        pcb_acc += raw0_0 * xl0
        g0_0 = raw0_0 * cb[None, :]
        tl.store(gxe_ptr + e[:, None] * (DIM * CF) + 0 * CF + c[None, :], w0[:, None] * g0_0, mask=me[:, None])
        if COMPUTE_GW:
            tl.store(gw_ptr + e * NW + 0, tl.sum(g0_0 * x0, axis=1), mask=me)
        pcb_acc = _bwd_l_gen_helper(1, 3, 1, DIM, 2 * DIM - 1, L, CF, DIM, NW, KC_S, e, me, c, s, cb, x_ptr, x_sn, x_sd, wig_ptr, kc_ptr, gxe_ptr, gw_ptr,
                                    xl1, xlm1, xlp1, gy_s0, gy_s1, gy_s2, gy_s3, gy_m0, gy_m1, gy_m2, gy_p0, gy_p1, gy_p2, pcb_acc, BLOCK_E, COMPUTE_GW)
        pcb_acc = _bwd_l_gen_helper(2, 5, 4, DIM + 3, 2 * DIM + 2, L, CF, DIM, NW, KC_S, e, me, c, s, cb, x_ptr, x_sn, x_sd, wig_ptr, kc_ptr, gxe_ptr, gw_ptr,
                                    xl2, xlm2, xlp2, gy_s0, gy_s1, gy_s2, gy_s3, gy_m0, gy_m1, gy_m2, gy_p0, gy_p1, gy_p2, pcb_acc, BLOCK_E, COMPUTE_GW)
        pcb_acc = _bwd_l_gen_helper(3, 7, 9, DIM + 8, 2 * DIM + 7, L, CF, DIM, NW, KC_S, e, me, c, s, cb, x_ptr, x_sn, x_sd, wig_ptr, kc_ptr, gxe_ptr, gw_ptr,
                                    xl3, xlm3, xlp3, gy_s0, gy_s1, gy_s2, gy_s3, gy_m0, gy_m1, gy_m2, gy_p0, gy_p1, gy_p2, pcb_acc, BLOCK_E)
        tl.store(pcb_ptr + e[:, None] * CF + c[None, :], pcb_acc, mask=me[:, None])


@triton.jit
def _rm_bwd_mix_gen_k(
    gu_ptr, gu1_ptr, x_ptr, src_ptr, wig_ptr, kc_ptr, cb_ptr,
    gkc_ptr, pcb_ptr, n_edge, x_sn, x_sd,
    L: tl.constexpr, CF: tl.constexpr, SPLIT_U: tl.constexpr, BLOCK_E: tl.constexpr,
):
    NS0: tl.constexpr = L + 1; RED: tl.constexpr = 3 * L + 1; DIM: tl.constexpr = NS0 * NS0
    NW: tl.constexpr = 3 * DIM - 2; KC_S: tl.constexpr = NS0 * NS0 + L * L; ROW_W: tl.constexpr = RED * CF
    pid = tl.program_id(0); e = pid * BLOCK_E + tl.arange(0, BLOCK_E); me = e < n_edge; c = tl.arange(0, CF)
    s = tl.load(src_ptr + e, mask=me, other=0); cb = tl.load(cb_ptr + c)

    M0: tl.constexpr = NS0 * CF if SPLIT_U else ROW_W
    M1: tl.constexpr = (2 * L) * CF if SPLIT_U else ROW_W
    U1_P = gu1_ptr if SPLIT_U else gu_ptr
    gy_s0 = tl.load(gu_ptr + e[:, None] * M0 + 0 * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_s1 = tl.load(gu_ptr + e[:, None] * M0 + 1 * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_s2 = tl.load(gu_ptr + e[:, None] * M0 + 2 * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_s3 = tl.load(gu_ptr + e[:, None] * M0 + 3 * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32) if L == 3 else tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    gy_m0 = tl.load(U1_P + e[:, None] * M1 + (0 if SPLIT_U else NS0 + 0) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_m1 = tl.load(U1_P + e[:, None] * M1 + (1 if SPLIT_U else NS0 + 1) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_m2 = tl.load(U1_P + e[:, None] * M1 + (2 if SPLIT_U else NS0 + 2) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32) if L == 3 else tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    gy_p0 = tl.load(U1_P + e[:, None] * M1 + (L + 0 if SPLIT_U else NS0 + L + 0) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_p1 = tl.load(U1_P + e[:, None] * M1 + (L + 1 if SPLIT_U else NS0 + L + 1) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_p2 = tl.load(U1_P + e[:, None] * M1 + (L + 2 if SPLIT_U else NS0 + L + 2) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32) if L == 3 else tl.zeros((BLOCK_E, CF), dtype=tl.float32)

    x0 = tl.load(x_ptr + s[:, None] * x_sn + 0 * x_sd + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    xl0 = tl.load(wig_ptr + e * NW + 0, mask=me, other=0.0)[:, None] * x0

    xl1 = tl.zeros((BLOCK_E, CF), dtype=tl.float32); xlm1 = tl.zeros((BLOCK_E, CF), dtype=tl.float32); xlp1 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    for j in tl.static_range(3):
        xv = tl.load(x_ptr + s[:, None] * x_sn + (1 + j) * x_sd + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
        xl1 += tl.load(wig_ptr + e * NW + (1 + j), mask=me, other=0.0)[:, None] * xv
        xlm1 += tl.load(wig_ptr + e * NW + (DIM + j), mask=me, other=0.0)[:, None] * xv
        xlp1 += tl.load(wig_ptr + e * NW + (2 * DIM - 1 + j), mask=me, other=0.0)[:, None] * xv

    xl2 = tl.zeros((BLOCK_E, CF), dtype=tl.float32); xlm2 = tl.zeros((BLOCK_E, CF), dtype=tl.float32); xlp2 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    for j in tl.static_range(5):
        xv = tl.load(x_ptr + s[:, None] * x_sn + (4 + j) * x_sd + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
        xl2 += tl.load(wig_ptr + e * NW + (4 + j), mask=me, other=0.0)[:, None] * xv
        xlm2 += tl.load(wig_ptr + e * NW + (DIM + 3 + j), mask=me, other=0.0)[:, None] * xv
        xlp2 += tl.load(wig_ptr + e * NW + (2 * DIM + 2 + j), mask=me, other=0.0)[:, None] * xv

    if L == 2:
        xls_s = (xl0, xl1, xl2); gys_s = (gy_s0, gy_s1, gy_s2)
        for i in tl.static_range(3):
            xi_cb = xls_s[i] * cb[None, :]
            for o in tl.static_range(3):
                tl.store(gkc_ptr + e * KC_S + (i * 3 + o), tl.sum(xi_cb * gys_s[o], axis=1), mask=me)
        xls_m = (xlm1, xlm2); xls_p = (xlp1, xlp2)
        gys_m = (gy_m0, gy_m1); gys_p = (gy_p0, gy_p1)
        for i in tl.static_range(2):
            xm_cb = xls_m[i] * cb[None, :]; xp_cb = xls_p[i] * cb[None, :]
            for o in tl.static_range(2):
                tl.store(gkc_ptr + e * KC_S + (9 + i * 2 + o), tl.sum(xm_cb * gys_m[o] + xp_cb * gys_p[o], axis=1), mask=me)
        pcb_acc = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
        for l in tl.static_range(3):
            raw0 = (tl.load(kc_ptr + e * KC_S + (l * 3 + 0), mask=me, other=0.0)[:, None] * gy_s0
                    + tl.load(kc_ptr + e * KC_S + (l * 3 + 1), mask=me, other=0.0)[:, None] * gy_s1
                    + tl.load(kc_ptr + e * KC_S + (l * 3 + 2), mask=me, other=0.0)[:, None] * gy_s2)
            pcb_acc += raw0 * xls_s[l]
        for l_idx in tl.static_range(2):
            k0 = tl.load(kc_ptr + e * KC_S + (9 + l_idx * 2 + 0), mask=me, other=0.0)[:, None]
            k1 = tl.load(kc_ptr + e * KC_S + (9 + l_idx * 2 + 1), mask=me, other=0.0)[:, None]
            pcb_acc += (k0 * gy_m0 + k1 * gy_m1) * xls_m[l_idx] + (k0 * gy_p0 + k1 * gy_p1) * xls_p[l_idx]
        tl.store(pcb_ptr + e[:, None] * CF + c[None, :], pcb_acc, mask=me[:, None])
    else:
        xl3 = tl.zeros((BLOCK_E, CF), dtype=tl.float32); xlm3 = tl.zeros((BLOCK_E, CF), dtype=tl.float32); xlp3 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
        for j in tl.static_range(7):
            xv = tl.load(x_ptr + s[:, None] * x_sn + (9 + j) * x_sd + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
            xl3 += tl.load(wig_ptr + e * NW + (9 + j), mask=me, other=0.0)[:, None] * xv
            xlm3 += tl.load(wig_ptr + e * NW + (DIM + 8 + j), mask=me, other=0.0)[:, None] * xv
            xlp3 += tl.load(wig_ptr + e * NW + (2 * DIM + 7 + j), mask=me, other=0.0)[:, None] * xv
        xls_s = (xl0, xl1, xl2, xl3); gys_s = (gy_s0, gy_s1, gy_s2, gy_s3)
        for i in tl.static_range(4):
            xi_cb = xls_s[i] * cb[None, :]
            for o in tl.static_range(4):
                tl.store(gkc_ptr + e * KC_S + (i * 4 + o), tl.sum(xi_cb * gys_s[o], axis=1), mask=me)
        xls_m = (xlm1, xlm2, xlm3); xls_p = (xlp1, xlp2, xlp3)
        gys_m = (gy_m0, gy_m1, gy_m2); gys_p = (gy_p0, gy_p1, gy_p2)
        for i in tl.static_range(3):
            xm_cb = xls_m[i] * cb[None, :]; xp_cb = xls_p[i] * cb[None, :]
            for o in tl.static_range(3):
                tl.store(gkc_ptr + e * KC_S + (16 + i * 3 + o), tl.sum(xm_cb * gys_m[o] + xp_cb * gys_p[o], axis=1), mask=me)
        pcb_acc = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
        for l in tl.static_range(4):
            raw0 = (tl.load(kc_ptr + e * KC_S + (l * 4 + 0), mask=me, other=0.0)[:, None] * gy_s0
                    + tl.load(kc_ptr + e * KC_S + (l * 4 + 1), mask=me, other=0.0)[:, None] * gy_s1
                    + tl.load(kc_ptr + e * KC_S + (l * 4 + 2), mask=me, other=0.0)[:, None] * gy_s2
                    + tl.load(kc_ptr + e * KC_S + (l * 4 + 3), mask=me, other=0.0)[:, None] * gy_s3)
            pcb_acc += raw0 * xls_s[l]
        for l_idx in tl.static_range(3):
            k0 = tl.load(kc_ptr + e * KC_S + (16 + l_idx * 3 + 0), mask=me, other=0.0)[:, None]
            k1 = tl.load(kc_ptr + e * KC_S + (16 + l_idx * 3 + 1), mask=me, other=0.0)[:, None]
            k2 = tl.load(kc_ptr + e * KC_S + (16 + l_idx * 3 + 2), mask=me, other=0.0)[:, None]
            pcb_acc += (k0 * gy_m0 + k1 * gy_m1 + k2 * gy_m2) * xls_m[l_idx] + (k0 * gy_p0 + k1 * gy_p1 + k2 * gy_p2) * xls_p[l_idx]
        tl.store(pcb_ptr + e[:, None] * CF + c[None, :], pcb_acc, mask=me[:, None])


@triton.jit
def _bwd_rot_gen_helper(
    l: tl.constexpr, n_j: tl.constexpr, base: tl.constexpr, m_off: tl.constexpr, p_off: tl.constexpr,
    L: tl.constexpr, CF: tl.constexpr, DIM: tl.constexpr, NW: tl.constexpr, KC_S: tl.constexpr,
    e, me, c, s, cb, x_ptr, x_sn, x_sd, wig_ptr, kc_ptr, gxe_ptr, gw_ptr,
    gy_s0, gy_s1, gy_s2, gy_s3, gy_m0, gy_m1, gy_m2, gy_p0, gy_p1, gy_p2,
    BLOCK_E: tl.constexpr, COMPUTE_GW: tl.constexpr = True,
):
    NS0: tl.constexpr = L + 1
    raw0 = (tl.load(kc_ptr + e * KC_S + (l * NS0 + 0), mask=me, other=0.0)[:, None] * gy_s0
            + tl.load(kc_ptr + e * KC_S + (l * NS0 + 1), mask=me, other=0.0)[:, None] * gy_s1
            + tl.load(kc_ptr + e * KC_S + (l * NS0 + 2), mask=me, other=0.0)[:, None] * gy_s2)
    if L == 3:
        raw0 += tl.load(kc_ptr + e * KC_S + (l * NS0 + 3), mask=me, other=0.0)[:, None] * gy_s3
    k0 = tl.load(kc_ptr + e * KC_S + (NS0 * NS0 + (l - 1) * L + 0), mask=me, other=0.0)[:, None]
    k1 = tl.load(kc_ptr + e * KC_S + (NS0 * NS0 + (l - 1) * L + 1), mask=me, other=0.0)[:, None]
    rawm = k0 * gy_m0 + k1 * gy_m1; rawp = k0 * gy_p0 + k1 * gy_p1
    if L == 3:
        k2 = tl.load(kc_ptr + e * KC_S + (NS0 * NS0 + (l - 1) * L + 2), mask=me, other=0.0)[:, None]
        rawm += k2 * gy_m2; rawp += k2 * gy_p2
    g0 = raw0 * cb[None, :]; gm = rawm * cb[None, :]; gp = rawp * cb[None, :]
    for j in tl.static_range(n_j):
        col = base + j
        if COMPUTE_GW:
            xv = tl.load(x_ptr + s[:, None] * x_sn + col * x_sd + c[None, :], mask=me[:, None], other=0.0)
            tl.store(gw_ptr + e * NW + col, tl.sum(g0 * xv, axis=1), mask=me)
            tl.store(gw_ptr + e * NW + m_off + j, tl.sum(gm * xv, axis=1), mask=me)
            tl.store(gw_ptr + e * NW + p_off + j, tl.sum(gp * xv, axis=1), mask=me)
        gxr = (tl.load(wig_ptr + e * NW + col, mask=me, other=0.0)[:, None] * g0
               + tl.load(wig_ptr + e * NW + m_off + j, mask=me, other=0.0)[:, None] * gm
               + tl.load(wig_ptr + e * NW + p_off + j, mask=me, other=0.0)[:, None] * gp)
        tl.store(gxe_ptr + e[:, None] * (DIM * CF) + col * CF + c[None, :], gxr, mask=me[:, None])


@triton.jit
def _rm_bwd_rot_gen_k(
    gu_ptr, gu1_ptr, x_ptr, src_ptr, wig_ptr, kc_ptr, cb_ptr,
    gxe_ptr, gw_ptr, n_edge, x_sn, x_sd,
    L: tl.constexpr, CF: tl.constexpr, SPLIT_U: tl.constexpr, BLOCK_E: tl.constexpr,
    COMPUTE_GW: tl.constexpr = True,
):
    NS0: tl.constexpr = L + 1; RED: tl.constexpr = 3 * L + 1; DIM: tl.constexpr = NS0 * NS0
    NW: tl.constexpr = 3 * DIM - 2; KC_S: tl.constexpr = NS0 * NS0 + L * L; ROW_W: tl.constexpr = RED * CF
    pid = tl.program_id(0); e = pid * BLOCK_E + tl.arange(0, BLOCK_E); me = e < n_edge; c = tl.arange(0, CF)
    s = tl.load(src_ptr + e, mask=me, other=0); cb = tl.load(cb_ptr + c)
    M0: tl.constexpr = NS0 * CF if SPLIT_U else ROW_W
    M1: tl.constexpr = (2 * L) * CF if SPLIT_U else ROW_W
    U1_P = gu1_ptr if SPLIT_U else gu_ptr
    gy_s0 = tl.load(gu_ptr + e[:, None] * M0 + 0 * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_s1 = tl.load(gu_ptr + e[:, None] * M0 + 1 * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_s2 = tl.load(gu_ptr + e[:, None] * M0 + 2 * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_s3 = tl.load(gu_ptr + e[:, None] * M0 + 3 * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32) if L == 3 else tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    gy_m0 = tl.load(U1_P + e[:, None] * M1 + (0 if SPLIT_U else NS0 + 0) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_m1 = tl.load(U1_P + e[:, None] * M1 + (1 if SPLIT_U else NS0 + 1) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_m2 = tl.load(U1_P + e[:, None] * M1 + (2 if SPLIT_U else NS0 + 2) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32) if L == 3 else tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    gy_p0 = tl.load(U1_P + e[:, None] * M1 + (L + 0 if SPLIT_U else NS0 + L + 0) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_p1 = tl.load(U1_P + e[:, None] * M1 + (L + 1 if SPLIT_U else NS0 + L + 1) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_p2 = tl.load(U1_P + e[:, None] * M1 + (L + 2 if SPLIT_U else NS0 + L + 2) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32) if L == 3 else tl.zeros((BLOCK_E, CF), dtype=tl.float32)

    raw0_0 = (tl.load(kc_ptr + e * KC_S + 0, mask=me, other=0.0)[:, None] * gy_s0
              + tl.load(kc_ptr + e * KC_S + 1, mask=me, other=0.0)[:, None] * gy_s1
              + tl.load(kc_ptr + e * KC_S + 2, mask=me, other=0.0)[:, None] * gy_s2)
    if L == 3:
        raw0_0 += tl.load(kc_ptr + e * KC_S + 3, mask=me, other=0.0)[:, None] * gy_s3
    g0_0 = raw0_0 * cb[None, :]
    if COMPUTE_GW:
        x0 = tl.load(x_ptr + s[:, None] * x_sn + 0 * x_sd + c[None, :], mask=me[:, None], other=0.0)
        tl.store(gw_ptr + e * NW + 0, tl.sum(g0_0 * x0, axis=1), mask=me)
    w0 = tl.load(wig_ptr + e * NW + 0, mask=me, other=0.0)
    tl.store(gxe_ptr + e[:, None] * (DIM * CF) + 0 * CF + c[None, :], w0[:, None] * g0_0, mask=me[:, None])
    _bwd_rot_gen_helper(1, 3, 1, DIM, 2 * DIM - 1, L, CF, DIM, NW, KC_S, e, me, c, s, cb, x_ptr, x_sn, x_sd, wig_ptr, kc_ptr, gxe_ptr, gw_ptr, gy_s0, gy_s1, gy_s2, gy_s3, gy_m0, gy_m1, gy_m2, gy_p0, gy_p1, gy_p2, BLOCK_E, COMPUTE_GW)
    _bwd_rot_gen_helper(2, 5, 4, DIM + 3, 2 * DIM + 2, L, CF, DIM, NW, KC_S, e, me, c, s, cb, x_ptr, x_sn, x_sd, wig_ptr, kc_ptr, gxe_ptr, gw_ptr, gy_s0, gy_s1, gy_s2, gy_s3, gy_m0, gy_m1, gy_m2, gy_p0, gy_p1, gy_p2, BLOCK_E, COMPUTE_GW)
    if L == 3:
        _bwd_rot_gen_helper(3, 7, 9, DIM + 8, 2 * DIM + 7, L, CF, DIM, NW, KC_S, e, me, c, s, cb, x_ptr, x_sn, x_sd, wig_ptr, kc_ptr, gxe_ptr, gw_ptr, gy_s0, gy_s1, gy_s2, gy_s3, gy_m0, gy_m1, gy_m2, gy_p0, gy_p1, gy_p2, BLOCK_E, COMPUTE_GW)


def rm_bwd_r1(gu, x, src, wig, kc, cb, gxe, gw, gkc, pcb, lmax: int, cf: int, gu1=None, compute_gw: bool = True) -> None:
    """Launch Triton rotate-mix backward for L in (2,3), rank=1, n_focus=1, cf in (32,64)."""
    n_edge = src.shape[0]
    if n_edge == 0:
        return
    if lmax == 3 and cf == 32:
        rm_bwd_l3_r1(gu, x, src, wig, kc, cb, gxe, gw, gkc, pcb, compute_gw=compute_gw, gu1=gu1)
        return
    split_u = gu1 is not None
    gu1_arg = gu1 if split_u else gu
    if lmax == 3 and cf == 64:
        _rm_bwd_mix_gen_k[(triton.cdiv(n_edge, 4),)](
            gu, gu1_arg, x, src, wig, kc, cb, gkc, pcb,
            n_edge, x.stride(0), x.stride(1),
            L=lmax, CF=cf, SPLIT_U=split_u, BLOCK_E=4, num_warps=4,
        )
        _rm_bwd_rot_gen_k[(triton.cdiv(n_edge, 16),)](
            gu, gu1_arg, x, src, wig, kc, cb, gxe, gw,
            n_edge, x.stride(0), x.stride(1),
            L=lmax, CF=cf, SPLIT_U=split_u, BLOCK_E=16, COMPUTE_GW=compute_gw, num_warps=4,
        )
        return
    be = 8
    _rm_bwd_gen_k[(triton.cdiv(n_edge, be),)](
        gu, gu1_arg, x, src, wig, kc, cb, gxe, gw, gkc, pcb,
        n_edge, x.stride(0), x.stride(1),
        L=lmax, CF=cf, SPLIT_U=split_u, BLOCK_E=be, COMPUTE_GW=compute_gw, num_warps=4,
    )


@triton.jit
def _rm_fwd_h_bf16_gen_k(
    x_ptr, hgx_ptr, src_ptr, wig_ptr, hgw_ptr, kc_ptr, hkc_ptr, cb_ptr, hu_ptr, hu1_ptr,
    n_edge, x_sn, x_sd, h_sn, h_sd,
    L: tl.constexpr, CF: tl.constexpr, HAS_HGW: tl.constexpr, HAS_HKC: tl.constexpr, SPLIT_U: tl.constexpr, BLOCK_E: tl.constexpr,
):
    RED: tl.constexpr = 3 * L + 1; NS0: tl.constexpr = L + 1; DIM: tl.constexpr = NS0 * NS0
    NW: tl.constexpr = 3 * DIM - 2; KC_S: tl.constexpr = NS0 * NS0 + L * L; ROW_W: tl.constexpr = RED * CF
    pid = tl.program_id(0); e = pid * BLOCK_E + tl.arange(0, BLOCK_E); me = e < n_edge; c = tl.arange(0, CF)
    s = tl.load(src_ptr + e, mask=me, other=0); cb = tl.load(cb_ptr + c)

    x0 = tl.load(x_ptr + s[:, None] * x_sn + 0 * x_sd + c[None, :], mask=me[:, None], other=0.0)
    hx0 = tl.load(hgx_ptr + s[:, None] * h_sn + 0 * h_sd + c[None, :], mask=me[:, None], other=0.0)
    w0 = tl.load(wig_ptr + e * NW + 0, mask=me, other=0.0)[:, None]
    xl0 = w0 * x0; hxl0 = w0 * hx0 + (tl.load(hgw_ptr + e * NW + 0, mask=me, other=0.0)[:, None] * x0 if HAS_HGW else 0.0)

    xl1 = tl.zeros((BLOCK_E, CF), dtype=tl.float32); xlm1 = tl.zeros((BLOCK_E, CF), dtype=tl.float32); xlp1 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    hxl1 = tl.zeros((BLOCK_E, CF), dtype=tl.float32); hxlm1 = tl.zeros((BLOCK_E, CF), dtype=tl.float32); hxlp1 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    for j in tl.static_range(3):
        xv = tl.load(x_ptr + s[:, None] * x_sn + (1 + j) * x_sd + c[None, :], mask=me[:, None], other=0.0)
        hv = tl.load(hgx_ptr + s[:, None] * h_sn + (1 + j) * h_sd + c[None, :], mask=me[:, None], other=0.0)
        w_0 = tl.load(wig_ptr + e * NW + (1 + j), mask=me, other=0.0)[:, None]
        w_m = tl.load(wig_ptr + e * NW + (DIM + j), mask=me, other=0.0)[:, None]
        w_p = tl.load(wig_ptr + e * NW + (2 * DIM - 1 + j), mask=me, other=0.0)[:, None]
        if HAS_HKC:
            xl1 += w_0 * xv; xlm1 += w_m * xv; xlp1 += w_p * xv
        hxl1 += w_0 * hv; hxlm1 += w_m * hv; hxlp1 += w_p * hv
        if HAS_HGW:
            hxl1 += tl.load(hgw_ptr + e * NW + (1 + j), mask=me, other=0.0)[:, None] * xv
            hxlm1 += tl.load(hgw_ptr + e * NW + (DIM + j), mask=me, other=0.0)[:, None] * xv
            hxlp1 += tl.load(hgw_ptr + e * NW + (2 * DIM - 1 + j), mask=me, other=0.0)[:, None] * xv

    xl2 = tl.zeros((BLOCK_E, CF), dtype=tl.float32); xlm2 = tl.zeros((BLOCK_E, CF), dtype=tl.float32); xlp2 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    hxl2 = tl.zeros((BLOCK_E, CF), dtype=tl.float32); hxlm2 = tl.zeros((BLOCK_E, CF), dtype=tl.float32); hxlp2 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    for j in tl.static_range(5):
        xv = tl.load(x_ptr + s[:, None] * x_sn + (4 + j) * x_sd + c[None, :], mask=me[:, None], other=0.0)
        hv = tl.load(hgx_ptr + s[:, None] * h_sn + (4 + j) * h_sd + c[None, :], mask=me[:, None], other=0.0)
        w_0 = tl.load(wig_ptr + e * NW + (4 + j), mask=me, other=0.0)[:, None]
        w_m = tl.load(wig_ptr + e * NW + (DIM + 3 + j), mask=me, other=0.0)[:, None]
        w_p = tl.load(wig_ptr + e * NW + (2 * DIM + 2 + j), mask=me, other=0.0)[:, None]
        if HAS_HKC:
            xl2 += w_0 * xv; xlm2 += w_m * xv; xlp2 += w_p * xv
        hxl2 += w_0 * hv; hxlm2 += w_m * hv; hxlp2 += w_p * hv
        if HAS_HGW:
            hxl2 += tl.load(hgw_ptr + e * NW + (4 + j), mask=me, other=0.0)[:, None] * xv
            hxlm2 += tl.load(hgw_ptr + e * NW + (DIM + 3 + j), mask=me, other=0.0)[:, None] * xv
            hxlp2 += tl.load(hgw_ptr + e * NW + (2 * DIM + 2 + j), mask=me, other=0.0)[:, None] * xv

    xl0c = xl0 * cb[None, :]; xl1c = xl1 * cb[None, :]; xl2c = xl2 * cb[None, :]
    hxl0c = hxl0 * cb[None, :]; hxl1c = hxl1 * cb[None, :]; hxl2c = hxl2 * cb[None, :]
    xlm1c = xlm1 * cb[None, :]; xlm2c = xlm2 * cb[None, :]; xlp1c = xlp1 * cb[None, :]; xlp2c = xlp2 * cb[None, :]
    hxlm1c = hxlm1 * cb[None, :]; hxlm2c = hxlm2 * cb[None, :]; hxlp1c = hxlp1 * cb[None, :]; hxlp2c = hxlp2 * cb[None, :]

    M0: tl.constexpr = (L + 1) * CF if SPLIT_U else ROW_W
    M1: tl.constexpr = (2 * L) * CF if SPLIT_U else ROW_W
    if L == 2:
        for o in tl.static_range(3):
            hu = (tl.load(kc_ptr + e * KC_S + (0 * 3 + o), mask=me, other=0.0)[:, None] * hxl0c
                  + tl.load(kc_ptr + e * KC_S + (1 * 3 + o), mask=me, other=0.0)[:, None] * hxl1c
                  + tl.load(kc_ptr + e * KC_S + (2 * 3 + o), mask=me, other=0.0)[:, None] * hxl2c)
            if HAS_HKC:
                hu += (tl.load(hkc_ptr + e * KC_S + (0 * 3 + o), mask=me, other=0.0)[:, None] * xl0c
                       + tl.load(hkc_ptr + e * KC_S + (1 * 3 + o), mask=me, other=0.0)[:, None] * xl1c
                       + tl.load(hkc_ptr + e * KC_S + (2 * 3 + o), mask=me, other=0.0)[:, None] * xl2c)
            tl.store(hu_ptr + e[:, None] * M0 + o * CF + c[None, :], hu.to(tl.bfloat16), mask=me[:, None])
        for o in tl.static_range(2):
            k0 = tl.load(kc_ptr + e * KC_S + (9 + 0 * 2 + o), mask=me, other=0.0)[:, None]
            k1 = tl.load(kc_ptr + e * KC_S + (9 + 1 * 2 + o), mask=me, other=0.0)[:, None]
            hum = k0 * hxlm1c + k1 * hxlm2c; hup = k0 * hxlp1c + k1 * hxlp2c
            if HAS_HKC:
                hk0 = tl.load(hkc_ptr + e * KC_S + (9 + 0 * 2 + o), mask=me, other=0.0)[:, None]
                hk1 = tl.load(hkc_ptr + e * KC_S + (9 + 1 * 2 + o), mask=me, other=0.0)[:, None]
                hum += hk0 * xlm1c + hk1 * xlm2c; hup += hk0 * xlp1c + hk1 * xlp2c
            tl.store((hu1_ptr if SPLIT_U else hu_ptr) + e[:, None] * M1 + (o if SPLIT_U else (3 + o)) * CF + c[None, :], hum.to(tl.bfloat16), mask=me[:, None])
            tl.store((hu1_ptr if SPLIT_U else hu_ptr) + e[:, None] * M1 + ((2 + o) if SPLIT_U else (5 + o)) * CF + c[None, :], hup.to(tl.bfloat16), mask=me[:, None])
    else:
        xl3 = tl.zeros((BLOCK_E, CF), dtype=tl.float32); xlm3 = tl.zeros((BLOCK_E, CF), dtype=tl.float32); xlp3 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
        hxl3 = tl.zeros((BLOCK_E, CF), dtype=tl.float32); hxlm3 = tl.zeros((BLOCK_E, CF), dtype=tl.float32); hxlp3 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
        for j in tl.static_range(7):
            xv = tl.load(x_ptr + s[:, None] * x_sn + (9 + j) * x_sd + c[None, :], mask=me[:, None], other=0.0)
            hv = tl.load(hgx_ptr + s[:, None] * h_sn + (9 + j) * h_sd + c[None, :], mask=me[:, None], other=0.0)
            w_0 = tl.load(wig_ptr + e * NW + (9 + j), mask=me, other=0.0)[:, None]
            w_m = tl.load(wig_ptr + e * NW + (DIM + 8 + j), mask=me, other=0.0)[:, None]
            w_p = tl.load(wig_ptr + e * NW + (2 * DIM + 7 + j), mask=me, other=0.0)[:, None]
            if HAS_HKC:
                xl3 += w_0 * xv; xlm3 += w_m * xv; xlp3 += w_p * xv
            hxl3 += w_0 * hv; hxlm3 += w_m * hv; hxlp3 += w_p * hv
            if HAS_HGW:
                hxl3 += tl.load(hgw_ptr + e * NW + (9 + j), mask=me, other=0.0)[:, None] * xv
                hxlm3 += tl.load(hgw_ptr + e * NW + (DIM + 8 + j), mask=me, other=0.0)[:, None] * xv
                hxlp3 += tl.load(hgw_ptr + e * NW + (2 * DIM + 7 + j), mask=me, other=0.0)[:, None] * xv
        xl3c = xl3 * cb[None, :]; hxl3c = hxl3 * cb[None, :]
        xlm3c = xlm3 * cb[None, :]; xlp3c = xlp3 * cb[None, :]
        hxlm3c = hxlm3 * cb[None, :]; hxlp3c = hxlp3 * cb[None, :]
        for o in tl.static_range(4):
            hu = (tl.load(kc_ptr + e * KC_S + (0 * 4 + o), mask=me, other=0.0)[:, None] * hxl0c
                  + tl.load(kc_ptr + e * KC_S + (1 * 4 + o), mask=me, other=0.0)[:, None] * hxl1c
                  + tl.load(kc_ptr + e * KC_S + (2 * 4 + o), mask=me, other=0.0)[:, None] * hxl2c
                  + tl.load(kc_ptr + e * KC_S + (3 * 4 + o), mask=me, other=0.0)[:, None] * hxl3c)
            if HAS_HKC:
                hu += (tl.load(hkc_ptr + e * KC_S + (0 * 4 + o), mask=me, other=0.0)[:, None] * xl0c
                       + tl.load(hkc_ptr + e * KC_S + (1 * 4 + o), mask=me, other=0.0)[:, None] * xl1c
                       + tl.load(hkc_ptr + e * KC_S + (2 * 4 + o), mask=me, other=0.0)[:, None] * xl2c
                       + tl.load(hkc_ptr + e * KC_S + (3 * 4 + o), mask=me, other=0.0)[:, None] * xl3c)
            tl.store(hu_ptr + e[:, None] * M0 + o * CF + c[None, :], hu.to(tl.bfloat16), mask=me[:, None])
        for o in tl.static_range(3):
            k0 = tl.load(kc_ptr + e * KC_S + (16 + 0 * 3 + o), mask=me, other=0.0)[:, None]
            k1 = tl.load(kc_ptr + e * KC_S + (16 + 1 * 3 + o), mask=me, other=0.0)[:, None]
            k2 = tl.load(kc_ptr + e * KC_S + (16 + 2 * 3 + o), mask=me, other=0.0)[:, None]
            hum = k0 * hxlm1c + k1 * hxlm2c + k2 * hxlm3c; hup = k0 * hxlp1c + k1 * hxlp2c + k2 * hxlp3c
            if HAS_HKC:
                hk0 = tl.load(hkc_ptr + e * KC_S + (16 + 0 * 3 + o), mask=me, other=0.0)[:, None]
                hk1 = tl.load(hkc_ptr + e * KC_S + (16 + 1 * 3 + o), mask=me, other=0.0)[:, None]
                hk2 = tl.load(hkc_ptr + e * KC_S + (16 + 2 * 3 + o), mask=me, other=0.0)[:, None]
                hum += hk0 * xlm1c + hk1 * xlm2c + hk2 * xlm3c; hup += hk0 * xlp1c + hk1 * xlp2c + hk2 * xlp3c
            tl.store((hu1_ptr if SPLIT_U else hu_ptr) + e[:, None] * M1 + (o if SPLIT_U else (4 + o)) * CF + c[None, :], hum.to(tl.bfloat16), mask=me[:, None])
            tl.store((hu1_ptr if SPLIT_U else hu_ptr) + e[:, None] * M1 + ((3 + o) if SPLIT_U else (7 + o)) * CF + c[None, :], hup.to(tl.bfloat16), mask=me[:, None])


def rm_fwd_h_r1_bf16(x, hgx, src, wig, hgw, kc, hkc, cb, hu_bf16, lmax: int, cf: int, hu1_bf16=None) -> None:
    """Launch Triton rotate-mix tangent forward emitting h_gu0 in bfloat16 directly."""
    n_edge = src.shape[0]
    if n_edge == 0:
        return
    if lmax == 3 and cf == 32:
        rm_fwd_h_l3_r1_bf16(x, hgx, src, wig, hgw, kc, hkc, cb, hu_bf16, hu1_bf16=hu1_bf16)
        return
    split_u = hu1_bf16 is not None
    be = 4
    _rm_fwd_h_bf16_gen_k[(triton.cdiv(n_edge, be),)](
        x, hgx, src, wig, hgw if hgw is not None else wig,
        kc, hkc if hkc is not None else kc, cb, hu_bf16, hu1_bf16 if split_u else hu_bf16,
        n_edge, x.stride(0), x.stride(1), hgx.stride(0), hgx.stride(1),
        L=lmax, CF=cf, HAS_HGW=(hgw is not None), HAS_HKC=(hkc is not None), SPLIT_U=split_u,
        BLOCK_E=be, num_warps=4,
    )


@triton.jit
def _bwd_l_helper(
    l: tl.constexpr,
    n_j: tl.constexpr,
    base: tl.constexpr,
    m_off: tl.constexpr,
    p_off: tl.constexpr,
    e,
    me,
    c,
    s,
    cb,
    x_ptr,
    x_sn,
    x_sd,
    wig_ptr,
    kc_ptr,
    gxe_ptr,
    gw_ptr,
    xl_s,
    xl_m,
    xl_p,
    gy0,
    gy1,
    gy2,
    gy3,
    gy4,
    gy5,
    gy6,
    gy7,
    gy8,
    gy9,
    pcb_acc,
    COMPUTE_GW: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    raw0 = (
        tl.load(kc_ptr + e * 25 + (l * 4 + 0), mask=me, other=0.0).to(tl.float32)[:, None] * gy0
        + tl.load(kc_ptr + e * 25 + (l * 4 + 1), mask=me, other=0.0).to(tl.float32)[:, None] * gy1
        + tl.load(kc_ptr + e * 25 + (l * 4 + 2), mask=me, other=0.0).to(tl.float32)[:, None] * gy2
        + tl.load(kc_ptr + e * 25 + (l * 4 + 3), mask=me, other=0.0).to(tl.float32)[:, None] * gy3
    )
    pcb_acc += raw0 * xl_s
    g0v = raw0 * cb[None, :]

    k0 = tl.load(kc_ptr + e * 25 + (16 + (l - 1) * 3 + 0), mask=me, other=0.0).to(tl.float32)[:, None]
    k1 = tl.load(kc_ptr + e * 25 + (16 + (l - 1) * 3 + 1), mask=me, other=0.0).to(tl.float32)[:, None]
    k2 = tl.load(kc_ptr + e * 25 + (16 + (l - 1) * 3 + 2), mask=me, other=0.0).to(tl.float32)[:, None]
    rawm = k0 * gy4 + k1 * gy5 + k2 * gy6
    rawp = k0 * gy7 + k1 * gy8 + k2 * gy9
    pcb_acc += rawm * xl_m + rawp * xl_p
    gmv = rawm * cb[None, :]
    gpv = rawp * cb[None, :]

    for j in tl.static_range(n_j):
        col = base + j
        xv = tl.load(x_ptr + s[:, None] * x_sn + col * x_sd + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
        w_0 = tl.load(wig_ptr + e * 46 + col, mask=me, other=0.0).to(tl.float32)
        w_m = tl.load(wig_ptr + e * 46 + m_off + j, mask=me, other=0.0).to(tl.float32)
        w_p = tl.load(wig_ptr + e * 46 + p_off + j, mask=me, other=0.0).to(tl.float32)
        gxr = w_0[:, None] * g0v + w_m[:, None] * gmv + w_p[:, None] * gpv
        tl.store(gxe_ptr + e[:, None] * 512 + col * 32 + c[None, :], gxr, mask=me[:, None])
        if COMPUTE_GW:
            tl.store(gw_ptr + e * 46 + col, tl.sum(g0v * xv, axis=1), mask=me)
            tl.store(gw_ptr + e * 46 + m_off + j, tl.sum(gmv * xv, axis=1), mask=me)
            tl.store(gw_ptr + e * 46 + p_off + j, tl.sum(gpv * xv, axis=1), mask=me)
    return pcb_acc


@triton.jit
def _rm_bwd_l3_r1_k(
    gu_ptr,
    gu1_ptr,
    x_ptr,
    src_ptr,
    wig_ptr,
    kc_ptr,
    cb_ptr,
    gxe_ptr,
    gw_ptr,
    gkc_ptr,
    pcb_ptr,
    n_edge,
    x_sn,
    x_sd,
    COMPUTE_GW: tl.constexpr,
    SPLIT_U: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    e = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    me = e < n_edge
    c = tl.arange(0, 32)
    s = tl.load(src_ptr + e, mask=me, other=0)
    cb = tl.load(cb_ptr + c)

    x0 = tl.load(x_ptr + s[:, None] * x_sn + 0 * x_sd + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    w0 = tl.load(wig_ptr + e * 46 + 0, mask=me, other=0.0).to(tl.float32)
    xl0 = w0[:, None] * x0

    xl1 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    xl4 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    xl7 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    for j in tl.static_range(3):
        xv = tl.load(x_ptr + s[:, None] * x_sn + (1 + j) * x_sd + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
        xl1 += tl.load(wig_ptr + e * 46 + (1 + j), mask=me, other=0.0).to(tl.float32)[:, None] * xv
        xl4 += tl.load(wig_ptr + e * 46 + (16 + j), mask=me, other=0.0).to(tl.float32)[:, None] * xv
        xl7 += tl.load(wig_ptr + e * 46 + (31 + j), mask=me, other=0.0).to(tl.float32)[:, None] * xv

    xl2 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    xl5 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    xl8 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    for j in tl.static_range(5):
        xv = tl.load(x_ptr + s[:, None] * x_sn + (4 + j) * x_sd + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
        xl2 += tl.load(wig_ptr + e * 46 + (4 + j), mask=me, other=0.0).to(tl.float32)[:, None] * xv
        xl5 += tl.load(wig_ptr + e * 46 + (19 + j), mask=me, other=0.0).to(tl.float32)[:, None] * xv
        xl8 += tl.load(wig_ptr + e * 46 + (34 + j), mask=me, other=0.0).to(tl.float32)[:, None] * xv

    xl3 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    xl6 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    xl9 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    for j in tl.static_range(7):
        xv = tl.load(x_ptr + s[:, None] * x_sn + (9 + j) * x_sd + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
        xl3 += tl.load(wig_ptr + e * 46 + (9 + j), mask=me, other=0.0).to(tl.float32)[:, None] * xv
        xl6 += tl.load(wig_ptr + e * 46 + (24 + j), mask=me, other=0.0).to(tl.float32)[:, None] * xv
        xl9 += tl.load(wig_ptr + e * 46 + (39 + j), mask=me, other=0.0).to(tl.float32)[:, None] * xv

    M0: tl.constexpr = 128 if SPLIT_U else 320
    M1: tl.constexpr = 192 if SPLIT_U else 320
    U1_P = gu1_ptr if SPLIT_U else gu_ptr
    gy0 = tl.load(gu_ptr + e[:, None] * M0 + 0 * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy1 = tl.load(gu_ptr + e[:, None] * M0 + 1 * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy2 = tl.load(gu_ptr + e[:, None] * M0 + 2 * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy3 = tl.load(gu_ptr + e[:, None] * M0 + 3 * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy4 = tl.load(U1_P + e[:, None] * M1 + (0 if SPLIT_U else 4) * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy5 = tl.load(U1_P + e[:, None] * M1 + (1 if SPLIT_U else 5) * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy6 = tl.load(U1_P + e[:, None] * M1 + (2 if SPLIT_U else 6) * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy7 = tl.load(U1_P + e[:, None] * M1 + (3 if SPLIT_U else 7) * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy8 = tl.load(U1_P + e[:, None] * M1 + (4 if SPLIT_U else 8) * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy9 = tl.load(U1_P + e[:, None] * M1 + (5 if SPLIT_U else 9) * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)

    xls_s = (xl0, xl1, xl2, xl3)
    gys_s = (gy0, gy1, gy2, gy3)
    for i in tl.static_range(4):
        xi_cb = xls_s[i] * cb[None, :]
        for o in tl.static_range(4):
            val = tl.sum(xi_cb * gys_s[o], axis=1)
            tl.store(gkc_ptr + e * 25 + (i * 4 + o), val, mask=me)
    xls_m = (xl4, xl5, xl6)
    xls_p = (xl7, xl8, xl9)
    gys_m = (gy4, gy5, gy6)
    gys_p = (gy7, gy8, gy9)
    for i in tl.static_range(3):
        xm_cb = xls_m[i] * cb[None, :]
        xp_cb = xls_p[i] * cb[None, :]
        for o in tl.static_range(3):
            val = tl.sum(xm_cb * gys_m[o] + xp_cb * gys_p[o], axis=1)
            tl.store(gkc_ptr + e * 25 + (16 + i * 3 + o), val, mask=me)

    pcb_acc = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    raw0_0 = (
        tl.load(kc_ptr + e * 25 + 0, mask=me, other=0.0).to(tl.float32)[:, None] * gy0
        + tl.load(kc_ptr + e * 25 + 1, mask=me, other=0.0).to(tl.float32)[:, None] * gy1
        + tl.load(kc_ptr + e * 25 + 2, mask=me, other=0.0).to(tl.float32)[:, None] * gy2
        + tl.load(kc_ptr + e * 25 + 3, mask=me, other=0.0).to(tl.float32)[:, None] * gy3
    )
    pcb_acc += raw0_0 * xl0
    g0_0 = raw0_0 * cb[None, :]
    tl.store(gxe_ptr + e[:, None] * 512 + 0 * 32 + c[None, :], w0[:, None] * g0_0, mask=me[:, None])
    if COMPUTE_GW:
        tl.store(gw_ptr + e * 46 + 0, tl.sum(g0_0 * x0, axis=1), mask=me)

    pcb_acc = _bwd_l_helper(
        1, 3, 1, 16, 31, e, me, c, s, cb, x_ptr, x_sn, x_sd, wig_ptr, kc_ptr, gxe_ptr, gw_ptr,
        xl1, xl4, xl7, gy0, gy1, gy2, gy3, gy4, gy5, gy6, gy7, gy8, gy9, pcb_acc, COMPUTE_GW, BLOCK_E,
    )
    pcb_acc = _bwd_l_helper(
        2, 5, 4, 19, 34, e, me, c, s, cb, x_ptr, x_sn, x_sd, wig_ptr, kc_ptr, gxe_ptr, gw_ptr,
        xl2, xl5, xl8, gy0, gy1, gy2, gy3, gy4, gy5, gy6, gy7, gy8, gy9, pcb_acc, COMPUTE_GW, BLOCK_E,
    )
    pcb_acc = _bwd_l_helper(
        3, 7, 9, 24, 39, e, me, c, s, cb, x_ptr, x_sn, x_sd, wig_ptr, kc_ptr, gxe_ptr, gw_ptr,
        xl3, xl6, xl9, gy0, gy1, gy2, gy3, gy4, gy5, gy6, gy7, gy8, gy9, pcb_acc, COMPUTE_GW, BLOCK_E,
    )

    tl.store(pcb_ptr + e[:, None] * 32 + c[None, :], pcb_acc, mask=me[:, None])


@triton.jit
def _rm_bwd_mix_l3_k(
    gu_ptr, gu1_ptr, x_ptr, src_ptr, wig_ptr, kc_ptr, cb_ptr,
    gkc_ptr, pcb_ptr, n_edge, x_sn, x_sd,
    SPLIT_U: tl.constexpr, BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    e = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    me = e < n_edge
    c = tl.arange(0, 32)
    s = tl.load(src_ptr + e, mask=me, other=0)
    cb = tl.load(cb_ptr + c)

    M0: tl.constexpr = 128 if SPLIT_U else 320
    M1: tl.constexpr = 192 if SPLIT_U else 320
    U1_P = gu1_ptr if SPLIT_U else gu_ptr
    gy0 = tl.load(gu_ptr + e[:, None] * M0 + 0 * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy1 = tl.load(gu_ptr + e[:, None] * M0 + 1 * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy2 = tl.load(gu_ptr + e[:, None] * M0 + 2 * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy3 = tl.load(gu_ptr + e[:, None] * M0 + 3 * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy4 = tl.load(U1_P + e[:, None] * M1 + (0 if SPLIT_U else 4) * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy5 = tl.load(U1_P + e[:, None] * M1 + (1 if SPLIT_U else 5) * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy6 = tl.load(U1_P + e[:, None] * M1 + (2 if SPLIT_U else 6) * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy7 = tl.load(U1_P + e[:, None] * M1 + (3 if SPLIT_U else 7) * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy8 = tl.load(U1_P + e[:, None] * M1 + (4 if SPLIT_U else 8) * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy9 = tl.load(U1_P + e[:, None] * M1 + (5 if SPLIT_U else 9) * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)

    x0 = tl.load(x_ptr + s[:, None] * x_sn + 0 * x_sd + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    w0 = tl.load(wig_ptr + e * 46 + 0, mask=me, other=0.0).to(tl.float32)
    xl0 = w0[:, None] * x0

    xl1 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    xl4 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    xl7 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    for j in tl.static_range(3):
        xv = tl.load(x_ptr + s[:, None] * x_sn + (1 + j) * x_sd + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
        xl1 += tl.load(wig_ptr + e * 46 + (1 + j), mask=me, other=0.0).to(tl.float32)[:, None] * xv
        xl4 += tl.load(wig_ptr + e * 46 + (16 + j), mask=me, other=0.0).to(tl.float32)[:, None] * xv
        xl7 += tl.load(wig_ptr + e * 46 + (31 + j), mask=me, other=0.0).to(tl.float32)[:, None] * xv

    xl2 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    xl5 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    xl8 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    for j in tl.static_range(5):
        xv = tl.load(x_ptr + s[:, None] * x_sn + (4 + j) * x_sd + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
        xl2 += tl.load(wig_ptr + e * 46 + (4 + j), mask=me, other=0.0).to(tl.float32)[:, None] * xv
        xl5 += tl.load(wig_ptr + e * 46 + (19 + j), mask=me, other=0.0).to(tl.float32)[:, None] * xv
        xl8 += tl.load(wig_ptr + e * 46 + (34 + j), mask=me, other=0.0).to(tl.float32)[:, None] * xv

    xl3 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    xl6 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    xl9 = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    for j in tl.static_range(7):
        xv = tl.load(x_ptr + s[:, None] * x_sn + (9 + j) * x_sd + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
        xl3 += tl.load(wig_ptr + e * 46 + (9 + j), mask=me, other=0.0).to(tl.float32)[:, None] * xv
        xl6 += tl.load(wig_ptr + e * 46 + (24 + j), mask=me, other=0.0).to(tl.float32)[:, None] * xv
        xl9 += tl.load(wig_ptr + e * 46 + (39 + j), mask=me, other=0.0).to(tl.float32)[:, None] * xv

    xls_s = (xl0, xl1, xl2, xl3)
    gys_s = (gy0, gy1, gy2, gy3)
    for i in tl.static_range(4):
        xi_cb = xls_s[i] * cb[None, :]
        for o in tl.static_range(4):
            tl.store(gkc_ptr + e * 25 + (i * 4 + o), tl.sum(xi_cb * gys_s[o], axis=1), mask=me)
    xls_m = (xl4, xl5, xl6)
    xls_p = (xl7, xl8, xl9)
    gys_m = (gy4, gy5, gy6)
    gys_p = (gy7, gy8, gy9)
    for i in tl.static_range(3):
        xm_cb = xls_m[i] * cb[None, :]
        xp_cb = xls_p[i] * cb[None, :]
        for o in tl.static_range(3):
            tl.store(gkc_ptr + e * 25 + (16 + i * 3 + o), tl.sum(xm_cb * gys_m[o] + xp_cb * gys_p[o], axis=1), mask=me)

    pcb_acc = tl.zeros((BLOCK_E, 32), dtype=tl.float32)
    for l in tl.static_range(4):
        raw0 = (
            tl.load(kc_ptr + e * 25 + (l * 4 + 0), mask=me, other=0.0)[:, None] * gy0
            + tl.load(kc_ptr + e * 25 + (l * 4 + 1), mask=me, other=0.0)[:, None] * gy1
            + tl.load(kc_ptr + e * 25 + (l * 4 + 2), mask=me, other=0.0)[:, None] * gy2
            + tl.load(kc_ptr + e * 25 + (l * 4 + 3), mask=me, other=0.0)[:, None] * gy3
        )
        pcb_acc += raw0 * xls_s[l]
    for l_idx in tl.static_range(3):
        k0 = tl.load(kc_ptr + e * 25 + (16 + l_idx * 3 + 0), mask=me, other=0.0)[:, None]
        k1 = tl.load(kc_ptr + e * 25 + (16 + l_idx * 3 + 1), mask=me, other=0.0)[:, None]
        k2 = tl.load(kc_ptr + e * 25 + (16 + l_idx * 3 + 2), mask=me, other=0.0)[:, None]
        pcb_acc += (k0 * gy4 + k1 * gy5 + k2 * gy6) * xls_m[l_idx] + (k0 * gy7 + k1 * gy8 + k2 * gy9) * xls_p[l_idx]
    tl.store(pcb_ptr + e[:, None] * 32 + c[None, :], pcb_acc, mask=me[:, None])


@triton.jit
def _bwd_rot_l3_helper(
    l: tl.constexpr, n_j: tl.constexpr, base: tl.constexpr, m_off: tl.constexpr, p_off: tl.constexpr,
    e, me, c, s, cb, x_ptr, x_sn, x_sd, wig_ptr, kc_ptr, gxe_ptr, gw_ptr,
    gy0, gy1, gy2, gy3, gy4, gy5, gy6, gy7, gy8, gy9, BLOCK_E: tl.constexpr,
):
    raw0 = (
        tl.load(kc_ptr + e * 25 + (l * 4 + 0), mask=me, other=0.0)[:, None] * gy0
        + tl.load(kc_ptr + e * 25 + (l * 4 + 1), mask=me, other=0.0)[:, None] * gy1
        + tl.load(kc_ptr + e * 25 + (l * 4 + 2), mask=me, other=0.0)[:, None] * gy2
        + tl.load(kc_ptr + e * 25 + (l * 4 + 3), mask=me, other=0.0)[:, None] * gy3
    )
    k0 = tl.load(kc_ptr + e * 25 + (16 + (l - 1) * 3 + 0), mask=me, other=0.0)[:, None]
    k1 = tl.load(kc_ptr + e * 25 + (16 + (l - 1) * 3 + 1), mask=me, other=0.0)[:, None]
    k2 = tl.load(kc_ptr + e * 25 + (16 + (l - 1) * 3 + 2), mask=me, other=0.0)[:, None]
    rawm = k0 * gy4 + k1 * gy5 + k2 * gy6
    rawp = k0 * gy7 + k1 * gy8 + k2 * gy9
    g0 = raw0 * cb[None, :]
    gm = rawm * cb[None, :]
    gp = rawp * cb[None, :]
    for j in tl.static_range(n_j):
        col = base + j
        xv = tl.load(x_ptr + s[:, None] * x_sn + col * x_sd + c[None, :], mask=me[:, None], other=0.0)
        tl.store(gw_ptr + e * 46 + col, tl.sum(g0 * xv, axis=1), mask=me)
        tl.store(gw_ptr + e * 46 + m_off + j, tl.sum(gm * xv, axis=1), mask=me)
        tl.store(gw_ptr + e * 46 + p_off + j, tl.sum(gp * xv, axis=1), mask=me)
        gxr = (
            tl.load(wig_ptr + e * 46 + col, mask=me, other=0.0)[:, None] * g0
            + tl.load(wig_ptr + e * 46 + m_off + j, mask=me, other=0.0)[:, None] * gm
            + tl.load(wig_ptr + e * 46 + p_off + j, mask=me, other=0.0)[:, None] * gp
        )
        tl.store(gxe_ptr + e[:, None] * 512 + col * 32 + c[None, :], gxr, mask=me[:, None])


@triton.jit
def _rm_bwd_rot_l3_k(
    gu_ptr, gu1_ptr, x_ptr, src_ptr, wig_ptr, kc_ptr, cb_ptr,
    gxe_ptr, gw_ptr, n_edge, x_sn, x_sd, SPLIT_U: tl.constexpr, BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    e = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    me = e < n_edge
    c = tl.arange(0, 32)
    s = tl.load(src_ptr + e, mask=me, other=0)
    cb = tl.load(cb_ptr + c)
    M0: tl.constexpr = 128 if SPLIT_U else 320
    M1: tl.constexpr = 192 if SPLIT_U else 320
    U1_P = gu1_ptr if SPLIT_U else gu_ptr
    gy0 = tl.load(gu_ptr + e[:, None] * M0 + 0 * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy1 = tl.load(gu_ptr + e[:, None] * M0 + 1 * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy2 = tl.load(gu_ptr + e[:, None] * M0 + 2 * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy3 = tl.load(gu_ptr + e[:, None] * M0 + 3 * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy4 = tl.load(U1_P + e[:, None] * M1 + (0 if SPLIT_U else 4) * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy5 = tl.load(U1_P + e[:, None] * M1 + (1 if SPLIT_U else 5) * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy6 = tl.load(U1_P + e[:, None] * M1 + (2 if SPLIT_U else 6) * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy7 = tl.load(U1_P + e[:, None] * M1 + (3 if SPLIT_U else 7) * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy8 = tl.load(U1_P + e[:, None] * M1 + (4 if SPLIT_U else 8) * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy9 = tl.load(U1_P + e[:, None] * M1 + (5 if SPLIT_U else 9) * 32 + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)

    raw0_0 = (
        tl.load(kc_ptr + e * 25 + 0, mask=me, other=0.0)[:, None] * gy0
        + tl.load(kc_ptr + e * 25 + 1, mask=me, other=0.0)[:, None] * gy1
        + tl.load(kc_ptr + e * 25 + 2, mask=me, other=0.0)[:, None] * gy2
        + tl.load(kc_ptr + e * 25 + 3, mask=me, other=0.0)[:, None] * gy3
    )
    g0_0 = raw0_0 * cb[None, :]
    x0 = tl.load(x_ptr + s[:, None] * x_sn + 0 * x_sd + c[None, :], mask=me[:, None], other=0.0)
    w0 = tl.load(wig_ptr + e * 46 + 0, mask=me, other=0.0)
    tl.store(gxe_ptr + e[:, None] * 512 + 0 * 32 + c[None, :], w0[:, None] * g0_0, mask=me[:, None])
    tl.store(gw_ptr + e * 46 + 0, tl.sum(g0_0 * x0, axis=1), mask=me)
    _bwd_rot_l3_helper(1, 3, 1, 16, 31, e, me, c, s, cb, x_ptr, x_sn, x_sd, wig_ptr, kc_ptr, gxe_ptr, gw_ptr, gy0, gy1, gy2, gy3, gy4, gy5, gy6, gy7, gy8, gy9, BLOCK_E)
    _bwd_rot_l3_helper(2, 5, 4, 19, 34, e, me, c, s, cb, x_ptr, x_sn, x_sd, wig_ptr, kc_ptr, gxe_ptr, gw_ptr, gy0, gy1, gy2, gy3, gy4, gy5, gy6, gy7, gy8, gy9, BLOCK_E)
    _bwd_rot_l3_helper(3, 7, 9, 24, 39, e, me, c, s, cb, x_ptr, x_sn, x_sd, wig_ptr, kc_ptr, gxe_ptr, gw_ptr, gy0, gy1, gy2, gy3, gy4, gy5, gy6, gy7, gy8, gy9, BLOCK_E)


def rm_bwd_l3_r1(gu, x, src, wig, kc, cb, gxe, gw, gkc, pcb, compute_gw: bool = True, gu1=None) -> None:
    """Launch Triton rotate-mix backward for L=3, rank=1, n_focus=1, cf=32."""
    n_edge = src.shape[0]
    if n_edge == 0:
        return
    split_u = gu1 is not None
    gu1_arg = gu1 if split_u else gu
    if compute_gw:
        _rm_bwd_mix_l3_k[(triton.cdiv(n_edge, 8),)](
            gu, gu1_arg, x, src, wig, kc, cb, gkc, pcb,
            n_edge, x.stride(0), x.stride(1),
            SPLIT_U=split_u, BLOCK_E=8, num_warps=4,
        )
        _rm_bwd_rot_l3_k[(triton.cdiv(n_edge, 32),)](
            gu, gu1_arg, x, src, wig, kc, cb, gxe, gw,
            n_edge, x.stride(0), x.stride(1),
            SPLIT_U=split_u, BLOCK_E=32, num_warps=4,
        )
        return
    be = 16
    grid = (triton.cdiv(n_edge, be),)
    _rm_bwd_l3_r1_k[grid](
        gu, gu1_arg, x, src, wig, kc, cb, gxe, gw, gkc, pcb,
        n_edge, x.stride(0), x.stride(1),
        COMPUTE_GW=compute_gw, SPLIT_U=split_u, BLOCK_E=be, num_warps=4,
    )


@triton.jit
def _rm_bwd2_mix_gen_k(
    gu_ptr, gu1_ptr, x_ptr, hgx_ptr, src_ptr, wig_ptr, hgw_ptr, kc_ptr, hkc_ptr, cb_ptr,
    gkc_ptr, pcb_ptr, n_edge, x_sn, x_sd, h_sn, h_sd,
    L: tl.constexpr, CF: tl.constexpr, HAS_HGW: tl.constexpr, HAS_HKC: tl.constexpr, SPLIT_U: tl.constexpr, BLOCK_E: tl.constexpr,
):
    NS0: tl.constexpr = L + 1
    RED: tl.constexpr = 3 * L + 1
    DIM: tl.constexpr = NS0 * NS0
    NW: tl.constexpr = 3 * DIM - 2
    KC_S: tl.constexpr = NS0 * NS0 + L * L
    ROW_W: tl.constexpr = RED * CF
    pid = tl.program_id(0)
    e = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    me = e < n_edge
    c = tl.arange(0, CF)
    s = tl.load(src_ptr + e, mask=me, other=0)
    cb = tl.load(cb_ptr + c)

    M0: tl.constexpr = NS0 * CF if SPLIT_U else ROW_W
    M1: tl.constexpr = (2 * L) * CF if SPLIT_U else ROW_W
    U1_P = gu1_ptr if SPLIT_U else gu_ptr
    gy_s0 = tl.load(gu_ptr + e[:, None] * M0 + 0 * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_s1 = tl.load(gu_ptr + e[:, None] * M0 + 1 * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_s2 = tl.load(gu_ptr + e[:, None] * M0 + 2 * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_s3 = tl.load(gu_ptr + e[:, None] * M0 + 3 * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32) if L == 3 else tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    gy_m0 = tl.load(U1_P + e[:, None] * M1 + (0 if SPLIT_U else NS0 + 0) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_m1 = tl.load(U1_P + e[:, None] * M1 + (1 if SPLIT_U else NS0 + 1) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_m2 = tl.load(U1_P + e[:, None] * M1 + (2 if SPLIT_U else NS0 + 2) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32) if L == 3 else tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    gy_p0 = tl.load(U1_P + e[:, None] * M1 + (L + 0 if SPLIT_U else NS0 + L + 0) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_p1 = tl.load(U1_P + e[:, None] * M1 + (L + 1 if SPLIT_U else NS0 + L + 1) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_p2 = tl.load(U1_P + e[:, None] * M1 + (L + 2 if SPLIT_U else NS0 + L + 2) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32) if L == 3 else tl.zeros((BLOCK_E, CF), dtype=tl.float32)

    x0 = tl.load(x_ptr + s[:, None] * x_sn + 0 * x_sd + c[None, :], mask=me[:, None], other=0.0)
    hx0 = tl.load(hgx_ptr + s[:, None] * h_sn + 0 * h_sd + c[None, :], mask=me[:, None], other=0.0)
    w0 = tl.load(wig_ptr + e * NW + 0, mask=me, other=0.0)[:, None]
    xl0 = w0 * hx0 + (tl.load(hgw_ptr + e * NW + 0, mask=me, other=0.0)[:, None] * x0 if HAS_HGW else 0.0)
    xlx0 = w0 * x0

    xl1 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    xlm1 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    xlp1 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    xlx1 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    xlxm1 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    xlxp1 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    for j in tl.static_range(3):
        xv = tl.load(x_ptr + s[:, None] * x_sn + (1 + j) * x_sd + c[None, :], mask=me[:, None], other=0.0)
        hv = tl.load(hgx_ptr + s[:, None] * h_sn + (1 + j) * h_sd + c[None, :], mask=me[:, None], other=0.0)
        w_0 = tl.load(wig_ptr + e * NW + (1 + j), mask=me, other=0.0)[:, None]
        w_m = tl.load(wig_ptr + e * NW + (DIM + j), mask=me, other=0.0)[:, None]
        w_p = tl.load(wig_ptr + e * NW + (2 * DIM - 1 + j), mask=me, other=0.0)[:, None]
        xl1 += w_0 * hv
        xlm1 += w_m * hv
        xlp1 += w_p * hv
        if HAS_HKC:
            xlx1 += w_0 * xv
            xlxm1 += w_m * xv
            xlxp1 += w_p * xv
        if HAS_HGW:
            xl1 += tl.load(hgw_ptr + e * NW + (1 + j), mask=me, other=0.0)[:, None] * xv
            xlm1 += tl.load(hgw_ptr + e * NW + (DIM + j), mask=me, other=0.0)[:, None] * xv
            xlp1 += tl.load(hgw_ptr + e * NW + (2 * DIM - 1 + j), mask=me, other=0.0)[:, None] * xv

    xl2 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    xlm2 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    xlp2 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    xlx2 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    xlxm2 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    xlxp2 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    for j in tl.static_range(5):
        xv = tl.load(x_ptr + s[:, None] * x_sn + (4 + j) * x_sd + c[None, :], mask=me[:, None], other=0.0)
        hv = tl.load(hgx_ptr + s[:, None] * h_sn + (4 + j) * h_sd + c[None, :], mask=me[:, None], other=0.0)
        w_0 = tl.load(wig_ptr + e * NW + (4 + j), mask=me, other=0.0)[:, None]
        w_m = tl.load(wig_ptr + e * NW + (DIM + 3 + j), mask=me, other=0.0)[:, None]
        w_p = tl.load(wig_ptr + e * NW + (2 * DIM + 2 + j), mask=me, other=0.0)[:, None]
        xl2 += w_0 * hv
        xlm2 += w_m * hv
        xlp2 += w_p * hv
        if HAS_HKC:
            xlx2 += w_0 * xv
            xlxm2 += w_m * xv
            xlxp2 += w_p * xv
        if HAS_HGW:
            xl2 += tl.load(hgw_ptr + e * NW + (4 + j), mask=me, other=0.0)[:, None] * xv
            xlm2 += tl.load(hgw_ptr + e * NW + (DIM + 3 + j), mask=me, other=0.0)[:, None] * xv
            xlp2 += tl.load(hgw_ptr + e * NW + (2 * DIM + 2 + j), mask=me, other=0.0)[:, None] * xv

    if L == 2:
        xls_s = (xl0, xl1, xl2)
        gys_s = (gy_s0, gy_s1, gy_s2)
        for i in tl.static_range(3):
            xi_cb = xls_s[i] * cb[None, :]
            for o in tl.static_range(3):
                tl.store(gkc_ptr + e * KC_S + (i * 3 + o), tl.sum(xi_cb * gys_s[o], axis=1), mask=me)
        xls_m = (xlm1, xlm2)
        xls_p = (xlp1, xlp2)
        gys_m = (gy_m0, gy_m1)
        gys_p = (gy_p0, gy_p1)
        for i in tl.static_range(2):
            xm_cb = xls_m[i] * cb[None, :]
            xp_cb = xls_p[i] * cb[None, :]
            for o in tl.static_range(2):
                tl.store(gkc_ptr + e * KC_S + (9 + i * 2 + o), tl.sum(xm_cb * gys_m[o] + xp_cb * gys_p[o], axis=1), mask=me)
        pcb_acc = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
        xlxs_s = (xlx0, xlx1, xlx2)
        for l in tl.static_range(3):
            raw0 = (
                tl.load(kc_ptr + e * KC_S + (l * 3 + 0), mask=me, other=0.0)[:, None] * gy_s0
                + tl.load(kc_ptr + e * KC_S + (l * 3 + 1), mask=me, other=0.0)[:, None] * gy_s1
                + tl.load(kc_ptr + e * KC_S + (l * 3 + 2), mask=me, other=0.0)[:, None] * gy_s2
            )
            pcb_acc += raw0 * xls_s[l]
            if HAS_HKC:
                hraw0 = (
                    tl.load(hkc_ptr + e * KC_S + (l * 3 + 0), mask=me, other=0.0)[:, None] * gy_s0
                    + tl.load(hkc_ptr + e * KC_S + (l * 3 + 1), mask=me, other=0.0)[:, None] * gy_s1
                    + tl.load(hkc_ptr + e * KC_S + (l * 3 + 2), mask=me, other=0.0)[:, None] * gy_s2
                )
                pcb_acc += hraw0 * xlxs_s[l]
        xlxs_m = (xlxm1, xlxm2)
        xlxs_p = (xlxp1, xlxp2)
        for l_idx in tl.static_range(2):
            k0 = tl.load(kc_ptr + e * KC_S + (9 + l_idx * 2 + 0), mask=me, other=0.0)[:, None]
            k1 = tl.load(kc_ptr + e * KC_S + (9 + l_idx * 2 + 1), mask=me, other=0.0)[:, None]
            pcb_acc += (k0 * gy_m0 + k1 * gy_m1) * xls_m[l_idx] + (k0 * gy_p0 + k1 * gy_p1) * xls_p[l_idx]
            if HAS_HKC:
                hk0 = tl.load(hkc_ptr + e * KC_S + (9 + l_idx * 2 + 0), mask=me, other=0.0)[:, None]
                hk1 = tl.load(hkc_ptr + e * KC_S + (9 + l_idx * 2 + 1), mask=me, other=0.0)[:, None]
                pcb_acc += (hk0 * gy_m0 + hk1 * gy_m1) * xlxs_m[l_idx] + (hk0 * gy_p0 + hk1 * gy_p1) * xlxs_p[l_idx]
        tl.store(pcb_ptr + e[:, None] * CF + c[None, :], pcb_acc, mask=me[:, None])
    else:
        xl3 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
        xlm3 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
        xlp3 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
        xlx3 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
        xlxm3 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
        xlxp3 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
        for j in tl.static_range(7):
            xv = tl.load(x_ptr + s[:, None] * x_sn + (9 + j) * x_sd + c[None, :], mask=me[:, None], other=0.0)
            hv = tl.load(hgx_ptr + s[:, None] * h_sn + (9 + j) * h_sd + c[None, :], mask=me[:, None], other=0.0)
            w_0 = tl.load(wig_ptr + e * NW + (9 + j), mask=me, other=0.0)[:, None]
            w_m = tl.load(wig_ptr + e * NW + (DIM + 8 + j), mask=me, other=0.0)[:, None]
            w_p = tl.load(wig_ptr + e * NW + (2 * DIM + 7 + j), mask=me, other=0.0)[:, None]
            xl3 += w_0 * hv
            xlm3 += w_m * hv
            xlp3 += w_p * hv
            if HAS_HKC:
                xlx3 += w_0 * xv
                xlxm3 += w_m * xv
                xlxp3 += w_p * xv
            if HAS_HGW:
                xl3 += tl.load(hgw_ptr + e * NW + (9 + j), mask=me, other=0.0)[:, None] * xv
                xlm3 += tl.load(hgw_ptr + e * NW + (DIM + 8 + j), mask=me, other=0.0)[:, None] * xv
                xlp3 += tl.load(hgw_ptr + e * NW + (2 * DIM + 7 + j), mask=me, other=0.0)[:, None] * xv
        xls_s = (xl0, xl1, xl2, xl3)
        gys_s = (gy_s0, gy_s1, gy_s2, gy_s3)
        for i in tl.static_range(4):
            xi_cb = xls_s[i] * cb[None, :]
            for o in tl.static_range(4):
                tl.store(gkc_ptr + e * KC_S + (i * 4 + o), tl.sum(xi_cb * gys_s[o], axis=1), mask=me)
        xls_m = (xlm1, xlm2, xlm3)
        xls_p = (xlp1, xlp2, xlp3)
        gys_m = (gy_m0, gy_m1, gy_m2)
        gys_p = (gy_p0, gy_p1, gy_p2)
        for i in tl.static_range(3):
            xm_cb = xls_m[i] * cb[None, :]
            xp_cb = xls_p[i] * cb[None, :]
            for o in tl.static_range(3):
                tl.store(gkc_ptr + e * KC_S + (16 + i * 3 + o), tl.sum(xm_cb * gys_m[o] + xp_cb * gys_p[o], axis=1), mask=me)
        pcb_acc = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
        xlxs_s = (xlx0, xlx1, xlx2, xlx3)
        for l in tl.static_range(4):
            raw0 = (
                tl.load(kc_ptr + e * KC_S + (l * 4 + 0), mask=me, other=0.0)[:, None] * gy_s0
                + tl.load(kc_ptr + e * KC_S + (l * 4 + 1), mask=me, other=0.0)[:, None] * gy_s1
                + tl.load(kc_ptr + e * KC_S + (l * 4 + 2), mask=me, other=0.0)[:, None] * gy_s2
                + tl.load(kc_ptr + e * KC_S + (l * 4 + 3), mask=me, other=0.0)[:, None] * gy_s3
            )
            pcb_acc += raw0 * xls_s[l]
            if HAS_HKC:
                hraw0 = (
                    tl.load(hkc_ptr + e * KC_S + (l * 4 + 0), mask=me, other=0.0)[:, None] * gy_s0
                    + tl.load(hkc_ptr + e * KC_S + (l * 4 + 1), mask=me, other=0.0)[:, None] * gy_s1
                    + tl.load(hkc_ptr + e * KC_S + (l * 4 + 2), mask=me, other=0.0)[:, None] * gy_s2
                    + tl.load(hkc_ptr + e * KC_S + (l * 4 + 3), mask=me, other=0.0)[:, None] * gy_s3
                )
                pcb_acc += hraw0 * xlxs_s[l]
        xlxs_m = (xlxm1, xlxm2, xlxm3)
        xlxs_p = (xlxp1, xlxp2, xlxp3)
        for l_idx in tl.static_range(3):
            k0 = tl.load(kc_ptr + e * KC_S + (16 + l_idx * 3 + 0), mask=me, other=0.0)[:, None]
            k1 = tl.load(kc_ptr + e * KC_S + (16 + l_idx * 3 + 1), mask=me, other=0.0)[:, None]
            k2 = tl.load(kc_ptr + e * KC_S + (16 + l_idx * 3 + 2), mask=me, other=0.0)[:, None]
            pcb_acc += (k0 * gy_m0 + k1 * gy_m1 + k2 * gy_m2) * xls_m[l_idx] + (k0 * gy_p0 + k1 * gy_p1 + k2 * gy_p2) * xls_p[l_idx]
            if HAS_HKC:
                hk0 = tl.load(hkc_ptr + e * KC_S + (16 + l_idx * 3 + 0), mask=me, other=0.0)[:, None]
                hk1 = tl.load(hkc_ptr + e * KC_S + (16 + l_idx * 3 + 1), mask=me, other=0.0)[:, None]
                hk2 = tl.load(hkc_ptr + e * KC_S + (16 + l_idx * 3 + 2), mask=me, other=0.0)[:, None]
                pcb_acc += (hk0 * gy_m0 + hk1 * gy_m1 + hk2 * gy_m2) * xlxs_m[l_idx] + (hk0 * gy_p0 + hk1 * gy_p1 + hk2 * gy_p2) * xlxs_p[l_idx]
        tl.store(pcb_ptr + e[:, None] * CF + c[None, :], pcb_acc, mask=me[:, None])


@triton.jit
def _bwd2_rot_gen_helper(
    l: tl.constexpr, n_j: tl.constexpr, base: tl.constexpr, m_off: tl.constexpr, p_off: tl.constexpr,
    L: tl.constexpr, CF: tl.constexpr, DIM: tl.constexpr, NW: tl.constexpr, KC_S: tl.constexpr,
    e, me, c, s, cb, x_ptr, x_sn, x_sd, hgx_ptr, h_sn, h_sd, wig_ptr, hgw_ptr, kc_ptr, hkc_ptr,
    gxe_ptr, gw_ptr, gy_s0, gy_s1, gy_s2, gy_s3, gy_m0, gy_m1, gy_m2, gy_p0, gy_p1, gy_p2,
    HAS_HGW: tl.constexpr, HAS_HKC: tl.constexpr, BLOCK_E: tl.constexpr,
):
    NS0: tl.constexpr = L + 1
    raw0 = (
        tl.load(kc_ptr + e * KC_S + (l * NS0 + 0), mask=me, other=0.0)[:, None] * gy_s0
        + tl.load(kc_ptr + e * KC_S + (l * NS0 + 1), mask=me, other=0.0)[:, None] * gy_s1
        + tl.load(kc_ptr + e * KC_S + (l * NS0 + 2), mask=me, other=0.0)[:, None] * gy_s2
    )
    if L == 3:
        raw0 += tl.load(kc_ptr + e * KC_S + (l * NS0 + 3), mask=me, other=0.0)[:, None] * gy_s3
    g0k = raw0 * cb[None, :]
    k0 = tl.load(kc_ptr + e * KC_S + (NS0 * NS0 + (l - 1) * L + 0), mask=me, other=0.0)[:, None]
    k1 = tl.load(kc_ptr + e * KC_S + (NS0 * NS0 + (l - 1) * L + 1), mask=me, other=0.0)[:, None]
    rawm = k0 * gy_m0 + k1 * gy_m1
    rawp = k0 * gy_p0 + k1 * gy_p1
    if L == 3:
        k2 = tl.load(kc_ptr + e * KC_S + (NS0 * NS0 + (l - 1) * L + 2), mask=me, other=0.0)[:, None]
        rawm += k2 * gy_m2
        rawp += k2 * gy_p2
    gmk = rawm * cb[None, :]
    gpk = rawp * cb[None, :]
    if HAS_HKC:
        hraw0 = (
            tl.load(hkc_ptr + e * KC_S + (l * NS0 + 0), mask=me, other=0.0)[:, None] * gy_s0
            + tl.load(hkc_ptr + e * KC_S + (l * NS0 + 1), mask=me, other=0.0)[:, None] * gy_s1
            + tl.load(hkc_ptr + e * KC_S + (l * NS0 + 2), mask=me, other=0.0)[:, None] * gy_s2
        )
        if L == 3:
            hraw0 += tl.load(hkc_ptr + e * KC_S + (l * NS0 + 3), mask=me, other=0.0)[:, None] * gy_s3
        g0h = hraw0 * cb[None, :]
        hk0 = tl.load(hkc_ptr + e * KC_S + (NS0 * NS0 + (l - 1) * L + 0), mask=me, other=0.0)[:, None]
        hk1 = tl.load(hkc_ptr + e * KC_S + (NS0 * NS0 + (l - 1) * L + 1), mask=me, other=0.0)[:, None]
        hrawm = hk0 * gy_m0 + hk1 * gy_m1
        hrawp = hk0 * gy_p0 + hk1 * gy_p1
        if L == 3:
            hk2 = tl.load(hkc_ptr + e * KC_S + (NS0 * NS0 + (l - 1) * L + 2), mask=me, other=0.0)[:, None]
            hrawm += hk2 * gy_m2
            hrawp += hk2 * gy_p2
        gmh = hrawm * cb[None, :]
        gph = hrawp * cb[None, :]
    else:
        g0h = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
        gmh = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
        gph = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    for j in tl.static_range(n_j):
        col = base + j
        xv = tl.load(x_ptr + s[:, None] * x_sn + col * x_sd + c[None, :], mask=me[:, None], other=0.0)
        hv = tl.load(hgx_ptr + s[:, None] * h_sn + col * h_sd + c[None, :], mask=me[:, None], other=0.0)
        tl.store(gw_ptr + e * NW + col, tl.sum(g0k * hv + g0h * xv, axis=1), mask=me)
        tl.store(gw_ptr + e * NW + m_off + j, tl.sum(gmk * hv + gmh * xv, axis=1), mask=me)
        tl.store(gw_ptr + e * NW + p_off + j, tl.sum(gpk * hv + gph * xv, axis=1), mask=me)
        gxr = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
        if HAS_HGW:
            gxr += tl.load(hgw_ptr + e * NW + col, mask=me, other=0.0)[:, None] * g0k
            gxr += tl.load(hgw_ptr + e * NW + m_off + j, mask=me, other=0.0)[:, None] * gmk
            gxr += tl.load(hgw_ptr + e * NW + p_off + j, mask=me, other=0.0)[:, None] * gpk
        if HAS_HKC:
            gxr += tl.load(wig_ptr + e * NW + col, mask=me, other=0.0)[:, None] * g0h
            gxr += tl.load(wig_ptr + e * NW + m_off + j, mask=me, other=0.0)[:, None] * gmh
            gxr += tl.load(wig_ptr + e * NW + p_off + j, mask=me, other=0.0)[:, None] * gph
        tl.store(gxe_ptr + e[:, None] * (DIM * CF) + col * CF + c[None, :], gxr, mask=me[:, None])


@triton.jit
def _rm_bwd2_rot_gen_k(
    gu_ptr, gu1_ptr, x_ptr, hgx_ptr, src_ptr, wig_ptr, hgw_ptr, kc_ptr, hkc_ptr, cb_ptr,
    gxe_ptr, gw_ptr, n_edge, x_sn, x_sd, h_sn, h_sd,
    L: tl.constexpr, CF: tl.constexpr, HAS_HGW: tl.constexpr, HAS_HKC: tl.constexpr, SPLIT_U: tl.constexpr, BLOCK_E: tl.constexpr,
):
    NS0: tl.constexpr = L + 1
    RED: tl.constexpr = 3 * L + 1
    DIM: tl.constexpr = NS0 * NS0
    NW: tl.constexpr = 3 * DIM - 2
    KC_S: tl.constexpr = NS0 * NS0 + L * L
    ROW_W: tl.constexpr = RED * CF
    pid = tl.program_id(0)
    e = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    me = e < n_edge
    c = tl.arange(0, CF)
    s = tl.load(src_ptr + e, mask=me, other=0)
    cb = tl.load(cb_ptr + c)

    M0: tl.constexpr = NS0 * CF if SPLIT_U else ROW_W
    M1: tl.constexpr = (2 * L) * CF if SPLIT_U else ROW_W
    U1_P = gu1_ptr if SPLIT_U else gu_ptr
    gy_s0 = tl.load(gu_ptr + e[:, None] * M0 + 0 * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_s1 = tl.load(gu_ptr + e[:, None] * M0 + 1 * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_s2 = tl.load(gu_ptr + e[:, None] * M0 + 2 * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_s3 = tl.load(gu_ptr + e[:, None] * M0 + 3 * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32) if L == 3 else tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    gy_m0 = tl.load(U1_P + e[:, None] * M1 + (0 if SPLIT_U else NS0 + 0) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_m1 = tl.load(U1_P + e[:, None] * M1 + (1 if SPLIT_U else NS0 + 1) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_m2 = tl.load(U1_P + e[:, None] * M1 + (2 if SPLIT_U else NS0 + 2) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32) if L == 3 else tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    gy_p0 = tl.load(U1_P + e[:, None] * M1 + (L + 0 if SPLIT_U else NS0 + L + 0) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_p1 = tl.load(U1_P + e[:, None] * M1 + (L + 1 if SPLIT_U else NS0 + L + 1) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_p2 = tl.load(U1_P + e[:, None] * M1 + (L + 2 if SPLIT_U else NS0 + L + 2) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32) if L == 3 else tl.zeros((BLOCK_E, CF), dtype=tl.float32)

    raw0_0 = (
        tl.load(kc_ptr + e * KC_S + 0, mask=me, other=0.0)[:, None] * gy_s0
        + tl.load(kc_ptr + e * KC_S + 1, mask=me, other=0.0)[:, None] * gy_s1
        + tl.load(kc_ptr + e * KC_S + 2, mask=me, other=0.0)[:, None] * gy_s2
    )
    if L == 3:
        raw0_0 += tl.load(kc_ptr + e * KC_S + 3, mask=me, other=0.0)[:, None] * gy_s3
    g0k_0 = raw0_0 * cb[None, :]
    if HAS_HKC:
        hraw0_0 = (
            tl.load(hkc_ptr + e * KC_S + 0, mask=me, other=0.0)[:, None] * gy_s0
            + tl.load(hkc_ptr + e * KC_S + 1, mask=me, other=0.0)[:, None] * gy_s1
            + tl.load(hkc_ptr + e * KC_S + 2, mask=me, other=0.0)[:, None] * gy_s2
        )
        if L == 3:
            hraw0_0 += tl.load(hkc_ptr + e * KC_S + 3, mask=me, other=0.0)[:, None] * gy_s3
        g0h_0 = hraw0_0 * cb[None, :]
    else:
        g0h_0 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    x0 = tl.load(x_ptr + s[:, None] * x_sn + 0 * x_sd + c[None, :], mask=me[:, None], other=0.0)
    hx0 = tl.load(hgx_ptr + s[:, None] * h_sn + 0 * h_sd + c[None, :], mask=me[:, None], other=0.0)
    tl.store(gw_ptr + e * NW + 0, tl.sum(g0k_0 * hx0 + g0h_0 * x0, axis=1), mask=me)
    gxr0 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    if HAS_HGW:
        gxr0 += tl.load(hgw_ptr + e * NW + 0, mask=me, other=0.0)[:, None] * g0k_0
    if HAS_HKC:
        gxr0 += tl.load(wig_ptr + e * NW + 0, mask=me, other=0.0)[:, None] * g0h_0
    tl.store(gxe_ptr + e[:, None] * (DIM * CF) + 0 * CF + c[None, :], gxr0, mask=me[:, None])

    _bwd2_rot_gen_helper(
        1, 3, 1, DIM, 2 * DIM - 1, L, CF, DIM, NW, KC_S, e, me, c, s, cb,
        x_ptr, x_sn, x_sd, hgx_ptr, h_sn, h_sd, wig_ptr, hgw_ptr, kc_ptr, hkc_ptr,
        gxe_ptr, gw_ptr, gy_s0, gy_s1, gy_s2, gy_s3, gy_m0, gy_m1, gy_m2, gy_p0, gy_p1, gy_p2,
        HAS_HGW, HAS_HKC, BLOCK_E,
    )
    _bwd2_rot_gen_helper(
        2, 5, 4, DIM + 3, 2 * DIM + 2, L, CF, DIM, NW, KC_S, e, me, c, s, cb,
        x_ptr, x_sn, x_sd, hgx_ptr, h_sn, h_sd, wig_ptr, hgw_ptr, kc_ptr, hkc_ptr,
        gxe_ptr, gw_ptr, gy_s0, gy_s1, gy_s2, gy_s3, gy_m0, gy_m1, gy_m2, gy_p0, gy_p1, gy_p2,
        HAS_HGW, HAS_HKC, BLOCK_E,
    )
    if L == 3:
        _bwd2_rot_gen_helper(
            3, 7, 9, DIM + 8, 2 * DIM + 7, L, CF, DIM, NW, KC_S, e, me, c, s, cb,
            x_ptr, x_sn, x_sd, hgx_ptr, h_sn, h_sd, wig_ptr, hgw_ptr, kc_ptr, hkc_ptr,
            gxe_ptr, gw_ptr, gy_s0, gy_s1, gy_s2, gy_s3, gy_m0, gy_m1, gy_m2, gy_p0, gy_p1, gy_p2,
            HAS_HGW, HAS_HKC, BLOCK_E,
        )


@triton.jit
def _bwd2_rot_nogw_helper(
    l: tl.constexpr, n_j: tl.constexpr, base: tl.constexpr, m_off: tl.constexpr, p_off: tl.constexpr,
    L: tl.constexpr, CF: tl.constexpr, DIM: tl.constexpr, NW: tl.constexpr, KC_S: tl.constexpr,
    e, me, c, cb, wig_ptr, hgw_ptr, kc_ptr, hkc_ptr,
    gxe_ptr, gy_s0, gy_s1, gy_s2, gy_s3, gy_m0, gy_m1, gy_m2, gy_p0, gy_p1, gy_p2,
    HAS_HGW: tl.constexpr, HAS_HKC: tl.constexpr, BLOCK_E: tl.constexpr,
):
    NS0: tl.constexpr = L + 1
    raw0 = (
        tl.load(kc_ptr + e * KC_S + (l * NS0 + 0), mask=me, other=0.0)[:, None] * gy_s0
        + tl.load(kc_ptr + e * KC_S + (l * NS0 + 1), mask=me, other=0.0)[:, None] * gy_s1
        + tl.load(kc_ptr + e * KC_S + (l * NS0 + 2), mask=me, other=0.0)[:, None] * gy_s2
    )
    if L == 3:
        raw0 += tl.load(kc_ptr + e * KC_S + (l * NS0 + 3), mask=me, other=0.0)[:, None] * gy_s3
    g0k = raw0 * cb[None, :]
    k0 = tl.load(kc_ptr + e * KC_S + (NS0 * NS0 + (l - 1) * L + 0), mask=me, other=0.0)[:, None]
    k1 = tl.load(kc_ptr + e * KC_S + (NS0 * NS0 + (l - 1) * L + 1), mask=me, other=0.0)[:, None]
    rawm = k0 * gy_m0 + k1 * gy_m1
    rawp = k0 * gy_p0 + k1 * gy_p1
    if L == 3:
        k2 = tl.load(kc_ptr + e * KC_S + (NS0 * NS0 + (l - 1) * L + 2), mask=me, other=0.0)[:, None]
        rawm += k2 * gy_m2
        rawp += k2 * gy_p2
    gmk = rawm * cb[None, :]
    gpk = rawp * cb[None, :]
    if HAS_HKC:
        hraw0 = (
            tl.load(hkc_ptr + e * KC_S + (l * NS0 + 0), mask=me, other=0.0)[:, None] * gy_s0
            + tl.load(hkc_ptr + e * KC_S + (l * NS0 + 1), mask=me, other=0.0)[:, None] * gy_s1
            + tl.load(hkc_ptr + e * KC_S + (l * NS0 + 2), mask=me, other=0.0)[:, None] * gy_s2
        )
        if L == 3:
            hraw0 += tl.load(hkc_ptr + e * KC_S + (l * NS0 + 3), mask=me, other=0.0)[:, None] * gy_s3
        g0h = hraw0 * cb[None, :]
        hk0 = tl.load(hkc_ptr + e * KC_S + (NS0 * NS0 + (l - 1) * L + 0), mask=me, other=0.0)[:, None]
        hk1 = tl.load(hkc_ptr + e * KC_S + (NS0 * NS0 + (l - 1) * L + 1), mask=me, other=0.0)[:, None]
        hrawm = hk0 * gy_m0 + hk1 * gy_m1
        hrawp = hk0 * gy_p0 + hk1 * gy_p1
        if L == 3:
            hk2 = tl.load(hkc_ptr + e * KC_S + (NS0 * NS0 + (l - 1) * L + 2), mask=me, other=0.0)[:, None]
            hrawm += hk2 * gy_m2
            hrawp += hk2 * gy_p2
        gmh = hrawm * cb[None, :]
        gph = hrawp * cb[None, :]
    else:
        g0h = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
        gmh = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
        gph = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    for j in tl.static_range(n_j):
        col = base + j
        gxr = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
        if HAS_HGW:
            gxr += tl.load(hgw_ptr + e * NW + col, mask=me, other=0.0)[:, None] * g0k
            gxr += tl.load(hgw_ptr + e * NW + m_off + j, mask=me, other=0.0)[:, None] * gmk
            gxr += tl.load(hgw_ptr + e * NW + p_off + j, mask=me, other=0.0)[:, None] * gpk
        if HAS_HKC:
            gxr += tl.load(wig_ptr + e * NW + col, mask=me, other=0.0)[:, None] * g0h
            gxr += tl.load(wig_ptr + e * NW + m_off + j, mask=me, other=0.0)[:, None] * gmh
            gxr += tl.load(wig_ptr + e * NW + p_off + j, mask=me, other=0.0)[:, None] * gph
        tl.store(gxe_ptr + e[:, None] * (DIM * CF) + col * CF + c[None, :], gxr, mask=me[:, None])


@triton.jit
def _rm_bwd2_rot_nogw_k(
    gu_ptr, gu1_ptr, wig_ptr, hgw_ptr, kc_ptr, hkc_ptr, cb_ptr,
    gxe_ptr, n_edge, L: tl.constexpr, CF: tl.constexpr,
    HAS_HGW: tl.constexpr, HAS_HKC: tl.constexpr, SPLIT_U: tl.constexpr, BLOCK_E: tl.constexpr,
):
    NS0: tl.constexpr = L + 1
    RED: tl.constexpr = 3 * L + 1
    DIM: tl.constexpr = NS0 * NS0
    NW: tl.constexpr = 3 * DIM - 2
    KC_S: tl.constexpr = NS0 * NS0 + L * L
    pid = tl.program_id(0)
    e = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    me = e < n_edge
    c = tl.arange(0, CF)
    cb = tl.load(cb_ptr + c)
    M0: tl.constexpr = NS0 * CF if SPLIT_U else RED * CF
    M1: tl.constexpr = (2 * L) * CF if SPLIT_U else RED * CF
    U1_P = gu1_ptr if SPLIT_U else gu_ptr
    U1_O: tl.constexpr = 0 if SPLIT_U else NS0
    gy_s0 = tl.load(gu_ptr + e[:, None] * M0 + 0 * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_s1 = tl.load(gu_ptr + e[:, None] * M0 + 1 * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_s2 = tl.load(gu_ptr + e[:, None] * M0 + 2 * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_s3 = tl.load(gu_ptr + e[:, None] * M0 + 3 * CF + c[None, :], mask=me[:, None] & (L == 3), other=0.0).to(tl.float32)
    gy_m0 = tl.load(U1_P + e[:, None] * M1 + (U1_O + 0) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_m1 = tl.load(U1_P + e[:, None] * M1 + (U1_O + 1) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_m2 = tl.load(U1_P + e[:, None] * M1 + (U1_O + 2) * CF + c[None, :], mask=me[:, None] & (L == 3), other=0.0).to(tl.float32)
    gy_p0 = tl.load(U1_P + e[:, None] * M1 + (U1_O + L + 0) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_p1 = tl.load(U1_P + e[:, None] * M1 + (U1_O + L + 1) * CF + c[None, :], mask=me[:, None], other=0.0).to(tl.float32)
    gy_p2 = tl.load(U1_P + e[:, None] * M1 + (U1_O + L + 2) * CF + c[None, :], mask=me[:, None] & (L == 3), other=0.0).to(tl.float32)
    raw0_0 = (
        tl.load(kc_ptr + e * KC_S + 0, mask=me, other=0.0)[:, None] * gy_s0
        + tl.load(kc_ptr + e * KC_S + 1, mask=me, other=0.0)[:, None] * gy_s1
        + tl.load(kc_ptr + e * KC_S + 2, mask=me, other=0.0)[:, None] * gy_s2
    )
    if L == 3:
        raw0_0 += tl.load(kc_ptr + e * KC_S + 3, mask=me, other=0.0)[:, None] * gy_s3
    g0k_0 = raw0_0 * cb[None, :]
    if HAS_HKC:
        hraw0_0 = (
            tl.load(hkc_ptr + e * KC_S + 0, mask=me, other=0.0)[:, None] * gy_s0
            + tl.load(hkc_ptr + e * KC_S + 1, mask=me, other=0.0)[:, None] * gy_s1
            + tl.load(hkc_ptr + e * KC_S + 2, mask=me, other=0.0)[:, None] * gy_s2
        )
        if L == 3:
            hraw0_0 += tl.load(hkc_ptr + e * KC_S + 3, mask=me, other=0.0)[:, None] * gy_s3
        g0h_0 = hraw0_0 * cb[None, :]
    else:
        g0h_0 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    gxr0 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    if HAS_HGW:
        gxr0 += tl.load(hgw_ptr + e * NW + 0, mask=me, other=0.0)[:, None] * g0k_0
    if HAS_HKC:
        gxr0 += tl.load(wig_ptr + e * NW + 0, mask=me, other=0.0)[:, None] * g0h_0
    tl.store(gxe_ptr + e[:, None] * (DIM * CF) + 0 * CF + c[None, :], gxr0, mask=me[:, None])
    _bwd2_rot_nogw_helper(1, 3, 1, DIM, 2 * DIM - 1, L, CF, DIM, NW, KC_S, e, me, c, cb, wig_ptr, hgw_ptr, kc_ptr, hkc_ptr, gxe_ptr, gy_s0, gy_s1, gy_s2, gy_s3, gy_m0, gy_m1, gy_m2, gy_p0, gy_p1, gy_p2, HAS_HGW, HAS_HKC, BLOCK_E)
    _bwd2_rot_nogw_helper(2, 5, 4, DIM + 3, 2 * DIM + 2, L, CF, DIM, NW, KC_S, e, me, c, cb, wig_ptr, hgw_ptr, kc_ptr, hkc_ptr, gxe_ptr, gy_s0, gy_s1, gy_s2, gy_s3, gy_m0, gy_m1, gy_m2, gy_p0, gy_p1, gy_p2, HAS_HGW, HAS_HKC, BLOCK_E)
    if L == 3:
        _bwd2_rot_nogw_helper(3, 7, 9, DIM + 8, 2 * DIM + 7, L, CF, DIM, NW, KC_S, e, me, c, cb, wig_ptr, hgw_ptr, kc_ptr, hkc_ptr, gxe_ptr, gy_s0, gy_s1, gy_s2, gy_s3, gy_m0, gy_m1, gy_m2, gy_p0, gy_p1, gy_p2, HAS_HGW, HAS_HKC, BLOCK_E)


def rm_bwd2_r1(gu, x, hgx, src, wig, hgw, kc, hkc, cb, gxe, gw, gkc, pcb, lmax: int, cf: int, gu1=None, compute_gw: bool = True) -> None:
    """Launch Triton rotate-mix 2nd-order backward for L in (2, 3), rank=1, n_focus=1, cf in (32, 64)."""
    if lmax == 3 and cf == 32 and compute_gw:
        rm_bwd2_l3_r1(gu, x, hgx, src, wig, hgw, kc, hkc, cb, gxe, gw, gkc, pcb, gu1=gu1)
        return
    n_edge = src.shape[0]
    if n_edge == 0:
        return
    has_hgw = hgw is not None
    has_hkc = hkc is not None
    hgw_arg = hgw if has_hgw else wig
    hkc_arg = hkc if has_hkc else kc
    split_u = gu1 is not None
    gu1_arg = gu1 if split_u else gu
    be_mix = 4 if cf == 64 else 8
    be_rot = 8
    if lmax == 3 and cf == 32:
        _rm_bwd2_mix_l3_r1_k[(triton.cdiv(n_edge, be_mix),)](
            gu, gu1_arg, x, hgx, src, wig, hgw_arg, kc, hkc_arg, cb, gkc, pcb,
            n_edge, x.stride(0), x.stride(1), hgx.stride(0), hgx.stride(1),
            HAS_HGW=has_hgw, HAS_HKC=has_hkc, SPLIT_U=split_u, BLOCK_E=be_mix, num_warps=4,
        )
    else:
        _rm_bwd2_mix_gen_k[(triton.cdiv(n_edge, be_mix),)](
            gu, gu1_arg, x, hgx, src, wig, hgw_arg, kc, hkc_arg, cb, gkc, pcb,
            n_edge, x.stride(0), x.stride(1), hgx.stride(0), hgx.stride(1),
            L=lmax, CF=cf, HAS_HGW=has_hgw, HAS_HKC=has_hkc, SPLIT_U=split_u, BLOCK_E=be_mix, num_warps=4,
        )
    if compute_gw:
        _rm_bwd2_rot_gen_k[(triton.cdiv(n_edge, be_rot),)](
            gu, gu1_arg, x, hgx, src, wig, hgw_arg, kc, hkc_arg, cb, gxe, gw,
            n_edge, x.stride(0), x.stride(1), hgx.stride(0), hgx.stride(1),
            L=lmax, CF=cf, HAS_HGW=has_hgw, HAS_HKC=has_hkc, SPLIT_U=split_u, BLOCK_E=be_rot, num_warps=4,
        )
    else:
        _rm_bwd2_rot_nogw_k[(triton.cdiv(n_edge, be_rot),)](
            gu, gu1_arg, wig, hgw_arg, kc, hkc_arg, cb, gxe,
            n_edge, L=lmax, CF=cf, HAS_HGW=has_hgw, HAS_HKC=has_hkc, SPLIT_U=split_u, BLOCK_E=be_rot, num_warps=4,
        )


@triton.jit
def _rm_fwd_gf_bf16_k(
    x_ptr, src_ptr, wig_ptr, kc_ptr, cb_ptr, gf_ptr,
    n_edge, x_sn, x_sd,
    L: tl.constexpr, CF: tl.constexpr, BLOCK_E: tl.constexpr,
):
    NS0: tl.constexpr = L + 1
    DIM: tl.constexpr = NS0 * NS0
    NW: tl.constexpr = 3 * DIM - 2
    KC_S: tl.constexpr = DIM + L * L
    pid = tl.program_id(0)
    e = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    me = e < n_edge
    c = tl.arange(0, CF)
    s = tl.load(src_ptr + e, mask=me, other=0)
    cb = tl.load(cb_ptr + c)

    x0 = tl.load(x_ptr + s[:, None] * x_sn + 0 * x_sd + c[None, :], mask=me[:, None], other=0.0)
    xl0c = (tl.load(wig_ptr + e * NW + 0, mask=me, other=0.0)[:, None] * x0) * cb[None, :]
    acc = tl.load(kc_ptr + e * KC_S + 0, mask=me, other=0.0)[:, None] * xl0c

    xl1 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    for j in tl.static_range(3):
        xv = tl.load(x_ptr + s[:, None] * x_sn + (1 + j) * x_sd + c[None, :], mask=me[:, None], other=0.0)
        xl1 += tl.load(wig_ptr + e * NW + (1 + j), mask=me, other=0.0)[:, None] * xv
    acc += tl.load(kc_ptr + e * KC_S + NS0, mask=me, other=0.0)[:, None] * (xl1 * cb[None, :])

    xl2 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
    for j in tl.static_range(5):
        xv = tl.load(x_ptr + s[:, None] * x_sn + (4 + j) * x_sd + c[None, :], mask=me[:, None], other=0.0)
        xl2 += tl.load(wig_ptr + e * NW + (4 + j), mask=me, other=0.0)[:, None] * xv
    acc += tl.load(kc_ptr + e * KC_S + 2 * NS0, mask=me, other=0.0)[:, None] * (xl2 * cb[None, :])

    if L == 3:
        xl3 = tl.zeros((BLOCK_E, CF), dtype=tl.float32)
        for j in tl.static_range(7):
            xv = tl.load(x_ptr + s[:, None] * x_sn + (9 + j) * x_sd + c[None, :], mask=me[:, None], other=0.0)
            xl3 += tl.load(wig_ptr + e * NW + (9 + j), mask=me, other=0.0)[:, None] * xv
        acc += tl.load(kc_ptr + e * KC_S + 3 * NS0, mask=me, other=0.0)[:, None] * (xl3 * cb[None, :])

    tl.store(gf_ptr + e[:, None] * CF + c[None, :], acc.to(tl.bfloat16), mask=me[:, None])


def rm_fwd_gf_bf16(x, src, wig, kc, cb, gf_bf16, lmax: int, cf: int) -> None:
    """Launch Triton rotate-mix forward computing only y_s0 (gf) in bfloat16."""
    n_edge = src.shape[0]
    if n_edge == 0:
        return
    be = 16 if cf == 64 else 8
    _rm_fwd_gf_bf16_k[(triton.cdiv(n_edge, be),)](
        x, src, wig, kc, cb, gf_bf16,
        n_edge, x.stride(0), x.stride(1),
        L=lmax, CF=cf, BLOCK_E=be, num_warps=4,
    )
