# SPDX-License-Identifier: LGPL-3.0-or-later
"""Split contiguous (m0, m1) BF16 Tensor-Core mixing kernels for SEZM."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _gate_fwd_split_k(
    z0_ptr, z1_ptr, q_ptr, u0_ptr, u1_ptr,
    FE, L: tl.constexpr, CF: tl.constexpr, BE: tl.constexpr,
):
    M0: tl.constexpr = (L + 1) * CF
    M1: tl.constexpr = 2 * L * CF
    LG: tl.constexpr = L * CF
    pid = tl.program_id(0)
    fe = pid * BE + tl.arange(0, BE)
    m = fe < FE
    c = tl.arange(0, CF)
    off0 = fe[:, None] * M0 + c[None, :]
    z0s = tl.load(z0_ptr + off0, mask=m[:, None], other=0.0).to(tl.float32)
    u0s = tl.load(u0_ptr + off0, mask=m[:, None], other=0.0).to(tl.float32)
    tl.store(u0_ptr + off0, (u0s + z0s * tl.sigmoid(z0s)).to(tl.bfloat16), mask=m[:, None])
    for gi in tl.static_range(L):
        sg = tl.sigmoid(tl.load(q_ptr + fe[:, None] * LG + gi * CF + c[None, :], mask=m[:, None], other=0.0).to(tl.float32))
        r0 = fe[:, None] * M0 + (1 + gi) * CF + c[None, :]
        rn = fe[:, None] * M1 + gi * CF + c[None, :]
        rp = fe[:, None] * M1 + (L + gi) * CF + c[None, :]
        z0v = tl.load(z0_ptr + r0, mask=m[:, None], other=0.0).to(tl.float32)
        znv = tl.load(z1_ptr + rn, mask=m[:, None], other=0.0).to(tl.float32)
        zpv = tl.load(z1_ptr + rp, mask=m[:, None], other=0.0).to(tl.float32)
        u0v = tl.load(u0_ptr + r0, mask=m[:, None], other=0.0).to(tl.float32)
        unv = tl.load(u1_ptr + rn, mask=m[:, None], other=0.0).to(tl.float32)
        upv = tl.load(u1_ptr + rp, mask=m[:, None], other=0.0).to(tl.float32)
        tl.store(u0_ptr + r0, (u0v + z0v * sg).to(tl.bfloat16), mask=m[:, None])
        tl.store(u1_ptr + rn, (unv + znv * sg).to(tl.bfloat16), mask=m[:, None])
        tl.store(u1_ptr + rp, (upv + zpv * sg).to(tl.bfloat16), mask=m[:, None])


@triton.jit
def _final_split_f32_k(
    u0_ptr, u1_ptr, z0_ptr, z1_ptr, out_ptr,
    FE, L: tl.constexpr, CF: tl.constexpr, BE: tl.constexpr,
):
    M0: tl.constexpr = (L + 1) * CF
    M1: tl.constexpr = 2 * L * CF
    ROW_W: tl.constexpr = (3 * L + 1) * CF
    pid = tl.program_id(0)
    fe = pid * BE + tl.arange(0, BE)
    m = fe < FE
    c = tl.arange(0, CF)
    for i in tl.static_range(L + 1):
        u = tl.load(u0_ptr + fe[:, None] * M0 + i * CF + c[None, :], mask=m[:, None], other=0.0).to(tl.float32)
        z = tl.load(z0_ptr + fe[:, None] * M0 + i * CF + c[None, :], mask=m[:, None], other=0.0).to(tl.float32)
        tl.store(out_ptr + fe[:, None] * ROW_W + i * CF + c[None, :], u + z, mask=m[:, None])
    for i in tl.static_range(2 * L):
        u = tl.load(u1_ptr + fe[:, None] * M1 + i * CF + c[None, :], mask=m[:, None], other=0.0).to(tl.float32)
        z = tl.load(z1_ptr + fe[:, None] * M1 + i * CF + c[None, :], mask=m[:, None], other=0.0).to(tl.float32)
        tl.store(out_ptr + fe[:, None] * ROW_W + M0 + i * CF + c[None, :], u + z, mask=m[:, None])


@triton.jit
def _split_f32_to_bf16_k(
    in_ptr, out0_ptr, out1_ptr,
    FE, L: tl.constexpr, CF: tl.constexpr, BE: tl.constexpr,
):
    M0: tl.constexpr = (L + 1) * CF
    M1: tl.constexpr = 2 * L * CF
    ROW_W: tl.constexpr = (3 * L + 1) * CF
    pid = tl.program_id(0)
    fe = pid * BE + tl.arange(0, BE)
    m = fe < FE
    c = tl.arange(0, CF)
    for i in tl.static_range(L + 1):
        v = tl.load(in_ptr + fe[:, None] * ROW_W + i * CF + c[None, :], mask=m[:, None], other=0.0).to(tl.bfloat16)
        tl.store(out0_ptr + fe[:, None] * M0 + i * CF + c[None, :], v, mask=m[:, None])
    for i in tl.static_range(2 * L):
        v = tl.load(in_ptr + fe[:, None] * ROW_W + M0 + i * CF + c[None, :], mask=m[:, None], other=0.0).to(tl.bfloat16)
        tl.store(out1_ptr + fe[:, None] * M1 + i * CF + c[None, :], v, mask=m[:, None])


@triton.jit
def _gate_bwd_split_k(
    g0_ptr, g1_ptr, z0_ptr, z1_ptr, q_ptr, un0_ptr, un1_ptr,
    gu0_up_ptr, gu1_up_ptr, gz0_up_ptr, gz1_up_ptr,
    g0_out_ptr, g1_out_ptr,
    gz0_ptr, gz1_ptr, gl_ptr, up0_ptr, up1_ptr,
    FE, L: tl.constexpr, CF: tl.constexpr,
    HAS_GU: tl.constexpr, HAS_GZ: tl.constexpr, HAS_UPREV: tl.constexpr, PRESERVE_Q: tl.constexpr,
    BE: tl.constexpr,
):
    M0: tl.constexpr = (L + 1) * CF
    M1: tl.constexpr = 2 * L * CF
    LG: tl.constexpr = L * CF
    pid = tl.program_id(0)
    fe = pid * BE + tl.arange(0, BE)
    m = fe < FE
    c = tl.arange(0, CF)
    off0 = fe[:, None] * M0 + c[None, :]
    zs = tl.load(z0_ptr + off0, mask=m[:, None], other=0.0).to(tl.float32)
    gs = tl.load(g0_ptr + off0, mask=m[:, None], other=0.0).to(tl.float32)
    if HAS_GU:
        gs = gs + tl.load(gu0_up_ptr + off0, mask=m[:, None], other=0.0).to(tl.float32)
        tl.store(g0_out_ptr + off0, gs.to(tl.bfloat16), mask=m[:, None])
    s0 = tl.sigmoid(zs)
    gzs = gs * (s0 * (1.0 + zs * (1.0 - s0)))
    if HAS_GZ:
        gzs = gzs + tl.load(gz0_up_ptr + off0, mask=m[:, None], other=0.0).to(tl.float32)
    tl.store(gz0_ptr + off0, gzs.to(tl.bfloat16), mask=m[:, None])
    if HAS_UPREV:
        us = tl.load(un0_ptr + off0, mask=m[:, None], other=0.0).to(tl.float32)
        tl.store(up0_ptr + off0, (us - zs * s0).to(tl.bfloat16), mask=m[:, None])
    for gi in tl.static_range(L):
        q_off = fe[:, None] * LG + gi * CF + c[None, :]
        sg = tl.sigmoid(tl.load(q_ptr + q_off, mask=m[:, None], other=0.0).to(tl.float32))
        r0 = fe[:, None] * M0 + (1 + gi) * CF + c[None, :]
        rn = fe[:, None] * M1 + gi * CF + c[None, :]
        rp = fe[:, None] * M1 + (L + gi) * CF + c[None, :]
        g0 = tl.load(g0_ptr + r0, mask=m[:, None], other=0.0).to(tl.float32)
        gn = tl.load(g1_ptr + rn, mask=m[:, None], other=0.0).to(tl.float32)
        gp = tl.load(g1_ptr + rp, mask=m[:, None], other=0.0).to(tl.float32)
        if HAS_GU:
            g0 = g0 + tl.load(gu0_up_ptr + r0, mask=m[:, None], other=0.0).to(tl.float32)
            gn = gn + tl.load(gu1_up_ptr + rn, mask=m[:, None], other=0.0).to(tl.float32)
            gp = gp + tl.load(gu1_up_ptr + rp, mask=m[:, None], other=0.0).to(tl.float32)
            tl.store(g0_out_ptr + r0, g0.to(tl.bfloat16), mask=m[:, None])
            tl.store(g1_out_ptr + rn, gn.to(tl.bfloat16), mask=m[:, None])
            tl.store(g1_out_ptr + rp, gp.to(tl.bfloat16), mask=m[:, None])
        z0 = tl.load(z0_ptr + r0, mask=m[:, None], other=0.0).to(tl.float32)
        zn = tl.load(z1_ptr + rn, mask=m[:, None], other=0.0).to(tl.float32)
        zp = tl.load(z1_ptr + rp, mask=m[:, None], other=0.0).to(tl.float32)
        gz0 = g0 * sg
        gzn = gn * sg
        gzp = gp * sg
        if HAS_GZ:
            gz0 = gz0 + tl.load(gz0_up_ptr + r0, mask=m[:, None], other=0.0).to(tl.float32)
            gzn = gzn + tl.load(gz1_up_ptr + rn, mask=m[:, None], other=0.0).to(tl.float32)
            gzp = gzp + tl.load(gz1_up_ptr + rp, mask=m[:, None], other=0.0).to(tl.float32)
        tl.store(gz0_ptr + r0, gz0.to(tl.bfloat16), mask=m[:, None])
        tl.store(gz1_ptr + rn, gzn.to(tl.bfloat16), mask=m[:, None])
        tl.store(gz1_ptr + rp, gzp.to(tl.bfloat16), mask=m[:, None])
        if HAS_UPREV:
            u0v = tl.load(un0_ptr + r0, mask=m[:, None], other=0.0).to(tl.float32)
            unv = tl.load(un1_ptr + rn, mask=m[:, None], other=0.0).to(tl.float32)
            upv = tl.load(un1_ptr + rp, mask=m[:, None], other=0.0).to(tl.float32)
            tl.store(up0_ptr + r0, (u0v - z0 * sg).to(tl.bfloat16), mask=m[:, None])
            tl.store(up1_ptr + rn, (unv - zn * sg).to(tl.bfloat16), mask=m[:, None])
            tl.store(up1_ptr + rp, (upv - zp * sg).to(tl.bfloat16), mask=m[:, None])
        gl = ((g0 * z0 + gn * zn + gp * zp) * sg) * (1.0 - sg)
        tl.store((gl_ptr if PRESERVE_Q else q_ptr) + q_off, gl.to(tl.bfloat16), mask=m[:, None])


@triton.jit
def _add_split_k(a0_ptr, a1_ptr, b0_ptr, b1_ptr, c0_ptr, c1_ptr, FE, M0: tl.constexpr, M1: tl.constexpr, CF: tl.constexpr, BE: tl.constexpr):
    pid = tl.program_id(0)
    fe = pid * BE + tl.arange(0, BE)
    m = fe < FE
    c = tl.arange(0, CF)
    n0: tl.constexpr = M0 // CF
    n1: tl.constexpr = M1 // CF
    for i in tl.static_range(n0):
        off = fe[:, None] * M0 + i * CF + c[None, :]
        va = tl.load(a0_ptr + off, mask=m[:, None], other=0.0).to(tl.float32)
        vb = tl.load(b0_ptr + off, mask=m[:, None], other=0.0).to(tl.float32)
        tl.store(c0_ptr + off, (va + vb).to(tl.bfloat16), mask=m[:, None])
    for i in tl.static_range(n1):
        off = fe[:, None] * M1 + i * CF + c[None, :]
        va = tl.load(a1_ptr + off, mask=m[:, None], other=0.0).to(tl.float32)
        vb = tl.load(b1_ptr + off, mask=m[:, None], other=0.0).to(tl.float32)
        tl.store(c1_ptr + off, (va + vb).to(tl.bfloat16), mask=m[:, None])


@triton.jit
def _2nd_gate_split_k(
    hz0_ptr, hz1_ptr, hq_ptr, g0_ptr, g1_ptr, z0_ptr, z1_ptr, gl_ptr,
    gz0_up_ptr, gz1_up_ptr, head0_ptr, head1_ptr, dz0_ptr, dz1_ptr, dq_ptr,
    FE, L: tl.constexpr, CF: tl.constexpr, HAS_GZ_UP: tl.constexpr, BE: tl.constexpr,
):
    M0: tl.constexpr = (L + 1) * CF
    M1: tl.constexpr = 2 * L * CF
    LG: tl.constexpr = L * CF
    pid = tl.program_id(0)
    fe = pid * BE + tl.arange(0, BE)
    m = fe < FE
    c = tl.arange(0, CF)
    off0 = fe[:, None] * M0 + c[None, :]
    zs = tl.load(z0_ptr + off0, mask=m[:, None], other=0.0).to(tl.float32)
    gs = tl.load(g0_ptr + off0, mask=m[:, None], other=0.0).to(tl.float32)
    hzs = tl.load(hz0_ptr + off0, mask=m[:, None], other=0.0).to(tl.float32)
    s0 = tl.sigmoid(zs)
    silu_g = s0 * (1.0 + zs * (1.0 - s0))
    silu_g2 = s0 * (1.0 - s0) * (2.0 + zs * (1.0 - 2.0 * s0))
    if HAS_GZ_UP:
        tl.store(gz0_up_ptr + off0, hzs.to(tl.bfloat16), mask=m[:, None])
    h0_cur = tl.load(head0_ptr + off0, mask=m[:, None], other=0.0).to(tl.float32)
    tl.store(head0_ptr + off0, (h0_cur + hzs * silu_g).to(tl.bfloat16), mask=m[:, None])
    tl.store(dz0_ptr + off0, (hzs * gs * silu_g2).to(tl.bfloat16), mask=m[:, None])
    for gi in tl.static_range(L):
        q_off = fe[:, None] * LG + gi * CF + c[None, :]
        sg = tl.sigmoid(tl.load(gl_ptr + q_off, mask=m[:, None], other=0.0).to(tl.float32))
        d_sig = sg * (1.0 - sg)
        dd_sig = d_sig * (1.0 - 2.0 * sg)
        hq = tl.load(hq_ptr + q_off, mask=m[:, None], other=0.0).to(tl.float32)
        w = hq * d_sig
        r0 = fe[:, None] * M0 + (1 + gi) * CF + c[None, :]
        rn = fe[:, None] * M1 + gi * CF + c[None, :]
        rp = fe[:, None] * M1 + (L + gi) * CF + c[None, :]
        g0 = tl.load(g0_ptr + r0, mask=m[:, None], other=0.0).to(tl.float32)
        gn = tl.load(g1_ptr + rn, mask=m[:, None], other=0.0).to(tl.float32)
        gp = tl.load(g1_ptr + rp, mask=m[:, None], other=0.0).to(tl.float32)
        z0 = tl.load(z0_ptr + r0, mask=m[:, None], other=0.0).to(tl.float32)
        zn = tl.load(z1_ptr + rn, mask=m[:, None], other=0.0).to(tl.float32)
        zp = tl.load(z1_ptr + rp, mask=m[:, None], other=0.0).to(tl.float32)
        h0 = tl.load(hz0_ptr + r0, mask=m[:, None], other=0.0).to(tl.float32)
        hn = tl.load(hz1_ptr + rn, mask=m[:, None], other=0.0).to(tl.float32)
        hp = tl.load(hz1_ptr + rp, mask=m[:, None], other=0.0).to(tl.float32)
        if HAS_GZ_UP:
            tl.store(gz0_up_ptr + r0, h0.to(tl.bfloat16), mask=m[:, None])
            tl.store(gz1_up_ptr + rn, hn.to(tl.bfloat16), mask=m[:, None])
            tl.store(gz1_up_ptr + rp, hp.to(tl.bfloat16), mask=m[:, None])
        sum_gz = g0 * z0 + gn * zn + gp * zp
        sum_hg = h0 * g0 + hn * gn + hp * gp
        tl.store(hq_ptr + q_off, (sum_gz * d_sig).to(tl.bfloat16), mask=m[:, None])
        tl.store(dq_ptr + q_off, (sum_hg * d_sig + hq * sum_gz * dd_sig).to(tl.bfloat16), mask=m[:, None])
        hd0 = tl.load(head0_ptr + r0, mask=m[:, None], other=0.0).to(tl.float32)
        hdn = tl.load(head1_ptr + rn, mask=m[:, None], other=0.0).to(tl.float32)
        hdp = tl.load(head1_ptr + rp, mask=m[:, None], other=0.0).to(tl.float32)
        tl.store(head0_ptr + r0, (hd0 + h0 * sg + w * z0).to(tl.bfloat16), mask=m[:, None])
        tl.store(head1_ptr + rn, (hdn + hn * sg + w * zn).to(tl.bfloat16), mask=m[:, None])
        tl.store(head1_ptr + rp, (hdp + hp * sg + w * zp).to(tl.bfloat16), mask=m[:, None])
        tl.store(dz0_ptr + r0, (w * g0).to(tl.bfloat16), mask=m[:, None])
        tl.store(dz1_ptr + rn, (w * gn).to(tl.bfloat16), mask=m[:, None])
        tl.store(dz1_ptr + rp, (w * gp).to(tl.bfloat16), mask=m[:, None])


@triton.jit
def _split_bf16_k(
    in_ptr, out0_ptr, out1_ptr,
    FE, L: tl.constexpr, CF: tl.constexpr, BE: tl.constexpr,
):
    M0: tl.constexpr = (L + 1) * CF
    M1: tl.constexpr = 2 * L * CF
    ROW_W: tl.constexpr = (3 * L + 1) * CF
    pid = tl.program_id(0)
    fe = pid * BE + tl.arange(0, BE)
    m = fe < FE
    c = tl.arange(0, CF)
    for i in tl.static_range(L + 1):
        v = tl.load(in_ptr + fe[:, None] * ROW_W + i * CF + c[None, :], mask=m[:, None], other=0.0)
        tl.store(out0_ptr + fe[:, None] * M0 + i * CF + c[None, :], v, mask=m[:, None])
    for i in tl.static_range(2 * L):
        v = tl.load(in_ptr + fe[:, None] * ROW_W + M0 + i * CF + c[None, :], mask=m[:, None], other=0.0)
        tl.store(out1_ptr + fe[:, None] * M1 + i * CF + c[None, :], v, mask=m[:, None])


@triton.jit
def _merge_bf16_k(
    in0_ptr, in1_ptr, out_ptr,
    FE, L: tl.constexpr, CF: tl.constexpr, BE: tl.constexpr,
):
    M0: tl.constexpr = (L + 1) * CF
    M1: tl.constexpr = 2 * L * CF
    ROW_W: tl.constexpr = (3 * L + 1) * CF
    pid = tl.program_id(0)
    fe = pid * BE + tl.arange(0, BE)
    m = fe < FE
    c = tl.arange(0, CF)
    for i in tl.static_range(L + 1):
        v = tl.load(in0_ptr + fe[:, None] * M0 + i * CF + c[None, :], mask=m[:, None], other=0.0)
        tl.store(out_ptr + fe[:, None] * ROW_W + i * CF + c[None, :], v, mask=m[:, None])
    for i in tl.static_range(2 * L):
        v = tl.load(in1_ptr + fe[:, None] * M1 + i * CF + c[None, :], mask=m[:, None], other=0.0)
        tl.store(out_ptr + fe[:, None] * ROW_W + M0 + i * CF + c[None, :], v, mask=m[:, None])


def split_bf16(x_bf16, out0, out1, L: int, CF: int):
    FE = out0.shape[0]
    _split_bf16_k[(triton.cdiv(FE, 16),)](x_bf16, out0, out1, FE, L=L, CF=CF, BE=16, num_warps=4)


def merge_bf16(in0, in1, out_bf16, L: int, CF: int):
    FE = in0.shape[0]
    _merge_bf16_k[(triton.cdiv(FE, 16),)](in0, in1, out_bf16, FE, L=L, CF=CF, BE=16, num_warps=4)


def mixing_fwd_bf16_split(u0, u1, w0, w1, gw, gf, out_f32, z0, z1, L: int, CF: int, G: int, gl_out=None):
    FE = u0.shape[0]
    g_tr = (triton.cdiv(FE, 16),)
    gl = gl_out if gl_out is not None else torch.empty((FE, L * CF), device=u0.device, dtype=torch.bfloat16)
    for g in range(G):
        gl_g = gl[g] if gl_out is not None else gl
        torch.mm(u0, w0[g], out=z0[g])
        torch.mm(u1, w1[g], out=z1[g])
        torch.mm(z0[g][:, :CF], gw[g], out=gl_g)
        _gate_fwd_split_k[g_tr](z0[g], z1[g], gl_g, u0, u1, FE, L=L, CF=CF, BE=16, num_warps=4)
    z0_last = torch.empty_like(u0)
    z1_last = torch.empty_like(u1)
    torch.mm(u0, w0[G], out=z0_last)
    torch.mm(u1, w1[G], out=z1_last)
    _final_split_f32_k[g_tr](u0, u1, z0_last, z1_last, out_f32, FE, L=L, CF=CF, BE=16, num_warps=4)


def _wg_bf16(a, b, out, ws=None):
    K, m = a.shape
    n = b.shape[1]
    if m == 192 and n == 192 and K >= 1024:
        from . import triton_mixing as _tm
        sk = 56
        if ws is None or ws.numel() < sk * m * n:
            ws = torch.empty((sk * m * n,), device=a.device, dtype=torch.float32)
        g1 = (triton.cdiv(m, 64) * triton.cdiv(n, 64) * sk,)
        _tm._triton_bf16_wg_s1_k[g1](a, b, ws, m, n, K, m, n, 64, 64, 32, sk, num_warps=4, num_stages=3)
        _tm._triton_bf16_wg_s2_k[(triton.cdiv(m * n, 256),)](ws, out, m * n, sk, 0, 256, num_warps=4)
        return
    torch.mm(a.t(), b, out=out)


def mixing_bwd_h_bf16_split(
    gout_f32, u0_fin, u1_fin, w0, w1, gf, gw, z0, z1,
    gu0_out, gu1_out, ggf_out, gw0_out, gw1_out, ggw_out,
    up0_out, up1_out, gz0_out, gz1_out, ggl_out,
    L: int, CF: int, G: int, with_weights: bool, keep_state: bool,
    g_split_out=None, gl_in=None, gl_out=None, g_split_in=None,
    g_top0_in=None, g_top1_in=None,
):
    FE = u0_fin.shape[0]
    m0 = (L + 1) * CF
    m1 = 2 * L * CF
    g_tr = (triton.cdiv(FE, 16),)
    if gl_in is not None:
        # Kept state preserves forward gate logits; otherwise the kernel
        # overwrites this buffer with gate-logit gradients.
        if keep_state:
            gl = gl_in
            if gl_out is not None and gl_out.data_ptr() != gl_in.data_ptr():
                gl_out.copy_(gl_in)
        else:
            gl = gl_in.clone()
    else:
        gl = gl_out if gl_out is not None else torch.empty((G, FE, L * CF), device=u0_fin.device, dtype=torch.bfloat16)
        for g in range(G):
            torch.mm(z0[g][:, :CF], gw[g], out=gl[g])
    if g_split_in is not None:
        g0_buf = g_split_in.view(-1)[:FE * m0].view(FE, m0)
        g1_buf = g_split_in.view(-1)[FE * m0:].view(FE, m1)
    else:
        if g_split_out is not None:
            g0_buf = g_split_out.view(-1)[:FE * m0].view(FE, m0)
            g1_buf = g_split_out.view(-1)[FE * m0:].view(FE, m1)
        else:
            g0_buf = torch.empty((FE, m0), device=u0_fin.device, dtype=torch.bfloat16)
            g1_buf = torch.empty((FE, m1), device=u0_fin.device, dtype=torch.bfloat16)
        _split_f32_to_bf16_k[g_tr](gout_f32, g0_buf, g1_buf, FE, L=L, CF=CF, BE=16, num_warps=4)
    ws_wg = torch.empty((56 * 192 * 192,), device=u0_fin.device, dtype=torch.float32) if (with_weights and (m0 == 192 or m1 == 192)) else None
    if with_weights:
        _wg_bf16(u0_fin, g0_buf, gw0_out[G], ws_wg)
        _wg_bf16(u1_fin, g1_buf, gw1_out[G], ws_wg)

    if g_top0_in is not None and g_top1_in is not None:
        g_cur0, g_cur1 = g_top0_in, g_top1_in
        g_scr0 = torch.empty((FE, m0), device=u0_fin.device, dtype=torch.bfloat16) if (not keep_state and G > 1) else None
        g_scr1 = torch.empty((FE, m1), device=u0_fin.device, dtype=torch.bfloat16) if (not keep_state and G > 1) else None
    else:
        g_cur0 = up0_out[G - 1] if keep_state else torch.empty((FE, m0), device=u0_fin.device, dtype=torch.bfloat16)
        g_cur1 = up1_out[G - 1] if keep_state else torch.empty((FE, m1), device=u0_fin.device, dtype=torch.bfloat16)
        torch.addmm(g0_buf, g0_buf, w0[G].t(), out=g_cur0)
        torch.addmm(g1_buf, g1_buf, w1[G].t(), out=g_cur1)
        g_scr0, g_scr1 = g_cur0, g_cur1
    tmp0 = torch.empty((FE, m0), device=u0_fin.device, dtype=torch.bfloat16)
    tmp1 = torch.empty((FE, m1), device=u0_fin.device, dtype=torch.bfloat16)
    tmp_cf = torch.empty((FE, CF), device=u0_fin.device, dtype=torch.bfloat16)
    u_prev0 = torch.empty_like(tmp0)
    u_prev1 = torch.empty_like(tmp1)

    gz_scr0 = None if keep_state else torch.empty_like(tmp0)
    gz_scr1 = None if keep_state else torch.empty_like(tmp1)
    u_nxt0, u_nxt1 = u0_fin, u1_fin
    be_gb = 8 if CF == 32 else 4
    nw_gb = 8
    g_gb = (triton.cdiv(FE, be_gb),)
    be_add = 16 if CF == 32 else 8
    g_add = (triton.cdiv(FE, be_add),)
    ggl_scr = torch.empty((FE, L * CF), device=u0_fin.device, dtype=torch.bfloat16) if keep_state and ggl_out is None else None
    for g in range(G - 1, -1, -1):
        has_gu = (g < G - 1)
        if keep_state and has_gu:
            g_out0, g_out1 = up0_out[g], up1_out[g]
        elif (not keep_state) and has_gu:
            g_out0, g_out1 = g_scr0, g_scr1
        else:
            g_out0, g_out1 = g_cur0, g_cur1
        gz0_t = gz0_out[g] if keep_state else gz_scr0
        gz1_t = gz1_out[g] if keep_state else gz_scr1
        ggl_t = (ggl_out[g] if ggl_out is not None else ggl_scr) if keep_state else gl[g]
        _gate_bwd_split_k[g_gb](
            g_cur0, g_cur1, z0[g], z1[g], gl[g], u_nxt0, u_nxt1,
            tmp0, tmp1, tmp0, tmp1,
            g_out0, g_out1,
            gz0_t, gz1_t, ggl_t, u_prev0, u_prev1,
            FE, L=L, CF=CF, HAS_GU=has_gu, HAS_GZ=False, HAS_UPREV=True, PRESERVE_Q=keep_state,
            BE=be_gb, num_warps=nw_gb,
        )
        g_cur0, g_cur1 = g_out0, g_out1
        torch.mm(ggl_t, gw[g].t(), out=tmp_cf)
        _add_cf_k[g_tr](gz0_t, tmp_cf, FE, M0=m0, CF=CF, BE=16, num_warps=4)
        if with_weights:
            torch.mm(z0[g][:, :CF].t(), ggl_t, out=ggw_out[g])
            _wg_bf16(u_prev0, gz0_t, gw0_out[g], ws_wg)
            _wg_bf16(u_prev1, gz1_t, gw1_out[g], ws_wg)
        if g > 0:
            torch.mm(gz0_t, w0[g].t(), out=tmp0)
            torch.mm(gz1_t, w1[g].t(), out=tmp1)
            u_nxt0, u_nxt1 = u_prev0, u_prev1
        else:
            torch.mm(gz0_t, w0[0].t(), out=tmp0)
            torch.mm(gz1_t, w1[0].t(), out=tmp1)
            _add_split_k[g_add](g_cur0, g_cur1, tmp0, tmp1, gu0_out, gu1_out, FE, M0=m0, M1=m1, CF=CF, BE=be_add, num_warps=8)
    if ggf_out is not None:
        ggf_out.zero_()


@triton.jit
def _2nd_final_split_f32_k(
    h0_ptr, h1_ptr, f0_ptr, f1_ptr, out_ptr,
    FE, L: tl.constexpr, CF: tl.constexpr, BE: tl.constexpr,
):
    M0: tl.constexpr = (L + 1) * CF
    M1: tl.constexpr = 2 * L * CF
    ROW_W: tl.constexpr = (3 * L + 1) * CF
    pid = tl.program_id(0)
    fe = pid * BE + tl.arange(0, BE)
    m = fe < FE
    c = tl.arange(0, CF)
    for i in tl.static_range(L + 1):
        h = tl.load(h0_ptr + fe[:, None] * M0 + i * CF + c[None, :], mask=m[:, None], other=0.0).to(tl.float32)
        f = tl.load(f0_ptr + fe[:, None] * M0 + i * CF + c[None, :], mask=m[:, None], other=0.0).to(tl.float32)
        tl.store(out_ptr + fe[:, None] * ROW_W + i * CF + c[None, :], h + f, mask=m[:, None])
    for i in tl.static_range(2 * L):
        h = tl.load(h1_ptr + fe[:, None] * M1 + i * CF + c[None, :], mask=m[:, None], other=0.0).to(tl.float32)
        f = tl.load(f1_ptr + fe[:, None] * M1 + i * CF + c[None, :], mask=m[:, None], other=0.0).to(tl.float32)
        tl.store(out_ptr + fe[:, None] * ROW_W + M0 + i * CF + c[None, :], h + f, mask=m[:, None])


@triton.jit
def _add_cf_k(dst_ptr, src_ptr, FE, M0: tl.constexpr, CF: tl.constexpr, BE: tl.constexpr):
    pid = tl.program_id(0)
    fe = pid * BE + tl.arange(0, BE)
    m = fe < FE
    c = tl.arange(0, CF)
    d_off = fe[:, None] * M0 + c[None, :]
    s_off = fe[:, None] * CF + c[None, :]
    vd = tl.load(dst_ptr + d_off, mask=m[:, None], other=0.0).to(tl.float32)
    vs = tl.load(src_ptr + s_off, mask=m[:, None], other=0.0).to(tl.float32)
    tl.store(dst_ptr + d_off, (vd + vs).to(tl.bfloat16), mask=m[:, None])


def mixing_bwd2_bf16_split(
    h_u0, h_u1, gout_f32, w0, w1, gw,
    z0, z1, gl, up0, up1, gz0, gz1,
    ggo_f32_out, gz_out0, gz_out1, gw0_out, gw1_out, ggw_out,
    L: int, CF: int, G: int,
    g_split_in=None,
):
    FE = h_u0.shape[0]
    m0 = (L + 1) * CF
    m1 = 2 * L * CF
    g_tr = (triton.cdiv(FE, 16),)
    hz0 = torch.empty((FE, m0), device=h_u0.device, dtype=torch.bfloat16)
    hz1 = torch.empty((FE, m1), device=h_u0.device, dtype=torch.bfloat16)
    hq = torch.empty((FE, L * CF), device=h_u0.device, dtype=torch.bfloat16)
    dq = torch.empty((FE, L * CF), device=h_u0.device, dtype=torch.bfloat16)
    tmp_cf = torch.empty((FE, CF), device=h_u0.device, dtype=torch.bfloat16)
    tmp_gw = torch.empty((CF, L * CF), device=h_u0.device, dtype=torch.bfloat16)
    if g_split_in is not None:
        g0_buf = g_split_in.view(-1)[:FE * m0].view(FE, m0)
        g1_buf = g_split_in.view(-1)[FE * m0:].view(FE, m1)
    else:
        g0_buf = torch.empty((FE, m0), device=h_u0.device, dtype=torch.bfloat16)
        g1_buf = torch.empty((FE, m1), device=h_u0.device, dtype=torch.bfloat16)

    ws_wg = torch.empty((56 * 192 * 192,), device=h_u0.device, dtype=torch.float32) if (m0 == 192 or m1 == 192) else None
    be_2g = 16 if CF == 32 else 4
    g_2g = (triton.cdiv(FE, be_2g),)
    for g in range(G):
        torch.mm(h_u0, w0[g], out=hz0)
        torch.mm(h_u1, w1[g], out=hz1)
        torch.mm(hz0[:, :CF], gw[g], out=hq)
        _wg_bf16(h_u0, gz0[g], gw0_out[g], ws_wg)
        _wg_bf16(h_u1, gz1[g], gw1_out[g], ws_wg)
        _2nd_gate_split_k[g_2g](
            hz0, hz1, hq, up0[g], up1[g], z0[g], z1[g], gl[g],
            gz_out0[g], gz_out1[g], h_u0, h_u1, gz_out0[g], gz_out1[g], dq,
            FE, L=L, CF=CF, HAS_GZ_UP=False, BE=be_2g, num_warps=8,
        )
        torch.mm(dq, gw[g].t(), out=tmp_cf)
        _add_cf_k[g_tr](gz_out0[g], tmp_cf, FE, M0=m0, CF=CF, BE=16, num_warps=4)
        torch.mm(z0[g][:, :CF].t(), dq, out=ggw_out[g])
        torch.mm(hz0[:, :CF].t(), hq, out=tmp_gw)
        ggw_out[g].add_(tmp_gw)

    torch.mm(h_u0, w0[G], out=hz0)
    torch.mm(h_u1, w1[G], out=hz1)
    _2nd_final_split_f32_k[g_2g](h_u0, h_u1, hz0, hz1, ggo_f32_out, FE, L=L, CF=CF, BE=be_2g, num_warps=8)
    if g_split_in is None:
        _split_f32_to_bf16_k[g_tr](gout_f32, g0_buf, g1_buf, FE, L=L, CF=CF, BE=16, num_warps=4)
    _wg_bf16(h_u0, g0_buf, gw0_out[G], ws_wg)
    _wg_bf16(h_u1, g1_buf, gw1_out[G], ws_wg)
