# SPDX-License-Identifier: LGPL-3.0-or-later
"""Vectorized Triton segment_softmax (C == 1) fwd/bwd/bwd2 for MUSA."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _seg_sm_fwd_c1_kernel(
    logits_ptr,
    env_ptr,
    null_ptr,
    order_ptr,
    rp_ptr,
    alpha_ptr,
    alpha_null_ptr,
    N,
    BLOCK_K: tl.constexpr,
):
    n = tl.program_id(0)
    if n >= N:
        return
    start = tl.load(rp_ptr + n)
    end = tl.load(rp_ptr + n + 1)
    nl = tl.load(null_ptr).to(tl.float32)
    if end - start <= BLOCK_K:
        offs = start + tl.arange(0, BLOCK_K)
        in_r = offs < end
        e = tl.load(order_ptr + offs, mask=in_r, other=0)
        ev = tl.load(env_ptr + e, mask=in_r, other=0.0).to(tl.float32)
        lg = tl.load(logits_ptr + e, mask=in_r, other=0.0).to(tl.float32)
        valid = in_r & (ev > 0.0)
        eff = tl.where(valid, lg + 2.0 * tl.log(tl.maximum(ev, 1e-38)), -1e38).to(tl.float32)
        m = tl.maximum(nl, tl.max(eff, axis=0)).to(tl.float32)
        ex_nl = tl.exp(nl - m).to(tl.float32)
        ex_e = tl.where(valid, tl.exp(eff - m), 0.0).to(tl.float32)
        denom = (ex_nl + tl.sum(ex_e, axis=0)).to(tl.float32)
        tl.store(alpha_null_ptr + n, (ex_nl / denom).to(tl.float32))
        tl.store(alpha_ptr + e, (ex_e / denom).to(tl.float32), mask=in_r)
        return
    m = nl
    for base in range(start, end, BLOCK_K):
        offs = base + tl.arange(0, BLOCK_K)
        in_r = offs < end
        e = tl.load(order_ptr + offs, mask=in_r, other=0)
        ev = tl.load(env_ptr + e, mask=in_r, other=0.0).to(tl.float32)
        lg = tl.load(logits_ptr + e, mask=in_r, other=0.0).to(tl.float32)
        valid = in_r & (ev > 0.0)
        eff = tl.where(valid, lg + 2.0 * tl.log(tl.maximum(ev, 1e-38)), -1e38).to(tl.float32)
        m = tl.maximum(m, tl.max(eff, axis=0)).to(tl.float32)
    denom = tl.exp(nl - m).to(tl.float32)
    for base in range(start, end, BLOCK_K):
        offs = base + tl.arange(0, BLOCK_K)
        in_r = offs < end
        e = tl.load(order_ptr + offs, mask=in_r, other=0)
        ev = tl.load(env_ptr + e, mask=in_r, other=0.0).to(tl.float32)
        lg = tl.load(logits_ptr + e, mask=in_r, other=0.0).to(tl.float32)
        valid = in_r & (ev > 0.0)
        eff = tl.where(valid, lg + 2.0 * tl.log(tl.maximum(ev, 1e-38)), -1e38).to(tl.float32)
        denom = (denom + tl.sum(tl.where(valid, tl.exp(eff - m), 0.0), axis=0)).to(tl.float32)
    tl.store(alpha_null_ptr + n, (tl.exp(nl - m) / denom).to(tl.float32))
    inv_d = (1.0 / denom).to(tl.float32)
    for base in range(start, end, BLOCK_K):
        offs = base + tl.arange(0, BLOCK_K)
        in_r = offs < end
        e = tl.load(order_ptr + offs, mask=in_r, other=0)
        ev = tl.load(env_ptr + e, mask=in_r, other=0.0).to(tl.float32)
        lg = tl.load(logits_ptr + e, mask=in_r, other=0.0).to(tl.float32)
        valid = in_r & (ev > 0.0)
        eff = tl.where(valid, lg + 2.0 * tl.log(tl.maximum(ev, 1e-38)), -1e38).to(tl.float32)
        tl.store(alpha_ptr + e, tl.where(valid, tl.exp(eff - m) * inv_d, 0.0).to(tl.float32), mask=in_r)


@triton.jit
def _seg_sm_bwd_c1_kernel(
    alpha_ptr,
    alpha_null_ptr,
    galpha_ptr,
    env_ptr,
    order_ptr,
    rp_ptr,
    glogit_ptr,
    genv_ptr,
    gnull_ptr,
    N,
    BLOCK_K: tl.constexpr,
):
    n = tl.program_id(0)
    if n >= N:
        return
    start = tl.load(rp_ptr + n)
    end = tl.load(rp_ptr + n + 1)
    if end - start <= BLOCK_K:
        offs = start + tl.arange(0, BLOCK_K)
        in_r = offs < end
        e = tl.load(order_ptr + offs, mask=in_r, other=0)
        a = tl.load(alpha_ptr + e, mask=in_r, other=0.0).to(tl.float32)
        ga = tl.load(galpha_ptr + e, mask=in_r, other=0.0).to(tl.float32)
        ev = tl.load(env_ptr + e, mask=in_r, other=0.0).to(tl.float32)
        S = tl.sum(a * ga, axis=0).to(tl.float32)
        an = tl.load(alpha_null_ptr + n).to(tl.float32)
        tl.store(gnull_ptr + n, (-an * S).to(tl.float32))
        gl = (a * (ga - S)).to(tl.float32)
        tl.store(glogit_ptr + e, gl, mask=in_r)
        tl.store(genv_ptr + e, tl.where(ev > 0.0, gl * 2.0 / tl.maximum(ev, 1e-38), 0.0).to(tl.float32), mask=in_r)
        return
    S = tl.zeros((), dtype=tl.float32)
    for base in range(start, end, BLOCK_K):
        offs = base + tl.arange(0, BLOCK_K)
        in_r = offs < end
        e = tl.load(order_ptr + offs, mask=in_r, other=0)
        a = tl.load(alpha_ptr + e, mask=in_r, other=0.0).to(tl.float32)
        ga = tl.load(galpha_ptr + e, mask=in_r, other=0.0).to(tl.float32)
        S = (S + tl.sum(a * ga, axis=0)).to(tl.float32)
    an = tl.load(alpha_null_ptr + n).to(tl.float32)
    tl.store(gnull_ptr + n, (-an * S).to(tl.float32))
    for base in range(start, end, BLOCK_K):
        offs = base + tl.arange(0, BLOCK_K)
        in_r = offs < end
        e = tl.load(order_ptr + offs, mask=in_r, other=0)
        a = tl.load(alpha_ptr + e, mask=in_r, other=0.0).to(tl.float32)
        ga = tl.load(galpha_ptr + e, mask=in_r, other=0.0).to(tl.float32)
        ev = tl.load(env_ptr + e, mask=in_r, other=0.0).to(tl.float32)
        gl = (a * (ga - S)).to(tl.float32)
        tl.store(glogit_ptr + e, gl, mask=in_r)
        tl.store(genv_ptr + e, tl.where(ev > 0.0, gl * 2.0 / tl.maximum(ev, 1e-38), 0.0).to(tl.float32), mask=in_r)


@triton.jit
def _seg_sm_bwd2_c1_kernel(
    alpha_ptr,
    alpha_null_ptr,
    galpha_ptr,
    hlogit_ptr,
    henv_ptr,
    hnull_ptr,
    env_ptr,
    order_ptr,
    rp_ptr,
    dgalpha_ptr,
    dlogit_ptr,
    denv_ptr,
    dnull_ptr,
    N,
    BLOCK_K: tl.constexpr,
):
    n = tl.program_id(0)
    if n >= N:
        return
    start = tl.load(rp_ptr + n)
    end = tl.load(rp_ptr + n + 1)
    if end - start <= BLOCK_K:
        offs = start + tl.arange(0, BLOCK_K)
        in_r = offs < end
        e = tl.load(order_ptr + offs, mask=in_r, other=0)
        a = tl.load(alpha_ptr + e, mask=in_r, other=0.0).to(tl.float32)
        ga = tl.load(galpha_ptr + e, mask=in_r, other=0.0).to(tl.float32)
        ev = tl.load(env_ptr + e, mask=in_r, other=0.0).to(tl.float32)
        hl = tl.load(hlogit_ptr + e, mask=in_r, other=0.0).to(tl.float32)
        he_v = tl.load(henv_ptr + e, mask=in_r, other=0.0).to(tl.float32)
        he = (hl + tl.where(ev > 0.0, he_v * 2.0 / tl.maximum(ev, 1e-38), 0.0)).to(tl.float32)
        S = tl.sum(a * ga, axis=0).to(tl.float32)
        T = tl.sum(a * he, axis=0).to(tl.float32)
        U = tl.sum(a * he * ga, axis=0).to(tl.float32)
        an = tl.load(alpha_null_ptr + n).to(tl.float32)
        hn = tl.load(hnull_ptr).to(tl.float32)
        h0a0 = hn * an
        Q = U - 2.0 * T * S - 2.0 * h0a0 * S
        tl.store(dnull_ptr + n, (an * (-hn * S - Q)).to(tl.float32))
        tl.store(dgalpha_ptr + e, (a * (he - T - h0a0)).to(tl.float32), mask=in_r)
        qe = he * ga - he * S - (T + h0a0) * ga
        dl = (a * (qe - Q)).to(tl.float32)
        gl = (a * (ga - S)).to(tl.float32)
        tl.store(dlogit_ptr + e, dl, mask=in_r)
        tl.store(
            denv_ptr + e,
            tl.where(ev > 0.0, dl * 2.0 / tl.maximum(ev, 1e-38) - he_v * gl * 2.0 / tl.maximum(ev * ev, 1e-38), 0.0).to(tl.float32),
            mask=in_r,
        )
        return
    S = tl.zeros((), dtype=tl.float32)
    T = tl.zeros((), dtype=tl.float32)
    U = tl.zeros((), dtype=tl.float32)
    for base in range(start, end, BLOCK_K):
        offs = base + tl.arange(0, BLOCK_K)
        in_r = offs < end
        e = tl.load(order_ptr + offs, mask=in_r, other=0)
        a = tl.load(alpha_ptr + e, mask=in_r, other=0.0).to(tl.float32)
        ga = tl.load(galpha_ptr + e, mask=in_r, other=0.0).to(tl.float32)
        ev = tl.load(env_ptr + e, mask=in_r, other=0.0).to(tl.float32)
        hl = tl.load(hlogit_ptr + e, mask=in_r, other=0.0).to(tl.float32)
        he_v = tl.load(henv_ptr + e, mask=in_r, other=0.0).to(tl.float32)
        he = (hl + tl.where(ev > 0.0, he_v * 2.0 / tl.maximum(ev, 1e-38), 0.0)).to(tl.float32)
        S = (S + tl.sum(a * ga, axis=0)).to(tl.float32)
        T = (T + tl.sum(a * he, axis=0)).to(tl.float32)
        U = (U + tl.sum(a * he * ga, axis=0)).to(tl.float32)
    an = tl.load(alpha_null_ptr + n).to(tl.float32)
    hn = tl.load(hnull_ptr).to(tl.float32)
    h0a0 = hn * an
    Q = U - 2.0 * T * S - 2.0 * h0a0 * S
    tl.store(dnull_ptr + n, (an * (-hn * S - Q)).to(tl.float32))
    for base in range(start, end, BLOCK_K):
        offs = base + tl.arange(0, BLOCK_K)
        in_r = offs < end
        e = tl.load(order_ptr + offs, mask=in_r, other=0)
        a = tl.load(alpha_ptr + e, mask=in_r, other=0.0).to(tl.float32)
        ga = tl.load(galpha_ptr + e, mask=in_r, other=0.0).to(tl.float32)
        ev = tl.load(env_ptr + e, mask=in_r, other=0.0).to(tl.float32)
        hl = tl.load(hlogit_ptr + e, mask=in_r, other=0.0).to(tl.float32)
        he_v = tl.load(henv_ptr + e, mask=in_r, other=0.0).to(tl.float32)
        he = (hl + tl.where(ev > 0.0, he_v * 2.0 / tl.maximum(ev, 1e-38), 0.0)).to(tl.float32)
        tl.store(dgalpha_ptr + e, (a * (he - T - h0a0)).to(tl.float32), mask=in_r)
        qe = he * ga - he * S - (T + h0a0) * ga
        dl = (a * (qe - Q)).to(tl.float32)
        gl = (a * (ga - S)).to(tl.float32)
        tl.store(dlogit_ptr + e, dl, mask=in_r)
        tl.store(
            denv_ptr + e,
            tl.where(ev > 0.0, dl * 2.0 / tl.maximum(ev, 1e-38) - he_v * gl * 2.0 / tl.maximum(ev * ev, 1e-38), 0.0).to(tl.float32),
            mask=in_r,
        )


def seg_sm_fwd_c1(lg_c: torch.Tensor, ev_c: torch.Tensor, nl_c: torch.Tensor, o_c: torch.Tensor, rp_c: torch.Tensor, N: int):
    alpha = torch.empty(lg_c.shape, device=lg_c.device, dtype=torch.float32)
    alpha_null = torch.empty((N, 1), device=lg_c.device, dtype=torch.float32)
    _seg_sm_fwd_c1_kernel[(N,)](lg_c, ev_c, nl_c, o_c, rp_c, alpha, alpha_null, N, BLOCK_K=128)
    return alpha, alpha_null


def seg_sm_bwd_c1(alpha_c: torch.Tensor, alpha_null_c: torch.Tensor, ga_c: torch.Tensor, env_c: torch.Tensor, order_c: torch.Tensor, row_ptr_c: torch.Tensor, N: int):
    glogit = torch.empty(ga_c.shape, device=ga_c.device, dtype=ga_c.dtype)
    genv = torch.empty(env_c.shape, device=env_c.device, dtype=env_c.dtype)
    gnull = torch.empty((N, 1), device=ga_c.device, dtype=torch.float32)
    _seg_sm_bwd_c1_kernel[(N,)](alpha_c, alpha_null_c, ga_c, env_c, order_c, row_ptr_c, glogit, genv, gnull, N, BLOCK_K=128)
    return glogit, genv, gnull.sum(dim=0)


def seg_sm_bwd2_c1(alpha_c: torch.Tensor, alpha_null_c: torch.Tensor, ga_c: torch.Tensor, hl: torch.Tensor, he: torch.Tensor, hn: torch.Tensor, env_c: torch.Tensor, order_c: torch.Tensor, row_ptr_c: torch.Tensor, N: int):
    dgalpha = torch.empty(alpha_c.shape, device=alpha_c.device, dtype=alpha_c.dtype)
    dlogit = torch.empty(alpha_c.shape, device=alpha_c.device, dtype=alpha_c.dtype)
    denv = torch.empty(env_c.shape, device=env_c.device, dtype=env_c.dtype)
    dnull = torch.empty((N, 1), device=alpha_c.device, dtype=torch.float32)
    _seg_sm_bwd2_c1_kernel[(N,)](alpha_c, alpha_null_c, ga_c, hl, he, hn, env_c, order_c, row_ptr_c, dgalpha, dlogit, denv, dnull, N, BLOCK_K=128)
    return dgalpha, dlogit, denv, dnull.sum(dim=0)
