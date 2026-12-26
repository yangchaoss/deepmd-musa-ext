# SPDX-License-Identifier: LGPL-3.0-or-later
"""PrivateUse1 implementations for ``dpa4_equiv_rmsnorm*``."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from . import _abi

SCHEMAS: dict[str, str] = {
    "dpa4_equiv_rmsnorm_fwd": (
        "dpa4_equiv_rmsnorm_fwd(Tensor x, Tensor balance_weight, Tensor adam_scale, "
        "Tensor expand_index, Tensor bias, float eps) "
        "-> (Tensor, Tensor, Tensor)"
    ),
    "dpa4_equiv_rmsnorm_bwd": (
        "dpa4_equiv_rmsnorm_bwd(Tensor grad_out, Tensor x, Tensor balance_weight, "
        "Tensor adam_scale, Tensor expand_index, Tensor inv_rms, Tensor x0_mean) "
        "-> (Tensor, Tensor, Tensor)"
    ),
    "dpa4_equiv_rmsnorm_bwd2": (
        "dpa4_equiv_rmsnorm_bwd2(Tensor? h_gx, Tensor? h_gscale, Tensor? h_gbias, "
        "Tensor grad_out, Tensor x, Tensor balance_weight, Tensor adam_scale, "
        "Tensor expand_index, Tensor inv_rms, Tensor x0_mean) -> (Tensor, Tensor, Tensor)"
    ),
}


def dpa4_equiv_rmsnorm_fwd(x, balance_weight, adam_scale, expand_index, bias, eps):
    x = x.contiguous()
    h = _abi.libs()
    lmax = adam_scale.shape[0] - 1
    scale = torch.index_select(adam_scale, 0, expand_index).contiguous()
    N, _, F, C = x.shape
    y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    inv_rms = torch.empty((N, F), device=x.device, dtype=torch.float32)
    mean0 = torch.empty((N, F), device=x.device, dtype=torch.float32)
    rc = h["norm"].equiv_rmsnorm_fwd_f32_launch(
        x.data_ptr(), scale.data_ptr(), bias.data_ptr(),
        y.data_ptr(), inv_rms.data_ptr(), mean0.data_ptr(),
        N, F, C, int(lmax), float(eps), _abi.stream(),
    )
    if rc != 0:
        raise RuntimeError(f"equiv_rmsnorm_fwd_f32_launch failed: {rc}")
    return y, inv_rms, mean0


def dpa4_equiv_rmsnorm_bwd(grad_out, x, balance_weight, adam_scale, expand_index, inv_rms, x0_mean):
    grad_out = grad_out.contiguous()
    x = x.contiguous()
    h = _abi.libs()
    lmax = adam_scale.shape[0] - 1
    scale = torch.index_select(adam_scale, 0, expand_index).contiguous()
    N, _, F, C = x.shape
    dx = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    grad_scale = torch.empty(adam_scale.shape, device=x.device, dtype=torch.float32)
    dbias = torch.empty((F, C), device=x.device, dtype=torch.float32)
    rc = h["norm"].equiv_rmsnorm_bwd_f32_launch(
        grad_out.data_ptr(), x.data_ptr(), scale.data_ptr(),
        inv_rms.data_ptr(), x0_mean.data_ptr(),
        dx.data_ptr(), grad_scale.data_ptr(), dbias.data_ptr(),
        N, F, C, int(lmax), _abi.stream(),
    )
    if rc != 0:
        raise RuntimeError(f"equiv_rmsnorm_bwd_f32_launch failed: {rc}")
    return dx, grad_scale, dbias


@triton.jit
def _equiv_rmsnorm_bwd2_kernel(
    h_dx_ptr, h_dscale_ptr, h_dbias_ptr,
    dy_ptr, x_ptr, bw_ptr, adam_scale_ptr, exp_idx_ptr, inv_rms_ptr, mean0_ptr,
    g_dy_ptr, g_x_ptr, g_scale_part_ptr,
    N, D, F, C, LMAX_P1: tl.constexpr,
    HAS_HDX: tl.constexpr, HAS_HDSCALE: tl.constexpr, HAS_HDBIAS: tl.constexpr,
    BLOCK_D: tl.constexpr, BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= N * F:
        return
    n = pid // F
    f = pid % F

    d_offs = tl.arange(0, BLOCK_D)
    c_offs = tl.arange(0, BLOCK_C)
    d_mask = d_offs < D
    c_mask = c_offs < C
    dc_mask = d_mask[:, None] & c_mask[None, :]
    is_d0 = (d_offs == 0)[:, None]

    base_nf = n * D * F * C + f * C
    dc_offs = base_nf + d_offs[:, None] * (F * C) + c_offs[None, :]

    r = tl.load(inv_rms_ptr + pid)
    r2 = r * r
    r3 = r2 * r
    r5 = r3 * r2
    mean0 = tl.load(mean0_ptr + pid)

    x_val = tl.load(x_ptr + dc_offs, mask=dc_mask, other=0.0)
    xc = tl.where(is_d0, x_val - mean0, x_val)
    dy = tl.load(dy_ptr + dc_offs, mask=dc_mask, other=0.0)
    w = tl.load(bw_ptr + d_offs, mask=d_mask, other=0.0)[:, None]

    l_idx = tl.load(exp_idx_ptr + d_offs, mask=d_mask, other=0)
    s_offs = l_idx[:, None] * (F * C) + f * C + c_offs[None, :]
    S = tl.load(adam_scale_ptr + s_offs, mask=dc_mask, other=0.0)

    g_dy = tl.zeros((BLOCK_D, BLOCK_C), dtype=tl.float32)
    p_h = tl.zeros((BLOCK_D, BLOCK_C), dtype=tl.float32)
    a = 0.0

    if HAS_HDX:
        h_dx = tl.load(h_dx_ptr + dc_offs, mask=dc_mask, other=0.0)
        h_d0 = tl.sum(tl.where(is_d0, h_dx, 0.0), axis=0)[None, :]
        h_mean0 = tl.sum(h_d0, axis=1)[:, None] / C
        p_h = tl.where(is_d0, h_dx - h_mean0, h_dx)
        a = tl.sum(p_h * xc * w)
        term = r * (p_h - r2 * a * xc)
        g_dy += S * term
        g_sp_raw = dy * term
        for l in tl.static_range(LMAX_P1):
            gl = tl.sum(tl.where((l_idx[:, None] == l) & dc_mask, g_sp_raw, 0.0), axis=0)
            tl.store(g_scale_part_ptr + ((l * F + f) * N + n) * C + c_offs, gl, mask=c_mask)

    p_v = tl.zeros((BLOCK_D, BLOCK_C), dtype=tl.float32)
    c_dot = 0.0
    if HAS_HDSCALE:
        H_s = tl.load(h_dscale_ptr + s_offs, mask=dc_mask, other=0.0)
        g_dy += r * H_s * xc
        v = dy * H_s
        v_d0 = tl.sum(tl.where(is_d0, v, 0.0), axis=0)[None, :]
        v_mean0 = tl.sum(v_d0, axis=1)[:, None] / C
        p_v = tl.where(is_d0, v - v_mean0, v)
        c_dot = tl.sum(v * xc)

    if HAS_HDBIAS:
        hb = tl.load(h_dbias_ptr + f * C + c_offs, mask=c_mask, other=0.0)[None, :]
        g_dy = tl.where(is_d0, g_dy + hb, g_dy)

    g_x = tl.zeros((BLOCK_D, BLOCK_C), dtype=tl.float32)
    if HAS_HDX:
        u = dy * S
        u_d0 = tl.sum(tl.where(is_d0, u, 0.0), axis=0)[None, :]
        u_mean0 = tl.sum(u_d0, axis=1)[:, None] / C
        p_u = tl.where(is_d0, u - u_mean0, u)
        dot = tl.sum(u * xc)
        b_dot = tl.sum(u * p_h)
        g_x = (
            r * p_v
            - r3 * a * p_u
            - r3 * dot * w * p_h
            + (-r3 * (b_dot + c_dot) + 3.0 * r5 * dot * a) * w * xc
        )
    elif HAS_HDSCALE:
        g_x = r * p_v - r3 * c_dot * w * xc

    tl.store(g_dy_ptr + dc_offs, g_dy, mask=dc_mask)
    tl.store(g_x_ptr + dc_offs, g_x, mask=dc_mask)


def dpa4_equiv_rmsnorm_bwd2(h_dx, h_dscale, h_dbias, grad_out, x, balance_weight, adam_scale, expand_index, inv_rms, x0_mean):
    dy = grad_out.contiguous()
    x = x.contiguous()
    if h_dx is None and h_dscale is None and h_dbias is None:
        return torch.zeros_like(dy), torch.zeros_like(x), torch.zeros_like(adam_scale)

    N, D, F, C = x.shape
    lmax_p1 = int(adam_scale.shape[0])
    g_dy = torch.empty_like(dy)
    g_x = torch.empty_like(x)
    has_hdx = h_dx is not None
    has_hds = h_dscale is not None
    has_hdb = h_dbias is not None
    g_sp = torch.empty((lmax_p1, F, N, C), device=x.device, dtype=torch.float32) if has_hdx else dy
    bd = triton.next_power_of_2(D)
    bc = triton.next_power_of_2(C)
    nw = 1 if bd * bc <= 512 else 2
    _equiv_rmsnorm_bwd2_kernel[(N * F,)](
        h_dx.contiguous() if has_hdx else dy,
        h_dscale.contiguous() if has_hds else dy,
        h_dbias.contiguous() if has_hdb else dy,
        dy, x, balance_weight, adam_scale, expand_index, inv_rms, x0_mean,
        g_dy, g_x, g_sp,
        N, D, F, C, LMAX_P1=lmax_p1,
        HAS_HDX=has_hdx, HAS_HDSCALE=has_hds, HAS_HDBIAS=has_hdb,
        BLOCK_D=bd, BLOCK_C=bc, num_warps=nw,
    )
    if has_hdx:
        g_scale = g_sp.sum(dim=2)
    else:
        g_scale = torch.zeros_like(adam_scale)
    return g_dy, g_x, g_scale


class _EquivRMSNormBwdFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dy, x, scale, inv_rms, mean0, balance_weight, expand_index, lmax):
        dx, dscale, dbias = torch.ops.deepmd.dpa4_equiv_rmsnorm_bwd(
            dy, x, scale, inv_rms, mean0, int(lmax)
        )
        ctx.save_for_backward(dy, x, scale, inv_rms, mean0, balance_weight, expand_index)
        return dx, dscale, dbias

    @staticmethod
    def backward(ctx, h_dx, h_dscale, h_dbias):
        if h_dx is None and h_dscale is None and h_dbias is None:
            return None, None, None, None, None, None, None, None
        dy, x, scale, inv_rms, mean0, balance_weight, expand_index = ctx.saved_tensors
        g_dy, g_x, g_scale = torch.ops.deepmd.dpa4_equiv_rmsnorm_bwd2(
            h_dx, h_dscale, h_dbias, dy, x, scale, inv_rms, mean0, balance_weight, expand_index
        )
        return g_dy, g_x, g_scale, None, None, None, None, None


class _EquivRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, bias, balance_weight, expand_index, lmax, eps):
        y, inv_rms, mean0 = torch.ops.deepmd.dpa4_equiv_rmsnorm_fwd(
            x, scale, bias, int(lmax), float(eps)
        )
        ctx.save_for_backward(x, scale, inv_rms, mean0, balance_weight, expand_index)
        ctx.lmax = int(lmax)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, scale, inv_rms, mean0, balance_weight, expand_index = ctx.saved_tensors
        dx, dscale, dbias = _EquivRMSNormBwdFn.apply(
            dy.contiguous(), x, scale, inv_rms, mean0, balance_weight, expand_index, ctx.lmax
        )
        return dx, dscale, dbias, None, None, None, None


def musa_equiv_rmsnorm(x, scale, bias, balance_weight, expand_index, lmax, eps):
    return _EquivRMSNormFn.apply(x, scale, bias, balance_weight, expand_index, lmax, eps)


IMPLS = {
    "dpa4_equiv_rmsnorm_fwd": dpa4_equiv_rmsnorm_fwd,
    "dpa4_equiv_rmsnorm_bwd": dpa4_equiv_rmsnorm_bwd,
    "dpa4_equiv_rmsnorm_bwd2": dpa4_equiv_rmsnorm_bwd2,
}
