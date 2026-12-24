# SPDX-License-Identifier: LGPL-3.0-or-later
"""PrivateUse1 implementations for ``dpa4_equiv_rmsnorm*``."""
from __future__ import annotations

import torch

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
    dscale = torch.empty_like(scale)
    dbias = torch.empty((F, C), device=x.device, dtype=torch.float32)
    rc = h["norm"].equiv_rmsnorm_bwd_f32_launch(
        grad_out.data_ptr(), x.data_ptr(), scale.data_ptr(),
        inv_rms.data_ptr(), x0_mean.data_ptr(),
        dx.data_ptr(), dscale.data_ptr(), dbias.data_ptr(),
        N, F, C, int(lmax), _abi.stream(),
    )
    if rc != 0:
        raise RuntimeError(f"equiv_rmsnorm_bwd_f32_launch failed: {rc}")
    grad_scale = torch.zeros_like(adam_scale)
    grad_scale.index_add_(0, expand_index, dscale)
    return dx, grad_scale, dbias


def dpa4_equiv_rmsnorm_bwd2(h_dx, h_dscale, h_dbias, grad_out, x, balance_weight, adam_scale, expand_index, inv_rms, x0_mean):
    dy = grad_out.contiguous()
    x = x.contiguous()
    scale = torch.index_select(adam_scale, 0, expand_index).contiguous()
    mean0 = x0_mean
    if h_dx is None and h_dscale is None and h_dbias is None:
        return torch.zeros_like(dy), torch.zeros_like(x), torch.zeros_like(adam_scale)

    xc = x.clone()
    xc[:, :1] -= mean0[:, None, :, None]
    r = inv_rms[:, None, :, None]
    r2 = r * r
    r3 = r2 * r
    r5 = r3 * r2
    w = balance_weight[None, :, None, None]

    p_h = None
    a = None
    if h_dx is not None:
        p_h = h_dx.clone()
        p_h[:, :1] -= p_h[:, :1].mean(dim=-1, keepdim=True)
        a = (p_h * xc * w).sum(dim=(1, 3), keepdim=True)

    S = scale.unsqueeze(0)
    if p_h is not None:
        g_dy = r * S * (p_h - r2 * a * xc)
    else:
        g_dy = torch.zeros_like(dy)
    if h_dscale is not None:
        H_s = torch.index_select(h_dscale, 0, expand_index).unsqueeze(0)
        g_dy = g_dy + r * H_s * xc
    else:
        H_s = None
    if h_dbias is not None:
        g_dy[:, 0] = g_dy[:, 0] + h_dbias.unsqueeze(0)

    if p_h is not None:
        g_s_exp = r * dy * (p_h - r2 * a * xc)
        g_scale = torch.zeros_like(adam_scale)
        g_scale.index_add_(0, expand_index, g_s_exp.sum(dim=0))
    else:
        g_scale = torch.zeros_like(adam_scale)

    if p_h is None and H_s is None:
        g_x = torch.zeros_like(x)
    else:
        p_v = None
        c_dot = None
        if H_s is not None:
            v = dy * H_s
            p_v = v.clone()
            p_v[:, :1] -= p_v[:, :1].mean(dim=-1, keepdim=True)
            c_dot = (v * xc).sum(dim=(1, 3), keepdim=True)
        if p_h is not None:
            u = dy * S
            p_u = u.clone()
            p_u[:, :1] -= p_u[:, :1].mean(dim=-1, keepdim=True)
            dot = (u * xc).sum(dim=(1, 3), keepdim=True)
            b_dot = (u * p_h).sum(dim=(1, 3), keepdim=True)
            if p_v is not None:
                g_x = (
                    r * p_v
                    - r3 * a * p_u
                    - r3 * dot * w * p_h
                    + (-r3 * (b_dot + c_dot) + 3.0 * r5 * dot * a) * w * xc
                )
            else:
                g_x = (
                    -r3 * a * p_u
                    - r3 * dot * w * p_h
                    + (-r3 * b_dot + 3.0 * r5 * dot * a) * w * xc
                )
        else:
            g_x = r * p_v - r3 * c_dot * w * xc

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
