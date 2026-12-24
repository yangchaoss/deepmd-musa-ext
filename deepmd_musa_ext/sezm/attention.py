# SPDX-License-Identifier: LGPL-3.0-or-later
"""PrivateUse1 implementations for ``dpa4_flash_atten_*`` and ``dpa4_segment_softmax_*``."""
from __future__ import annotations

import torch

from . import _abi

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
    rc = h["fa"].flash_2nd_gather_f32_launch(
        lmax, x_local.data_ptr(), hx.data_ptr(), runs_c.data_ptr(), hr.data_ptr(), rescale_c.data_ptr(),
        alpha_c.data_ptr(), ha.data_ptr(), order_c.data_ptr(), row_ptr_c.data_ptr(), d_gp.data_ptr(),
        N, F, Cf, n_head, x_local.stride(0), x_local.stride(1), x_local.stride(2), stream,
    )
    assert rc == 0, f"flash_2nd_gather rc={rc}"
    dx = torch.empty(x_local.shape, device=x_local.device, dtype=x_local.dtype)
    dr = torch.empty(runs.shape, device=runs.device, dtype=runs.dtype)
    da = torch.empty(alpha.shape, device=alpha.device, dtype=alpha.dtype)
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
