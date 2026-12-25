"""Fused Triton C3CutoffEnvelope and Bessel RadialBasis (fwd + bwd1 + bwd2) for MUSA."""
from __future__ import annotations

import math
import torch
import triton
import triton.language as tl


@triton.jit
def _c3_eval_d1_d2(u, P: tl.constexpr):
    """Return (E_p(u), dE_p/du, d2E_p/du2) for u in [0, 1]."""
    x = 1.0 - u
    series = 0.0
    for k in tl.static_range(P - 1, -1, -1):
        c = ((k + 3) * (k + 2) * (k + 1)) / 6.0
        series = c + x * series
    u2 = u * u
    u3 = u2 * u
    u4 = u2 * u2
    val = u4 * series

    coeff_d = ((P + 3) * (P + 2) * (P + 1) * P) / 6.0
    xp_m2 = 1.0
    for _ in tl.static_range(P - 2):
        xp_m2 = xp_m2 * x
    xp_m1 = xp_m2 * x if P >= 2 else 1.0
    d1 = coeff_d * u3 * xp_m1
    d2 = coeff_d * u2 * xp_m2 * (3.0 * x - (P - 1) * u) if P >= 2 else 12.0 * u2
    return val, d1, d2


@triton.jit
def _c3_env_fwd_kernel(r_ptr, out_ptr, E, INV_RCUT: tl.constexpr, P: tl.constexpr, BLOCK_E: tl.constexpr):
    pid = tl.program_id(0)
    re = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    me = re < E
    r = tl.load(r_ptr + re, mask=me, other=0.0)
    u = tl.minimum(tl.maximum(1.0 - r * INV_RCUT, 0.0), 1.0)
    val, _, _ = _c3_eval_d1_d2(u, P)
    tl.store(out_ptr + re, val, mask=me)


@triton.jit
def _c3_env_bwd1_kernel(r_ptr, d_out_ptr, dr_ptr, E, INV_RCUT: tl.constexpr, P: tl.constexpr, BLOCK_E: tl.constexpr):
    pid = tl.program_id(0)
    re = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    me = re < E
    r = tl.load(r_ptr + re, mask=me, other=0.0)
    d_out = tl.load(d_out_ptr + re, mask=me, other=0.0)
    u_raw = 1.0 - r * INV_RCUT
    in_b = (u_raw >= 0.0) & (u_raw <= 1.0)
    u = tl.minimum(tl.maximum(u_raw, 0.0), 1.0)
    _, d1, _ = _c3_eval_d1_d2(u, P)
    dr = tl.where(in_b, -INV_RCUT * d1 * d_out, 0.0)
    tl.store(dr_ptr + re, dr, mask=me)


@triton.jit
def _c3_env_bwd2_kernel(
    r_ptr, d_out_ptr, u_r_ptr,
    dr2_ptr, d_d_out_ptr,
    E, INV_RCUT: tl.constexpr, P: tl.constexpr, BLOCK_E: tl.constexpr
):
    pid = tl.program_id(0)
    re = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    me = re < E
    r = tl.load(r_ptr + re, mask=me, other=0.0)
    d_out = tl.load(d_out_ptr + re, mask=me, other=0.0)
    u_r = tl.load(u_r_ptr + re, mask=me, other=0.0)
    u_raw = 1.0 - r * INV_RCUT
    in_b = (u_raw >= 0.0) & (u_raw <= 1.0)
    u = tl.minimum(tl.maximum(u_raw, 0.0), 1.0)
    _, d1, d2 = _c3_eval_d1_d2(u, P)
    d_dr = tl.where(in_b, -INV_RCUT * d1, 0.0)
    d2_dr2 = tl.where(in_b, INV_RCUT * INV_RCUT * d2, 0.0)
    tl.store(d_d_out_ptr + re, u_r * d_dr, mask=me)
    tl.store(dr2_ptr + re, u_r * d_out * d2_dr2, mask=me)


@torch.library.custom_op("deepmd_musa::c3_env_fwd", mutates_args=())
def _c3_env_fwd_op(r: torch.Tensor, inv_rcut: float, p: int) -> torch.Tensor:
    E = r.shape[0]
    out = torch.empty_like(r)
    _c3_env_fwd_kernel[(triton.cdiv(E, 256),)](r.contiguous(), out, E, INV_RCUT=inv_rcut, P=p, BLOCK_E=256, num_warps=4)
    return out


@_c3_env_fwd_op.register_fake
def _c3_env_fwd_fake(r: torch.Tensor, inv_rcut: float, p: int) -> torch.Tensor:
    return torch.empty_like(r)


@torch.library.custom_op("deepmd_musa::c3_env_bwd1", mutates_args=())
def _c3_env_bwd1_op(r: torch.Tensor, d_out: torch.Tensor, inv_rcut: float, p: int) -> torch.Tensor:
    E = r.shape[0]
    dr = torch.empty_like(r)
    _c3_env_bwd1_kernel[(triton.cdiv(E, 256),)](r.contiguous(), d_out.contiguous(), dr, E, INV_RCUT=inv_rcut, P=p, BLOCK_E=256, num_warps=4)
    return dr


@_c3_env_bwd1_op.register_fake
def _c3_env_bwd1_fake(r: torch.Tensor, d_out: torch.Tensor, inv_rcut: float, p: int) -> torch.Tensor:
    return torch.empty_like(r)


@torch.library.custom_op("deepmd_musa::c3_env_bwd2", mutates_args=())
def _c3_env_bwd2_op(r: torch.Tensor, d_out: torch.Tensor, u_r: torch.Tensor, inv_rcut: float, p: int) -> tuple[torch.Tensor, torch.Tensor]:
    E = r.shape[0]
    dr2 = torch.empty_like(r)
    d_d_out = torch.empty_like(d_out)
    _c3_env_bwd2_kernel[(triton.cdiv(E, 256),)](
        r.contiguous(), d_out.contiguous(), u_r.contiguous(), dr2, d_d_out,
        E, INV_RCUT=inv_rcut, P=p, BLOCK_E=256, num_warps=4,
    )
    return dr2, d_d_out


@_c3_env_bwd2_op.register_fake
def _c3_env_bwd2_fake(r: torch.Tensor, d_out: torch.Tensor, u_r: torch.Tensor, inv_rcut: float, p: int) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(r), torch.empty_like(d_out)


def _c3_bwd1_setup(ctx, inputs, output):
    r, d_out, inv_rcut, p = inputs
    ctx.save_for_backward(r, d_out)
    ctx.inv_rcut = inv_rcut
    ctx.p = p


def _c3_bwd1_backward(ctx, u_r):
    r, d_out = ctx.saved_tensors
    if u_r is None:
        return None, None, None, None
    dr2, d_d_out = _c3_env_bwd2_op(r, d_out, u_r, ctx.inv_rcut, ctx.p)
    return dr2, d_d_out, None, None


_c3_env_bwd1_op.register_autograd(_c3_bwd1_backward, setup_context=_c3_bwd1_setup)


def _c3_fwd_setup(ctx, inputs, output):
    r, inv_rcut, p = inputs
    ctx.save_for_backward(r)
    ctx.inv_rcut = inv_rcut
    ctx.p = p


def _c3_fwd_backward(ctx, d_out):
    (r,) = ctx.saved_tensors
    if d_out is None:
        return None, None, None
    return _c3_env_bwd1_op(r, d_out, ctx.inv_rcut, ctx.p), None, None


_c3_env_fwd_op.register_autograd(_c3_fwd_backward, setup_context=_c3_fwd_setup)


@triton.jit
def _rbf_bessel_fwd_kernel(
    r_ptr, w_ptr, out_ptr,
    E, N_RBF: tl.constexpr, INV_RCUT: tl.constexpr, P: tl.constexpr,
    BLOCK_E: tl.constexpr, BLOCK_R: tl.constexpr
):
    pid = tl.program_id(0)
    re = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    me = re < E
    r = tl.load(r_ptr + re, mask=me, other=0.0)
    if P > 0:
        u = tl.minimum(tl.maximum(1.0 - r * INV_RCUT, 0.0), 1.0)
        env, _, _ = _c3_eval_d1_d2(u, P)
    else:
        env = 1.0
    rr = tl.arange(0, BLOCK_R)
    mr = rr < N_RBF
    w = tl.load(w_ptr + rr, mask=mr, other=0.0)
    wr = r[:, None] * w[None, :]
    small = tl.abs(wr) < 1e-6
    sinc = tl.where(small, 1.0 - wr * wr / 6.0, tl.sin(wr) / tl.where(small, 1.0, wr))
    out = w[None, :] * sinc * env[:, None]
    tl.store(out_ptr + re[:, None] * N_RBF + rr[None, :], out, mask=me[:, None] & mr[None, :])


@triton.jit
def _sinc_d0_d1_d2(wr):
    """Return (sinc(wr), d sinc / d(wr), d2 sinc / d(wr)^2) where sinc(x) = sin(x)/x."""
    small = tl.abs(wr) < 1e-3
    wr_s = tl.where(small, 1.0, wr)
    s = tl.sin(wr)
    c = tl.cos(wr)
    wr2 = wr * wr
    wr_s2 = wr_s * wr_s
    d0 = tl.where(small, 1.0 - wr2 / 6.0 + (wr2 * wr2) / 120.0, s / wr_s)
    d1 = tl.where(small, -wr / 3.0 + (wr * wr2) / 30.0, (wr * c - s) / wr_s2)
    d2 = tl.where(
        small,
        -1.0 / 3.0 + wr2 / 10.0,
        ((2.0 - wr2) * s - 2.0 * wr * c) / (wr_s2 * wr_s),
    )
    return d0, d1, d2


@triton.jit
def _rbf_bessel_bwd1_kernel(
    r_ptr, w_ptr, d_out_ptr, dr_ptr, dw_part_ptr,
    E, N_RBF: tl.constexpr, INV_RCUT: tl.constexpr, P: tl.constexpr,
    BLOCK_E: tl.constexpr, BLOCK_R: tl.constexpr
):
    pid = tl.program_id(0)
    re = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    me = re < E
    r = tl.load(r_ptr + re, mask=me, other=0.0)
    if P > 0:
        u_raw = 1.0 - r * INV_RCUT
        in_b = (u_raw >= 0.0) & (u_raw <= 1.0)
        u = tl.minimum(tl.maximum(u_raw, 0.0), 1.0)
        env, d1_u, _ = _c3_eval_d1_d2(u, P)
        denv_dr = tl.where(in_b, -INV_RCUT * d1_u, 0.0)
    else:
        env = 1.0
        denv_dr = 0.0

    rr = tl.arange(0, BLOCK_R)
    mr = rr < N_RBF
    mask = me[:, None] & mr[None, :]
    w = tl.load(w_ptr + rr, mask=mr, other=0.0)
    d_out = tl.load(d_out_ptr + re[:, None] * N_RBF + rr[None, :], mask=mask, other=0.0)

    wr = r[:, None] * w[None, :]
    d0, d1, _ = _sinc_d0_d1_d2(wr)
    raw = w[None, :] * d0
    draw_dr = (w[None, :] * w[None, :]) * d1
    draw_dw = d0 + wr * d1

    dr = tl.sum(d_out * (draw_dr * env[:, None] + raw * denv_dr[:, None]), axis=1)
    tl.store(dr_ptr + re, dr, mask=me)
    dw_p = tl.sum(d_out * draw_dw * env[:, None], axis=0)
    tl.store(dw_part_ptr + pid * N_RBF + rr, dw_p, mask=mr)


@triton.jit
def _rbf_bessel_bwd2_kernel(
    r_ptr, w_ptr, d_out_ptr, u_r_ptr, u_w_ptr,
    dr2_ptr, dw2_part_ptr, d_d_out_ptr,
    E, N_RBF: tl.constexpr, INV_RCUT: tl.constexpr, P: tl.constexpr,
    BLOCK_E: tl.constexpr, BLOCK_R: tl.constexpr
):
    pid = tl.program_id(0)
    re = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    me = re < E
    r = tl.load(r_ptr + re, mask=me, other=0.0)
    u_r = tl.load(u_r_ptr + re, mask=me, other=0.0)
    if P > 0:
        u_raw = 1.0 - r * INV_RCUT
        in_b = (u_raw >= 0.0) & (u_raw <= 1.0)
        u = tl.minimum(tl.maximum(u_raw, 0.0), 1.0)
        env, d1_u, d2_u = _c3_eval_d1_d2(u, P)
        denv_dr = tl.where(in_b, -INV_RCUT * d1_u, 0.0)
        d2env_dr2 = tl.where(in_b, INV_RCUT * INV_RCUT * d2_u, 0.0)
    else:
        env = 1.0
        denv_dr = 0.0
        d2env_dr2 = 0.0

    rr = tl.arange(0, BLOCK_R)
    mr = rr < N_RBF
    mask = me[:, None] & mr[None, :]
    w = tl.load(w_ptr + rr, mask=mr, other=0.0)
    u_w = tl.load(u_w_ptr + rr, mask=mr, other=0.0)
    d_out = tl.load(d_out_ptr + re[:, None] * N_RBF + rr[None, :], mask=mask, other=0.0)

    wr = r[:, None] * w[None, :]
    d0, d1, d2 = _sinc_d0_d1_d2(wr)
    w_b = w[None, :]
    r_b = r[:, None]
    raw = w_b * d0
    draw_dr = (w_b * w_b) * d1
    draw_dw = d0 + wr * d1
    d2raw_dr2 = (w_b * w_b * w_b) * d2
    d2raw_drdw = 2.0 * w_b * d1 + w_b * wr * d2
    d2raw_dw2 = 2.0 * r_b * d1 + r_b * wr * d2

    dphi_dr = draw_dr * env[:, None] + raw * denv_dr[:, None]
    dphi_dw = draw_dw * env[:, None]
    d2phi_dr2 = d2raw_dr2 * env[:, None] + 2.0 * draw_dr * denv_dr[:, None] + raw * d2env_dr2[:, None]
    d2phi_drdw = d2raw_drdw * env[:, None] + draw_dw * denv_dr[:, None]
    d2phi_dw2 = d2raw_dw2 * env[:, None]

    d_d_out = u_r[:, None] * dphi_dr + u_w[None, :] * dphi_dw
    tl.store(d_d_out_ptr + re[:, None] * N_RBF + rr[None, :], d_d_out, mask=mask)

    dr2 = tl.sum(d_out * (u_r[:, None] * d2phi_dr2 + u_w[None, :] * d2phi_drdw), axis=1)
    tl.store(dr2_ptr + re, dr2, mask=me)
    dw2_p = tl.sum(d_out * (u_r[:, None] * d2phi_drdw + u_w[None, :] * d2phi_dw2), axis=0)
    tl.store(dw2_part_ptr + pid * N_RBF + rr, dw2_p, mask=mr)


@torch.library.custom_op("deepmd_musa::rbf_bessel_fwd", mutates_args=())
def _rbf_bessel_fwd_op(r: torch.Tensor, w: torch.Tensor, inv_rcut: float, p: int) -> torch.Tensor:
    E = r.shape[0]
    N_RBF = w.shape[1]
    be = 128
    br = triton.next_power_of_2(N_RBF)
    out = torch.empty((E, N_RBF), device=r.device, dtype=r.dtype)
    _rbf_bessel_fwd_kernel[(triton.cdiv(E, be),)](
        r.contiguous(), w.contiguous(), out,
        E, N_RBF=N_RBF, INV_RCUT=inv_rcut, P=p, BLOCK_E=be, BLOCK_R=br, num_warps=4,
    )
    return out


@_rbf_bessel_fwd_op.register_fake
def _rbf_bessel_fwd_fake(r: torch.Tensor, w: torch.Tensor, inv_rcut: float, p: int) -> torch.Tensor:
    return torch.empty((r.shape[0], w.shape[1]), device=r.device, dtype=r.dtype)


@torch.library.custom_op("deepmd_musa::rbf_bessel_bwd1", mutates_args=())
def _rbf_bessel_bwd1_op(r: torch.Tensor, w: torch.Tensor, d_out: torch.Tensor, inv_rcut: float, p: int) -> tuple[torch.Tensor, torch.Tensor]:
    E = r.shape[0]
    N_RBF = w.shape[1]
    be = 128
    br = triton.next_power_of_2(N_RBF)
    grid = (triton.cdiv(E, be),)
    dr = torch.empty_like(r)
    dw_part = torch.empty((grid[0], N_RBF), device=r.device, dtype=r.dtype)
    _rbf_bessel_bwd1_kernel[grid](
        r.contiguous(), w.contiguous(), d_out.contiguous(), dr, dw_part,
        E, N_RBF=N_RBF, INV_RCUT=inv_rcut, P=p, BLOCK_E=be, BLOCK_R=br, num_warps=4,
    )
    return dr, dw_part.sum(dim=0, keepdim=True)


@_rbf_bessel_bwd1_op.register_fake
def _rbf_bessel_bwd1_fake(r: torch.Tensor, w: torch.Tensor, d_out: torch.Tensor, inv_rcut: float, p: int) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(r), torch.empty_like(w)


@torch.library.custom_op("deepmd_musa::rbf_bessel_bwd2", mutates_args=())
def _rbf_bessel_bwd2_op(
    r: torch.Tensor, w: torch.Tensor, d_out: torch.Tensor, u_r: torch.Tensor, u_w: torch.Tensor, inv_rcut: float, p: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    E = r.shape[0]
    N_RBF = w.shape[1]
    be = 128
    br = triton.next_power_of_2(N_RBF)
    grid = (triton.cdiv(E, be),)
    dr2 = torch.empty_like(r)
    dw2_part = torch.empty((grid[0], N_RBF), device=r.device, dtype=r.dtype)
    d_d_out = torch.empty_like(d_out)
    _rbf_bessel_bwd2_kernel[grid](
        r.contiguous(), w.contiguous(), d_out.contiguous(), u_r.contiguous(), u_w.contiguous(),
        dr2, dw2_part, d_d_out,
        E, N_RBF=N_RBF, INV_RCUT=inv_rcut, P=p, BLOCK_E=be, BLOCK_R=br, num_warps=4,
    )
    return dr2, dw2_part.sum(dim=0, keepdim=True), d_d_out


@_rbf_bessel_bwd2_op.register_fake
def _rbf_bessel_bwd2_fake(
    r: torch.Tensor, w: torch.Tensor, d_out: torch.Tensor, u_r: torch.Tensor, u_w: torch.Tensor, inv_rcut: float, p: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.empty_like(r), torch.empty_like(w), torch.empty_like(d_out)


def _rbf_bwd1_setup(ctx, inputs, output):
    r, w, d_out, inv_rcut, p = inputs
    ctx.save_for_backward(r, w, d_out)
    ctx.inv_rcut = inv_rcut
    ctx.p = p


def _rbf_bwd1_backward(ctx, u_r, u_w):
    r, w, d_out = ctx.saved_tensors
    if u_r is None:
        u_r = torch.zeros_like(r)
    if u_w is None:
        u_w = torch.zeros_like(w)
    dr2, dw2, d_d_out = _rbf_bessel_bwd2_op(r, w, d_out, u_r, u_w, ctx.inv_rcut, ctx.p)
    return dr2, dw2, d_d_out, None, None


_rbf_bessel_bwd1_op.register_autograd(_rbf_bwd1_backward, setup_context=_rbf_bwd1_setup)


def _rbf_fwd_setup(ctx, inputs, output):
    r, w, inv_rcut, p = inputs
    ctx.save_for_backward(r, w)
    ctx.inv_rcut = inv_rcut
    ctx.p = p


def _rbf_fwd_backward(ctx, d_out):
    r, w = ctx.saved_tensors
    if d_out is None:
        return None, None, None, None
    dr, dw = _rbf_bessel_bwd1_op(r, w, d_out, ctx.inv_rcut, ctx.p)
    return dr, dw, None, None


_rbf_bessel_fwd_op.register_autograd(_rbf_fwd_backward, setup_context=_rbf_fwd_setup)


def fused_c3_envelope(dst: torch.Tensor, rcut: float, p: int) -> torch.Tensor:
    return _c3_env_fwd_op(dst, 1.0 / float(rcut), int(p))


def fused_radial_bessel(r: torch.Tensor, freqs: torch.Tensor, rcut: float, exponent: int) -> torch.Tensor:
    return _rbf_bessel_fwd_op(r, freqs, 1.0 / float(rcut), int(exponent))
