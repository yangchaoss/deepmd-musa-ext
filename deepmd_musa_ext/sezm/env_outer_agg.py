# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fused Triton CSR outer-product + segment-sum for EnvironmentInitialEmbedding."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

SCHEMAS: dict[str, str] = {
    "sezm_env_outer_agg": (
        "sezm_env_outer_agg(Tensor r_tilde, Tensor g, Tensor dst, "
        "Tensor dst_order, Tensor dst_rowptr, int n_nodes) -> Tensor"
    ),
    "sezm_env_outer_agg_bwd": (
        "sezm_env_outer_agg_bwd(Tensor gea, Tensor r_tilde, Tensor g, Tensor dst, "
        "Tensor dst_order, Tensor dst_rowptr, int n_nodes) -> (Tensor, Tensor)"
    ),
    "sezm_env_outer_agg_bwd2": (
        "sezm_env_outer_agg_bwd2(Tensor gea, Tensor hr, Tensor hg, Tensor r_tilde, Tensor g, "
        "Tensor dst, Tensor dst_order, Tensor dst_rowptr, int n_nodes) -> (Tensor, Tensor, Tensor)"
    ),
}


@triton.jit
def _env_outer_agg_csr_fwd_kernel(
    r_ptr,
    g_ptr,
    order_ptr,
    rp_ptr,
    out_ptr,
    n_nodes,
    embed_dim,
    COORD_DIM: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    n = tl.program_id(0)
    if n >= n_nodes:
        return
    start = tl.load(rp_ptr + n)
    end = tl.load(rp_ptr + n + 1)
    cg = tl.arange(0, BLOCK_G)
    mg = cg < embed_dim
    acc0 = tl.zeros((BLOCK_G,), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_G,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_G,), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_G,), dtype=tl.float32)
    for k in range(start, end):
        e = tl.load(order_ptr + k)
        gv = tl.load(g_ptr + e * embed_dim + cg, mask=mg, other=0.0)
        r0 = tl.load(r_ptr + e * COORD_DIM + 0)
        r1 = tl.load(r_ptr + e * COORD_DIM + 1)
        r2 = tl.load(r_ptr + e * COORD_DIM + 2)
        r3 = tl.load(r_ptr + e * COORD_DIM + 3)
        acc0 += r0 * gv
        acc1 += r1 * gv
        acc2 += r2 * gv
        acc3 += r3 * gv
    base = n * COORD_DIM * embed_dim
    tl.store(out_ptr + base + 0 * embed_dim + cg, acc0, mask=mg)
    tl.store(out_ptr + base + 1 * embed_dim + cg, acc1, mask=mg)
    tl.store(out_ptr + base + 2 * embed_dim + cg, acc2, mask=mg)
    tl.store(out_ptr + base + 3 * embed_dim + cg, acc3, mask=mg)


@triton.jit
def _env_outer_agg_csr_bwd2_kernel(
    hr_ptr,
    g_ptr,
    r_ptr,
    hg_ptr,
    order_ptr,
    rp_ptr,
    out_ptr,
    n_nodes,
    embed_dim,
    COORD_DIM: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    n = tl.program_id(0)
    if n >= n_nodes:
        return
    start = tl.load(rp_ptr + n)
    end = tl.load(rp_ptr + n + 1)
    cg = tl.arange(0, BLOCK_G)
    mg = cg < embed_dim
    acc0 = tl.zeros((BLOCK_G,), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_G,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_G,), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_G,), dtype=tl.float32)
    for k in range(start, end):
        e = tl.load(order_ptr + k)
        gv = tl.load(g_ptr + e * embed_dim + cg, mask=mg, other=0.0)
        hgv = tl.load(hg_ptr + e * embed_dim + cg, mask=mg, other=0.0)
        hr0 = tl.load(hr_ptr + e * COORD_DIM + 0)
        r0 = tl.load(r_ptr + e * COORD_DIM + 0)
        hr1 = tl.load(hr_ptr + e * COORD_DIM + 1)
        r1 = tl.load(r_ptr + e * COORD_DIM + 1)
        hr2 = tl.load(hr_ptr + e * COORD_DIM + 2)
        r2 = tl.load(r_ptr + e * COORD_DIM + 2)
        hr3 = tl.load(hr_ptr + e * COORD_DIM + 3)
        r3 = tl.load(r_ptr + e * COORD_DIM + 3)
        acc0 += hr0 * gv + r0 * hgv
        acc1 += hr1 * gv + r1 * hgv
        acc2 += hr2 * gv + r2 * hgv
        acc3 += hr3 * gv + r3 * hgv
    base = n * COORD_DIM * embed_dim
    tl.store(out_ptr + base + 0 * embed_dim + cg, acc0, mask=mg)
    tl.store(out_ptr + base + 1 * embed_dim + cg, acc1, mask=mg)
    tl.store(out_ptr + base + 2 * embed_dim + cg, acc2, mask=mg)
    tl.store(out_ptr + base + 3 * embed_dim + cg, acc3, mask=mg)


@triton.jit
def _env_outer_bwd1_kernel(
    gea_ptr,
    r_ptr,
    g_ptr,
    dst_ptr,
    gr_ptr,
    gg_ptr,
    n_edge,
    embed_dim,
    COORD_DIM: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    pid = tl.program_id(0)
    e = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    me = e < n_edge
    cg = tl.arange(0, BLOCK_G)
    mg = cg < embed_dim
    meg = me[:, None] & mg[None, :]
    d = tl.load(dst_ptr + e, mask=me, other=0)
    gv = tl.load(g_ptr + e[:, None] * embed_dim + cg[None, :], mask=meg, other=0.0)
    base_d = d[:, None] * (COORD_DIM * embed_dim)
    ge0 = tl.load(gea_ptr + base_d + 0 * embed_dim + cg[None, :], mask=meg, other=0.0)
    ge1 = tl.load(gea_ptr + base_d + 1 * embed_dim + cg[None, :], mask=meg, other=0.0)
    ge2 = tl.load(gea_ptr + base_d + 2 * embed_dim + cg[None, :], mask=meg, other=0.0)
    ge3 = tl.load(gea_ptr + base_d + 3 * embed_dim + cg[None, :], mask=meg, other=0.0)
    tl.store(gr_ptr + e * COORD_DIM + 0, tl.sum(ge0 * gv, axis=1), mask=me)
    tl.store(gr_ptr + e * COORD_DIM + 1, tl.sum(ge1 * gv, axis=1), mask=me)
    tl.store(gr_ptr + e * COORD_DIM + 2, tl.sum(ge2 * gv, axis=1), mask=me)
    tl.store(gr_ptr + e * COORD_DIM + 3, tl.sum(ge3 * gv, axis=1), mask=me)
    r0 = tl.load(r_ptr + e * COORD_DIM + 0, mask=me, other=0.0)[:, None]
    r1 = tl.load(r_ptr + e * COORD_DIM + 1, mask=me, other=0.0)[:, None]
    r2 = tl.load(r_ptr + e * COORD_DIM + 2, mask=me, other=0.0)[:, None]
    r3 = tl.load(r_ptr + e * COORD_DIM + 3, mask=me, other=0.0)[:, None]
    gg = r0 * ge0 + r1 * ge1 + r2 * ge2 + r3 * ge3
    tl.store(gg_ptr + e[:, None] * embed_dim + cg[None, :], gg, mask=meg)


def sezm_env_outer_agg(
    r_tilde: torch.Tensor,
    g: torch.Tensor,
    dst: torch.Tensor,
    dst_order: torch.Tensor,
    dst_rowptr: torch.Tensor,
    n_nodes: int,
) -> torch.Tensor:
    r_c = r_tilde.contiguous()
    g_c = g.contiguous()
    embed_dim = g_c.shape[1]
    out = torch.empty((n_nodes, 4, embed_dim), device=g_c.device, dtype=g_c.dtype)
    BLOCK_G = triton.next_power_of_2(embed_dim)
    _env_outer_agg_csr_fwd_kernel[(n_nodes,)](
        r_c, g_c, dst_order, dst_rowptr, out, n_nodes, embed_dim,
        COORD_DIM=4, BLOCK_G=BLOCK_G, num_warps=2,
    )
    return out


def sezm_env_outer_agg_bwd(
    gea: torch.Tensor,
    r_tilde: torch.Tensor,
    g: torch.Tensor,
    dst: torch.Tensor,
    dst_order: torch.Tensor,
    dst_rowptr: torch.Tensor,
    n_nodes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    gea_c = gea.contiguous()
    r_c = r_tilde.contiguous()
    g_c = g.contiguous()
    n_edge, embed_dim = g_c.shape
    gr = torch.empty_like(r_c)
    gg = torch.empty_like(g_c)
    BLOCK_E = 8
    BLOCK_G = triton.next_power_of_2(embed_dim)
    _env_outer_bwd1_kernel[(triton.cdiv(n_edge, BLOCK_E),)](
        gea_c, r_c, g_c, dst, gr, gg, n_edge, embed_dim,
        COORD_DIM=4, BLOCK_E=BLOCK_E, BLOCK_G=BLOCK_G, num_warps=4,
    )
    return gr, gg


def sezm_env_outer_agg_bwd2(
    gea: torch.Tensor,
    hr: torch.Tensor,
    hg: torch.Tensor,
    r_tilde: torch.Tensor,
    g: torch.Tensor,
    dst: torch.Tensor,
    dst_order: torch.Tensor,
    dst_rowptr: torch.Tensor,
    n_nodes: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gea_c = gea.contiguous()
    r_c = r_tilde.contiguous()
    g_c = g.contiguous()
    hr_c = hr.contiguous()
    hg_c = hg.contiguous()
    n_edge, embed_dim = g_c.shape
    BLOCK_G = triton.next_power_of_2(embed_dim)
    gg_ea = torch.empty((n_nodes, 4, embed_dim), device=g_c.device, dtype=g_c.dtype)
    _env_outer_agg_csr_bwd2_kernel[(n_nodes,)](
        hr_c, g_c, r_c, hg_c, dst_order, dst_rowptr, gg_ea, n_nodes, embed_dim,
        COORD_DIM=4, BLOCK_G=BLOCK_G, num_warps=2,
    )
    g2_r = torch.empty_like(r_c)
    g2_g = torch.empty_like(g_c)
    BLOCK_E = 8
    _env_outer_bwd1_kernel[(triton.cdiv(n_edge, BLOCK_E),)](
        gea_c, hr_c, hg_c, dst, g2_r, g2_g, n_edge, embed_dim,
        COORD_DIM=4, BLOCK_E=BLOCK_E, BLOCK_G=BLOCK_G, num_warps=4,
    )
    return gg_ea, g2_r, g2_g


class EnvOuterAggFn(torch.autograd.Function):
    """Autograd wrapper supporting 1st and 2nd order derivatives."""

    @staticmethod
    def forward(ctx, r_tilde, g, dst, dst_order, dst_rowptr, n_nodes):
        out = sezm_env_outer_agg(r_tilde, g, dst, dst_order, dst_rowptr, n_nodes)
        ctx.save_for_backward(r_tilde, g, dst, dst_order, dst_rowptr)
        ctx.n_nodes = n_nodes
        return out

    @staticmethod
    def backward(ctx, gea):
        r_tilde, g, dst, dst_order, dst_rowptr = ctx.saved_tensors
        gr, gg = _EnvOuterBwdFn.apply(gea, r_tilde, g, dst, dst_order, dst_rowptr, ctx.n_nodes)
        return gr, gg, None, None, None, None


class _EnvOuterBwdFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gea, r_tilde, g, dst, dst_order, dst_rowptr, n_nodes):
        gr, gg = sezm_env_outer_agg_bwd(gea, r_tilde, g, dst, dst_order, dst_rowptr, n_nodes)
        ctx.save_for_backward(gea, r_tilde, g, dst, dst_order, dst_rowptr)
        ctx.n_nodes = n_nodes
        return gr, gg

    @staticmethod
    def backward(ctx, h_r, h_g):
        gea, r_tilde, g, dst, dst_order, dst_rowptr = ctx.saved_tensors
        hr = h_r if h_r is not None else torch.zeros_like(r_tilde)
        hg = h_g if h_g is not None else torch.zeros_like(g)
        gg_ea, g2_r, g2_g = sezm_env_outer_agg_bwd2(
            gea, hr, hg, r_tilde, g, dst, dst_order, dst_rowptr, ctx.n_nodes
        )
        return gg_ea, g2_r, g2_g, None, None, None, None


IMPLS = {
    "sezm_env_outer_agg": sezm_env_outer_agg,
    "sezm_env_outer_agg_bwd": sezm_env_outer_agg_bwd,
    "sezm_env_outer_agg_bwd2": sezm_env_outer_agg_bwd2,
}

_REG_LIBS: list[object] = []
_REGISTERED = False


def ensure_registered() -> bool:
    """Register ``deepmd::sezm_env_outer_agg*`` ops and autograd for ``make_fx``."""
    global _REGISTERED
    if _REGISTERED:
        return True
    ops = getattr(torch.ops, "deepmd", None)
    missing = [
        schema
        for op_name, schema in SCHEMAS.items()
        if ops is None or not hasattr(ops, op_name)
    ]
    if missing:
        kind = "FRAGMENT" if ops is not None else "DEF"
        lib_def = torch.library.Library("deepmd", kind)
        for schema in missing:
            lib_def.define(schema)
        _REG_LIBS.append(lib_def)

    lib_impl = torch.library.Library("deepmd", "IMPL", "PrivateUse1")
    for op_name, impl_fn in IMPLS.items():
        lib_impl.impl(op_name, impl_fn, "PrivateUse1")
    _REG_LIBS.append(lib_impl)

    def _fwd_setup(ctx, inputs, output):
        r_tilde, g, dst, dst_order, dst_rowptr, n_nodes = inputs
        ctx.save_for_backward(r_tilde, g, dst, dst_order, dst_rowptr)
        ctx.n_nodes = n_nodes

    def _fwd_bwd(ctx, gea):
        r_tilde, g, dst, dst_order, dst_rowptr = ctx.saved_tensors
        gr, gg = torch.ops.deepmd.sezm_env_outer_agg_bwd(
            gea, r_tilde, g, dst, dst_order, dst_rowptr, ctx.n_nodes
        )
        return gr, gg, None, None, None, None

    def _bwd_setup(ctx, inputs, output):
        gea, r_tilde, g, dst, dst_order, dst_rowptr, n_nodes = inputs
        ctx.save_for_backward(gea, r_tilde, g, dst, dst_order, dst_rowptr)
        ctx.n_nodes = n_nodes

    def _bwd_bwd2(ctx, h_r, h_g):
        gea, r_tilde, g, dst, dst_order, dst_rowptr = ctx.saved_tensors
        hr = h_r if h_r is not None else torch.zeros_like(r_tilde)
        hg = h_g if h_g is not None else torch.zeros_like(g)
        gg_ea, g2_r, g2_g = torch.ops.deepmd.sezm_env_outer_agg_bwd2(
            gea, hr, hg, r_tilde, g, dst, dst_order, dst_rowptr, ctx.n_nodes
        )
        return gg_ea, g2_r, g2_g, None, None, None, None

    torch.library.register_autograd(
        "deepmd::sezm_env_outer_agg", _fwd_bwd, setup_context=_fwd_setup
    )
    torch.library.register_autograd(
        "deepmd::sezm_env_outer_agg_bwd", _bwd_bwd2, setup_context=_bwd_setup
    )
    _REGISTERED = True
    return True
