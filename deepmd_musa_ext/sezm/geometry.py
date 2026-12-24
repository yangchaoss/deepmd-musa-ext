# SPDX-License-Identifier: LGPL-3.0-or-later
"""PrivateUse1 implementations for ``dpa4_grid_pair*`` and ``dpa4_zonal_scatter*``."""
from __future__ import annotations

import torch

from . import _abi

SCHEMAS: dict[str, str] = {
    "dpa4_grid_pair": (
        "dpa4_grid_pair(Tensor left, Tensor right, Tensor to_grid, Tensor from_grid) -> Tensor"
    ),
    "dpa4_grid_pair_backward": (
        "dpa4_grid_pair_backward(Tensor grad_out, Tensor left, Tensor right, Tensor to_grid, Tensor from_grid) -> (Tensor, Tensor)"
    ),
    "dpa4_zonal_scatter": (
        "dpa4_zonal_scatter(Tensor zonal, Tensor radial, Tensor dst, Tensor dst_order, Tensor dst_rowptr, Tensor node_scale, SymInt node_count) -> Tensor"
    ),
    "dpa4_zonal_scatter_backward": (
        "dpa4_zonal_scatter_backward(Tensor grad_out, Tensor zonal, Tensor radial, Tensor dst, Tensor node_scale) -> (Tensor, Tensor)"
    ),
}


def dpa4_grid_pair(left, right, to_grid, from_grid):
    h = _abi.libs()
    l_c = left.contiguous()
    r_c = right.contiguous()
    t_c = to_grid.contiguous()
    f_c = from_grid.contiguous()
    _, p, c = l_c.shape
    n = l_c.shape[0]
    g = t_c.shape[0]
    out = torch.empty(l_c.shape, device=l_c.device, dtype=l_c.dtype)
    rc = h["gp"].sezm_grid_pair_fwd(
        p, l_c.data_ptr(), r_c.data_ptr(), t_c.data_ptr(), f_c.data_ptr(), out.data_ptr(),
        n, c, g, _abi.stream(),
    )
    assert rc == 0, f"sezm_grid_pair_fwd rc={rc}"
    return out


def dpa4_grid_pair_backward(grad_out, left, right, to_grid, from_grid):
    h = _abi.libs()
    go_c = grad_out.contiguous()
    l_c = left.contiguous()
    r_c = right.contiguous()
    t_c = to_grid.contiguous()
    f_c = from_grid.contiguous()
    n, p, c = l_c.shape
    g = t_c.shape[0]
    gl = torch.empty(l_c.shape, device=l_c.device, dtype=l_c.dtype)
    gr = torch.empty(r_c.shape, device=r_c.device, dtype=r_c.dtype)
    rc = h["gp"].sezm_grid_pair_bwd(
        p, go_c.data_ptr(), l_c.data_ptr(), r_c.data_ptr(), t_c.data_ptr(), f_c.data_ptr(),
        gl.data_ptr(), gr.data_ptr(), n, c, g, _abi.stream(),
    )
    assert rc == 0, f"sezm_grid_pair_bwd rc={rc}"
    return gl, gr


def dpa4_zonal_scatter(zonal, radial, dst, dst_order, dst_rowptr, node_scale, node_count):
    h = _abi.libs()
    z_c = zonal.contiguous()
    r_c = radial.contiguous()
    d_c = dst.contiguous()
    o_c = dst_order.contiguous()
    rp_c = dst_rowptr.contiguous()
    ns_c = node_scale.reshape(-1).contiguous()
    r_dim = z_c.shape[1]
    lmax = int(round((r_dim + 1) ** 0.5)) - 1
    n_slot = r_c.shape[1]
    c = r_c.shape[2]
    n = int(node_count)
    out = torch.empty((n, r_dim + 1, c), device=z_c.device, dtype=torch.float32)
    rc = h["zs"].sezm_zonal_scatter_fwd(
        lmax, z_c.data_ptr(), r_c.data_ptr(), o_c.data_ptr(), rp_c.data_ptr(), ns_c.data_ptr(),
        out.data_ptr(), n, c, n_slot, _abi.stream(),
    )
    assert rc == 0, f"sezm_zonal_scatter_fwd rc={rc}"
    return out


def dpa4_zonal_scatter_backward(grad_out, zonal, radial, dst, node_scale):
    h = _abi.libs()
    go_c = grad_out.contiguous()
    z_c = zonal.contiguous()
    r_c = radial.contiguous()
    d_c = dst.contiguous()
    ns_c = node_scale.reshape(-1).contiguous()
    e, r_dim = z_c.shape
    lmax = int(round((r_dim + 1) ** 0.5)) - 1
    n_slot = r_c.shape[1]
    c = r_c.shape[2]
    gz = torch.empty(z_c.shape, device=z_c.device, dtype=z_c.dtype)
    gr = torch.zeros(r_c.shape, device=r_c.device, dtype=r_c.dtype)
    rc = h["zs"].sezm_zonal_scatter_bwd(
        lmax, go_c.data_ptr(), z_c.data_ptr(), r_c.data_ptr(), d_c.data_ptr(), ns_c.data_ptr(),
        gz.data_ptr(), gr.data_ptr(), e, c, n_slot, _abi.stream(),
    )
    assert rc == 0, f"sezm_zonal_scatter_bwd rc={rc}"
    return gz, gr


class _GridPairBwdFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad_out, left, right, to_grid, from_grid):
        go_c = grad_out.contiguous()
        g_left, g_right = torch.ops.deepmd.dpa4_grid_pair_backward(
            go_c, left, right, to_grid, from_grid
        )
        ctx.save_for_backward(go_c, left, right, to_grid, from_grid)
        return g_left, g_right

    @staticmethod
    def backward(ctx, h_gl, h_gr):
        go_c, left, right, to_grid, from_grid = ctx.saved_tensors
        t1 = (
            torch.ops.deepmd.dpa4_grid_pair(h_gl, right, to_grid, from_grid)
            if h_gl is not None
            else None
        )
        t2 = (
            torch.ops.deepmd.dpa4_grid_pair(left, h_gr, to_grid, from_grid)
            if h_gr is not None
            else None
        )
        if t1 is not None and t2 is not None:
            g2_go = t1 + t2
        elif t1 is not None:
            g2_go = t1
        elif t2 is not None:
            g2_go = t2
        else:
            g2_go = torch.zeros_like(go_c)
        g2_l = (
            torch.ops.deepmd.dpa4_grid_pair_backward(go_c, left, h_gr, to_grid, from_grid)[0]
            if h_gr is not None
            else torch.zeros_like(left)
        )
        g2_r = (
            torch.ops.deepmd.dpa4_grid_pair_backward(go_c, h_gl, right, to_grid, from_grid)[1]
            if h_gl is not None
            else torch.zeros_like(right)
        )
        return g2_go, g2_l, g2_r, None, None


class _GridPairFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, left, right, to_grid, from_grid):
        out = torch.ops.deepmd.dpa4_grid_pair(left, right, to_grid, from_grid)
        ctx.save_for_backward(left, right, to_grid, from_grid)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        left, right, to_grid, from_grid = ctx.saved_tensors
        g_left, g_right = _GridPairBwdFn.apply(grad_out, left, right, to_grid, from_grid)
        return g_left, g_right, None, None


def musa_grid_pair(left, right, to_grid, from_grid):
    return _GridPairFn.apply(left, right, to_grid, from_grid)


def musa_grid_pair_train(left, right, to_grid, from_grid, n_frames):
    n_batch, coeff_dim, n_focus, nf_cw = left.shape
    if n_focus != 1:
        raise RuntimeError(f"Expected n_focus == 1 for musa_grid_pair_train, got {left.shape}")
    c_wide = nf_cw // n_frames
    flat_p = coeff_dim * n_frames
    out = _GridPairFn.apply(
        left.reshape(n_batch, flat_p, c_wide),
        right.reshape(n_batch, flat_p, c_wide),
        to_grid,
        from_grid,
    )
    return out.reshape(n_batch, coeff_dim, 1, nf_cw)


class _ZonalScatterBwdFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad_out, zonal, radial, dst, dst_order, dst_rowptr, node_scale, out, node_count):
        go_c = grad_out.contiguous()
        g_zonal, g_radial = torch.ops.deepmd.dpa4_zonal_scatter_backward(
            go_c, zonal, radial, dst, node_scale
        )
        g_scale = ((go_c * out).sum(dim=(1, 2)) / node_scale.reshape(-1)).reshape_as(node_scale)
        ctx.save_for_backward(go_c, zonal, radial, dst, dst_order, dst_rowptr, node_scale, out)
        ctx.node_count = node_count
        return g_zonal, g_radial, g_scale

    @staticmethod
    def backward(ctx, h_gz, h_gr, h_gs):
        go_c, zonal, radial, dst, dst_order, dst_rowptr, node_scale, out = ctx.saved_tensors
        node_count = ctx.node_count
        ns_1d = node_scale.reshape(-1)
        t1 = (
            torch.ops.deepmd.dpa4_zonal_scatter(
                h_gz, radial, dst, dst_order, dst_rowptr, ns_1d, node_count
            )
            if h_gz is not None
            else None
        )
        t2 = (
            torch.ops.deepmd.dpa4_zonal_scatter(
                zonal, h_gr, dst, dst_order, dst_rowptr, ns_1d, node_count
            )
            if h_gr is not None
            else None
        )
        if t1 is not None and t2 is not None:
            t12 = t1 + t2
        elif t1 is not None:
            t12 = t1
        else:
            t12 = t2

        g2_go = t12.clone() if t12 is not None else torch.zeros_like(go_c)
        if h_gs is not None:
            g2_go.add_((out / ns_1d[:, None, None]) * h_gs.reshape(-1)[:, None, None])

        g2_ns = (
            ((go_c * t12).sum(dim=(1, 2)) / ns_1d).reshape_as(node_scale)
            if t12 is not None
            else torch.zeros_like(node_scale)
        )
        g2_z = (
            torch.ops.deepmd.dpa4_zonal_scatter_backward(
                go_c, zonal, h_gr, dst, ns_1d
            )[0]
            if h_gr is not None
            else torch.zeros_like(zonal)
        )
        g2_r = (
            torch.ops.deepmd.dpa4_zonal_scatter_backward(
                go_c, h_gz, radial, dst, ns_1d
            )[1]
            if h_gz is not None
            else torch.zeros_like(radial)
        )
        if h_gs is not None:
            gz_s, gr_s = torch.ops.deepmd.dpa4_zonal_scatter_backward(
                go_c, zonal, radial, dst, h_gs.reshape(-1)
            )
            g2_z = g2_z + gz_s
            g2_r = g2_r + gr_s
        return g2_go, g2_z, g2_r, None, None, None, g2_ns, None, None


class _ZonalScatterFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, zonal, radial, dst, dst_order, dst_rowptr, node_scale, node_count):
        out = torch.ops.deepmd.dpa4_zonal_scatter(
            zonal, radial, dst, dst_order, dst_rowptr, node_scale, node_count
        )
        ctx.save_for_backward(zonal, radial, dst, dst_order, dst_rowptr, node_scale, out)
        ctx.node_count = node_count
        return out

    @staticmethod
    def backward(ctx, grad_out):
        zonal, radial, dst, dst_order, dst_rowptr, node_scale, out = ctx.saved_tensors
        g_zonal, g_radial, g_scale = _ZonalScatterBwdFn.apply(
            grad_out, zonal, radial, dst, dst_order, dst_rowptr, node_scale, out, ctx.node_count
        )
        return g_zonal, g_radial, None, None, None, g_scale, None


def musa_zonal_scatter(zonal, radial, dst, dst_order, dst_rowptr, node_scale, node_count):
    return _ZonalScatterFn.apply(
        zonal, radial, dst, dst_order, dst_rowptr, node_scale, node_count
    )


IMPLS = {
    "dpa4_grid_pair": dpa4_grid_pair,
    "dpa4_grid_pair_backward": dpa4_grid_pair_backward,
    "dpa4_zonal_scatter": dpa4_zonal_scatter,
    "dpa4_zonal_scatter_backward": dpa4_zonal_scatter_backward,
}
