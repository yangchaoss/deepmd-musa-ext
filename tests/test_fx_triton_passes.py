# SPDX-License-Identifier: LGPL-3.0-or-later
"""Parameterized MUSA regression tests for Route-C FX and Triton fusion passes."""
from __future__ import annotations

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

import deepmd_musa_ext  # noqa: F401 - ensures MUSA ops/plugins are registered
import deepmd_musa_ext.fx_musa_opt as fmo
import deepmd_musa_ext.triton_2d_fuse as t2d
import deepmd_musa_ext.triton_scatter as ts

_HAS_MUSA = hasattr(torch, "musa") and torch.musa.is_available()
pytestmark = pytest.mark.skipif(not _HAS_MUSA, reason="MUSA device required")


def _dev() -> torch.device:
    return torch.device("musa:0")


@pytest.mark.parametrize("L", [2, 3])
def test_triton_mixing_split_vs_pytorch_and_sezm_mixing_musa(L: int) -> None:
    from deepmd_musa_ext.sezm import triton_mixing_split as tms

    dev = _dev(); CF, G, FE = 32, 2, 64
    m0, m1, rw = (L + 1) * CF, 2 * L * CF, (3 * L + 1) * CF
    torch.manual_seed(1)
    rand = lambda shape: (torch.randn(shape, device=dev) * .2).to(torch.bfloat16)
    u0, u1 = rand((FE,m0)), rand((FE,m1))
    u0_in, u1_in = u0.clone(), u1.clone()
    w0, w1, gw = rand((G+1,m0,m0)), rand((G+1,m1,m1)), rand((G,CF,L*CF))
    gout = torch.randn((FE,rw), device=dev, requires_grad=True)
    z0,z1=torch.empty((G,FE,m0),device=dev,dtype=torch.bfloat16),torch.empty((G,FE,m1),device=dev,dtype=torch.bfloat16)
    out=torch.empty((FE,rw),device=dev)
    tms.mixing_fwd_bf16_split(u0,u1,w0,w1,gw,None,out,z0,z1,L,CF,G)
    a0=u0_in.float().requires_grad_(); a1=u1_in.float().requires_grad_(); b0=w0.float().requires_grad_(); b1=w1.float().requires_grad_(); bg=gw.float().requires_grad_()
    v0,v1=a0,a1
    for g in range(G):
        z00=v0@b0[g]; z11=v1@b1[g]; q=z00[:,:CF]@bg[g]; s=torch.sigmoid(q)
        v0=torch.cat((v0[:,:CF]+z00[:,:CF]*torch.sigmoid(z00[:,:CF]),v0[:,CF:]+z00[:,CF:]*s),1)
        v1=torch.cat((v1[:,:L*CF]+z11[:,:L*CF]*s,v1[:,L*CF:]+z11[:,L*CF:]*s),1)
    ref=torch.cat((v0+v0@b0[G],v1+v1@b1[G]),1)
    first=torch.autograd.grad(ref,(a0,a1,b0,b1,bg),gout,create_graph=True)
    assert torch.allclose(out,ref.detach(),atol=.25,rtol=.05)
    assert (out.float() - ref.detach()).abs().mean().item() < 0.05
    gu0,gu1,gw0,gw1,ggw=first
    gu0_b,gu1_b= torch.empty_like(u0),torch.empty_like(u1)
    gw0_b,gw1_b,ggw_b=torch.empty_like(w0),torch.empty_like(w1),torch.empty_like(gw)
    up0,up1=torch.empty((G,FE,m0),device=dev,dtype=torch.bfloat16),torch.empty((G,FE,m1),device=dev,dtype=torch.bfloat16)
    gz0_b,gz1_b=torch.empty_like(z0),torch.empty_like(z1)
    gl_fwd=torch.empty((G,FE,L*CF),device=dev,dtype=torch.bfloat16)
    tms.mixing_bwd_h_bf16_split(gout.detach(),u0,u1,w0,w1,None,gw,z0,z1,gu0_b,gu1_b,None,gw0_b,gw1_b,ggw_b,up0,up1,gz0_b,gz1_b,None,L,CF,G,True,True,gl_out=gl_fwd)
    for got,expected in zip((gu0_b,gu1_b,gw0_b,gw1_b,ggw_b),first):
        assert torch.allclose(got.float(),expected,atol=.25,rtol=.05)

    h0,h1=rand((FE,m0)),rand((FE,m1))
    second=torch.autograd.grad((gu0*h0.float()).sum()+(gu1*h1.float()).sum(),(gout,b0,b1,bg),allow_unused=True)
    ggo=torch.empty_like(gout); gz02,gz12=torch.empty_like(z0),torch.empty_like(z1)
    gw02,gw12,ggw2=torch.empty_like(w0),torch.empty_like(w1),torch.empty_like(gw)
    tms.mixing_bwd2_bf16_split(h0.clone(),h1.clone(),gout.detach(),w0,w1,gw,z0,z1,gl_fwd,up0,up1,gz0_b,gz1_b,ggo,gz02,gz12,gw02,gw12,ggw2,L,CF,G)
    assert torch.allclose(ggo.float(), second[0], atol=.25, rtol=.05)
    assert torch.allclose(gw02[G].float(), second[1][G], atol=.25, rtol=.05)
    assert torch.allclose(gw12[G].float(), second[2][G], atol=.25, rtol=.05)

    from deepmd_musa_ext.sezm import _abi
    mix=_abi.libs().get("mix")
    if mix is not None:
        alpha = torch.ones((FE, 1), device=dev, dtype=torch.float32)
        u0_m = torch.empty((1, FE, rw), device=dev, dtype=torch.bfloat16)
        tms.merge_bf16(u0_in, u1_in, u0_m.view(FE, rw), L, CF)
        w0_m, w1_m, gw_m = w0.unsqueeze(1).contiguous(), w1.unsqueeze(1).contiguous(), gw.unsqueeze(1).contiguous()
        x_out_b = torch.empty((FE, 1, rw), device=dev, dtype=torch.bfloat16)
        z_b = torch.empty((G, 1, FE, rw), device=dev, dtype=torch.bfloat16)
        u_final_b = torch.empty((1, FE, rw), device=dev, dtype=torch.bfloat16)
        u_ping_b = torch.empty_like(u_final_b)
        u_pong_b = torch.empty_like(u_final_b)
        gl_buf_b = torch.empty((1, FE, L * CF), device=dev, dtype=torch.bfloat16)
        act_buf_b = torch.empty_like(u_final_b)
        ws_ptr, ws_bytes = _abi.get_ws(dev)
        stream = _abi.stream()
        rc = mix.mixing_fwd_bf16(
            u0_m.data_ptr(), alpha.data_ptr(), w0_m.data_ptr(), w1_m.data_ptr(), gw_m.data_ptr(),
            x_out_b.data_ptr(), z_b.data_ptr(), u_final_b.data_ptr(),
            u_ping_b.data_ptr(), u_pong_b.data_ptr(), gl_buf_b.data_ptr(), act_buf_b.data_ptr(),
            ws_ptr, ws_bytes, G, 1, FE, L, CF, 0, stream,
        )
        assert rc == 0, f"mixing_fwd_bf16 rc={rc}"
        assert torch.allclose(out, x_out_b.float().squeeze(1), atol=.15, rtol=.05)

        gout_b = gout.detach().to(torch.bfloat16).unsqueeze(1).contiguous()
        grad_u0_b = torch.empty_like(u0_m)
        grad_w0_b, grad_w1_b, grad_gw_b = torch.empty_like(w0_m), torch.empty_like(w1_m), torch.empty_like(gw_m)
        upstream_b = torch.empty((G, 1, FE, rw), device=dev, dtype=torch.bfloat16)
        grad_z_b = torch.empty_like(z_b)
        kept_gl_b = torch.empty((G, 1, FE, L * CF), device=dev, dtype=torch.bfloat16)
        g_focus_b = torch.empty_like(u_final_b)
        g_pong_b = torch.empty_like(u_final_b)
        gl_scr_b = torch.empty_like(gl_buf_b)
        glog_scr_b = torch.empty_like(gl_buf_b)
        rc = mix.mixing_bwd_h_bf16(
            gout_b.data_ptr(), gout_b.data_ptr(), z_b.data_ptr(), u_final_b.data_ptr(), alpha.data_ptr(),
            w0_m.data_ptr(), w1_m.data_ptr(), gw_m.data_ptr(), u0_m.data_ptr(),
            grad_u0_b.data_ptr(), _abi.ptr(None), grad_w0_b.data_ptr(), grad_w1_b.data_ptr(), grad_gw_b.data_ptr(),
            upstream_b.data_ptr(), grad_z_b.data_ptr(), kept_gl_b.data_ptr(),
            g_focus_b.data_ptr(), g_pong_b.data_ptr(), gl_scr_b.data_ptr(), glog_scr_b.data_ptr(),
            ws_ptr, ws_bytes, G, 1, FE, L, CF, 0, 1, 1, stream, _abi.ptr(None), _abi.ptr(None),
        )
        assert rc == 0, f"mixing_bwd_h_bf16 rc={rc}"
        gu_m = torch.empty((FE, rw), device=dev, dtype=torch.bfloat16)
        tms.merge_bf16(gu0_b, gu1_b, gu_m, L, CF)
        assert torch.allclose(gu_m, grad_u0_b.squeeze(0), atol=.15, rtol=.05)
        assert torch.allclose(gw0_b, grad_w0_b.squeeze(1), atol=.15, rtol=.05)
        assert torch.allclose(gw1_b, grad_w1_b.squeeze(1), atol=.15, rtol=.05)
        assert torch.allclose(ggw_b, grad_gw_b.squeeze(1), atol=.15, rtol=.05)

        hu0_m = torch.empty((1, FE, rw), device=dev, dtype=torch.bfloat16)
        tms.merge_bf16(h0, h1, hu0_m.view(FE, rw), L, CF)
        ggo_b = torch.empty((FE, 1, rw), device=dev, dtype=torch.bfloat16)
        gz2_b = torch.empty_like(z_b)
        gw02_b, gw12_b, ggw2_b = torch.empty_like(w0_m), torch.empty_like(w1_m), torch.empty_like(gw_m)
        hgz_b = torch.empty_like(u_final_b)
        hq_eff_b, dq_b = torch.empty_like(gl_buf_b), torch.empty_like(gl_buf_b)
        rc = mix.mixing_bwd2_bf16(
            gout_b.data_ptr(), gout_b.data_ptr(), z_b.data_ptr(), alpha.data_ptr(),
            w0_m.data_ptr(), w1_m.data_ptr(), gw_m.data_ptr(), hu0_m.data_ptr(),
            _abi.ptr(upstream_b), _abi.ptr(grad_z_b), _abi.ptr(kept_gl_b), _abi.ptr(None),
            ggo_b.data_ptr(), gz2_b.data_ptr(), _abi.ptr(None),
            gw02_b.data_ptr(), gw12_b.data_ptr(), ggw2_b.data_ptr(), _abi.ptr(None),
            hgz_b.data_ptr(), hq_eff_b.data_ptr(), dq_b.data_ptr(), ws_ptr, ws_bytes,
            G, 1, FE, L, CF, 0, stream,
        )
        assert rc == 0, f"mixing_bwd2_bf16 rc={rc}"
        gz2_m = torch.empty((G, FE, rw), device=dev, dtype=torch.bfloat16)
        tms.merge_bf16(gz02.view(G * FE, m0), gz12.view(G * FE, m1), gz2_m.view(G * FE, rw), L, CF)
        assert torch.allclose(ggo, ggo_b.float().squeeze(1), atol=.15, rtol=.05)
        assert torch.allclose(gz2_m, gz2_b.squeeze(1), atol=.15, rtol=.05)
        assert torch.allclose(gw02.float(), gw02_b.squeeze(1).float(), atol=.15, rtol=.05)
        assert torch.allclose(gw12.float(), gw12_b.squeeze(1).float(), atol=.15, rtol=.05)
        assert torch.allclose(ggw2, ggw2_b.squeeze(1), atol=.15, rtol=.05)


def test_dedup_sort_with_order_ph_select_and_remainder() -> None:
    dev = _dev()

    class Mod(torch.nn.Module):
        def forward(self, edge_index: torch.Tensor, x: torch.Tensor, dst_order: torch.Tensor, rowptr: torch.Tensor):
            dst_a = torch.remainder(edge_index[1], 16)
            dst_b = edge_index[1]
            y1 = ts._csr_segment_sum_dst_op(x, dst_order, rowptr, dst_a, 16)
            s_res = torch.sort(dst_b, stable=True)
            y2 = x.index_select(0, s_res.indices)
            return y1, y2

    ei = torch.randint(0, 16, (2, 20000), device=dev, dtype=torch.int64)
    x = torch.randn((20000, 4), device=dev, dtype=torch.float32)
    dst_order = torch.sort(ei[1], stable=True).indices
    counts = torch.bincount(ei[1], minlength=16)
    rowptr = torch.zeros(17, device=dev, dtype=torch.int64)
    rowptr[1:] = counts.cumsum(0)

    gm = make_fx(Mod())(ei, x, dst_order, rowptr)
    before = sum(1 for n in gm.graph.nodes if n.op == "call_function" and "sort" in str(n.target))
    ref0, ref1 = gm(ei, x, dst_order, rowptr)
    assert fmo._opt_dedup_sort_with_order_ph(gm)
    gm.recompile()
    after = sum(1 for n in gm.graph.nodes if n.op == "call_function" and "sort" in str(n.target))
    opt0, opt1 = gm(ei, x, dst_order, rowptr)

    assert before == 1 and after == 0
    assert torch.equal(ref0, opt0) and torch.equal(ref1, opt1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64, torch.int64])
@pytest.mark.parametrize("dim_c", [1, 3, 8, 32])
def test_fast_index_select_triton_dtypes(dtype: torch.dtype, dim_c: int) -> None:
    dev = _dev()
    idx = torch.randint(0, 256, (16384,), device=dev, dtype=torch.int64)
    if dtype.is_floating_point:
        x = torch.randn((256, dim_c), device=dev, dtype=torch.float32).to(dtype)
    else:
        x = torch.randint(0, 100, (256, dim_c), device=dev, dtype=dtype)
    if dim_c == 1:
        x = x.squeeze(-1)

    with torch.no_grad():
        got = fmo.fast_index_select(x, 0, idx)
    ref = torch.index_select(x, 0, idx)
    assert got.dtype == ref.dtype and got.shape == ref.shape
    assert torch.equal(got, ref)


def test_fast_index_select_thresholds_fallback() -> None:
    dev = _dev()
    x_wide = torch.randn((128, 64), device=dev, dtype=torch.float32)
    idx_long = torch.randint(0, 128, (16384,), device=dev, dtype=torch.int64)
    idx_short = torch.randint(0, 128, (1024,), device=dev, dtype=torch.int64)
    with torch.no_grad():
        assert torch.equal(fmo.fast_index_select(x_wide, 0, idx_long), torch.index_select(x_wide, 0, idx_long))
        assert torch.equal(fmo.fast_index_select(x_wide[:, :16].contiguous(), 0, idx_short), torch.index_select(x_wide[:, :16].contiguous(), 0, idx_short))


def test_sorted_zeros_index_add_fx_pass() -> None:
    dev = _dev()

    class Mod(torch.nn.Module):
        def forward(self, idx: torch.Tensor, s0: torch.Tensor, s1: torch.Tensor):
            z0 = torch.zeros((4096, 32), device=s0.device, dtype=s0.dtype)
            z1 = torch.zeros((4096, 32), device=s1.device, dtype=s1.dtype)
            return torch.index_add(z0, 0, idx, s0), torch.index_add(z1, 0, idx, s1)

    idx = torch.randint(0, 16, (65536,), device=dev, dtype=torch.int64)
    s0 = torch.randn((65536, 32), device=dev, dtype=torch.float32)
    s1 = torch.randn((65536, 32), device=dev, dtype=torch.float32)

    gm = make_fx(Mod())(idx, s0, s1)
    with torch.no_grad():
        ref0, ref1 = gm(idx, s0, s1)
    gm = fmo.rewrite_fx_for_musa(gm)
    assert any(n.target is ts.sorted_zeros_index_add for n in gm.graph.nodes)
    with torch.no_grad():
        opt0, opt1 = gm(idx, s0, s1)
    assert torch.allclose(opt0, ref0, atol=5e-4, rtol=1e-4)
    assert torch.allclose(opt1, ref1, atol=5e-4, rtol=1e-4)


def test_opt_csr_index_add_src_order_structural() -> None:
    dev = _dev()

    def sezm_so2_value_bwd_stub(g, x, src, src_order, src_rowptr):
        return g

    g_fx = torch.fx.Graph()
    ei = g_fx.placeholder("edge_index")
    src_ord = g_fx.placeholder("src_order")
    src_rp = g_fx.placeholder("src_rowptr")
    x_in = g_fx.placeholder("x_in")
    ei_v = torch.empty((2, 16384), device=dev, dtype=torch.int64)
    ord_v = torch.empty((16384,), device=dev, dtype=torch.int64)
    rp_v = torch.empty((257,), device=dev, dtype=torch.int64)
    x_v = torch.empty((16384, 32), device=dev, dtype=torch.float32)
    ei.meta["val"], src_ord.meta["val"], src_rp.meta["val"], x_in.meta["val"] = ei_v, ord_v, rp_v, x_v

    sel_a = g_fx.call_function(torch.ops.aten.select.int, args=(ei, 0, 0))
    sel_a.meta["val"] = torch.empty((16384,), device=dev, dtype=torch.int64)
    bwd = g_fx.call_function(sezm_so2_value_bwd_stub, args=(x_in, x_in, sel_a, src_ord, src_rp))
    bwd.meta["val"] = x_v

    sel_b = g_fx.call_function(torch.ops.aten.select.int, args=(ei, 0, 0))
    sel_b.meta["val"] = torch.empty((16384,), device=dev, dtype=torch.int64)
    rem = g_fx.call_function(torch.ops.aten.remainder.Scalar, args=(sel_b, 256))
    rem.meta["val"] = torch.empty((16384,), device=dev, dtype=torch.int64)
    z = g_fx.call_function(torch.ops.aten.zeros.default, args=([256, 32],), kwargs={"device": dev, "dtype": torch.float32})
    z.meta["val"] = torch.empty((256, 32), device=dev, dtype=torch.float32)
    ia = g_fx.call_function(fmo.fast_index_add, args=(z, 0, rem, bwd))
    ia.meta["val"] = torch.empty((256, 32), device=dev, dtype=torch.float32)
    g_fx.output(ia)

    gm = torch.fx.GraphModule(torch.nn.Module(), g_fx)
    assert fmo._opt_csr_index_add(gm)
    gm.recompile()
    assert any(n.target is ts.csr_segment_sum for n in gm.graph.nodes)

    ei_r = torch.randint(0, 256, (2, 16384), device=dev, dtype=torch.int64)
    ord_r = torch.sort(ei_r[0], stable=True).indices
    rp_r = torch.zeros(257, device=dev, dtype=torch.int64)
    rp_r[1:] = torch.bincount(ei_r[0], minlength=256).cumsum(0)
    x_r = torch.randn((16384, 32), device=dev, dtype=torch.float32)
    with torch.no_grad():
        got = gm(ei_r, ord_r, rp_r, x_r)
        ref = torch.zeros((256, 32), device=dev, dtype=torch.float32).index_add(0, ei_r[0], x_r)
    assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4)


def test_opt_csr_index_add_with_wrap() -> None:
    dev = _dev()
    zonal_op = getattr(torch.ops.deepmd, "dpa4_zonal_scatter", None)
    if zonal_op is None or not hasattr(zonal_op, "default"):
        pytest.skip("dpa4_zonal_scatter op not registered")

    class Mod(torch.nn.Module):
        def forward(
            self,
            zonal: torch.Tensor,
            radial: torch.Tensor,
            dst: torch.Tensor,
            dst_order: torch.Tensor,
            dst_rowptr: torch.Tensor,
            node_scale: torch.Tensor,
            src: torch.Tensor,
        ):
            s_res = torch.sort(dst, stable=True)
            z = zonal_op.default(zonal, radial, dst, s_res.indices, dst_rowptr, node_scale, 256)
            wrapped = torch.where(dst < 0, dst + 256, dst)
            acc = torch.zeros((256, 32), device=src.device, dtype=src.dtype).index_add(0, wrapped, src)
            return z, acc

    n_edge = 16384
    zonal = torch.randn((n_edge, 15), device=dev, dtype=torch.float32)
    radial = torch.randn((n_edge, 3, 32), device=dev, dtype=torch.float32)
    dst = torch.randint(0, 256, (n_edge,), device=dev, dtype=torch.int64)
    dst_order = torch.sort(dst, stable=True).indices
    counts = torch.bincount(dst, minlength=256)
    dst_rowptr = torch.zeros(257, device=dev, dtype=torch.int64)
    dst_rowptr[1:] = counts.cumsum(0)
    node_scale = torch.ones((256,), device=dev, dtype=torch.float32)
    src = torch.randn((n_edge, 32), device=dev, dtype=torch.float32)

    gm = make_fx(Mod())(zonal, radial, dst, dst_order, dst_rowptr, node_scale, src)
    with torch.no_grad():
        _, ref_acc = gm(zonal, radial, dst, dst_order, dst_rowptr, node_scale, src)
    gm = fmo.rewrite_fx_for_musa(gm)
    assert any(n.target is ts.csr_segment_sum for n in gm.graph.nodes)
    with torch.no_grad():
        _, opt_acc = gm(zonal, radial, dst, dst_order, dst_rowptr, node_scale, src)
    assert torch.allclose(opt_acc, ref_acc, atol=1e-4, rtol=1e-4)


def test_triton_2d_fuse_rule_a_b_c_d_e() -> None:
    dev = _dev()

    # Rule A & B: noop clone + strided contiguous->_to_copy feeding triton_add
    class ModAB(torch.nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor):
            xa = x.clone()
            xb = xa.transpose(1, 2).contiguous()
            return xb + y

    x_ab = torch.randn((4, 16, 32), device=dev, dtype=torch.float32)
    y_ab = torch.randn((4, 32, 16), device=dev, dtype=torch.float32)
    gm_ab = fmo.rewrite_fx_for_musa(make_fx(ModAB())(x_ab, y_ab))
    ref_ab = gm_ab(x_ab, y_ab)
    gm_ab, st_ab = t2d.apply_triton_2d_fusion(gm_ab)
    assert st_ab["noop_copy"] >= 2 and torch.equal(ref_ab, gm_ab(x_ab, y_ab))

    # Rule C: size-1 sum elimination
    class ModC(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            return x.sum(dim=3, keepdim=False), x.sum(dim=(2, 3), keepdim=True)

    x_c = torch.randn((16, 8, 1, 1, 32), device=dev, dtype=torch.float32)
    gm_c = make_fx(ModC())(x_c)
    ref_c0, ref_c1 = gm_c(x_c)
    gm_c, st_c = t2d.apply_triton_2d_fusion(gm_c)
    opt_c0, opt_c1 = gm_c(x_c)
    assert st_c["size1_sum"] == 2 and torch.equal(ref_c0, opt_c0) and torch.equal(ref_c1, opt_c1)

    # Rule D: mul + sum(dim=(1, -1)) on (N, H, 1, 1, D)
    class ModD(torch.nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor):
            return (a * b).sum(dim=(1, 4), keepdim=True)

    a_d = torch.randn((256, 16, 1, 1, 64), device=dev, dtype=torch.float32)
    b_d = torch.randn_like(a_d)
    gm_d = fmo.rewrite_fx_for_musa(make_fx(ModD())(a_d, b_d))
    ref_d = gm_d(a_d, b_d)
    gm_d, st_d = t2d.apply_triton_2d_fusion(gm_d)
    assert st_d["mul_sum_hd"] == 1
    assert torch.allclose(gm_d(a_d, b_d), ref_d, atol=1e-4, rtol=1e-5)

    # Rule E: select_backward + add & slice_backward + add
    other = torch.randn((4096, 3, 32), device=dev, dtype=torch.float32)
    src_sel = torch.randn((4096, 32), device=dev, dtype=torch.float32)
    ref_sel = other.clone()
    ref_sel[:, 1, :] += src_sel
    out_sel = t2d.fused_sel_slice_bwd_add(other, src_sel, 4096, 3, 32, True, 1, 2, (4096, 3, 32))
    assert torch.equal(out_sel, ref_sel)

    src_sl = torch.randn((4096, 2, 32), device=dev, dtype=torch.float32)
    ref_sl = other.clone()
    ref_sl[:, 0:2, :] += src_sl
    out_sl = t2d.fused_sel_slice_bwd_add(other, src_sl, 4096, 3, 32, False, 0, 2, (4096, 3, 32))
    assert torch.equal(out_sl, ref_sl)

    # Rule E with strided other + view unwrap via FX pass
    base_o = torch.randn((16, 1944, 1, 32), device=dev, dtype=torch.float32)
    strided_o = base_o.transpose(0, 1)
    src_st = torch.randn((1944, 1, 32), device=dev, dtype=torch.float32)
    class ModRuleEStrided(torch.nn.Module):
        def forward(self, o: torch.Tensor, s: torch.Tensor):
            sb = torch.ops.aten.select_backward(s, (1944, 16, 1, 32), 1, 0)
            return o + sb
    gm_re = fmo.rewrite_fx_for_musa(make_fx(ModRuleEStrided())(strided_o, src_st))
    ref_re = gm_re(strided_o, src_st)
    gm_re, st_re = t2d.apply_triton_2d_fusion(gm_re)
    assert st_re["sb_add"] == 1 and torch.equal(gm_re(strided_o, src_st), ref_re)


def test_triton_2d_fuse_cat2_small_mul_sum_mid_sum_nhd() -> None:
    dev = _dev()

    # cat2_lastdim & mul_cat2_lastdim
    big = torch.randn((32, 1944, 1, 3, 192), device=dev, dtype=torch.float32)
    s0, s1 = big[..., :96], big[..., 96:]
    assert torch.equal(t2d.triton_cat2_lastdim(s0, s1, (32, 1944, 1, 3, 192)), torch.cat([s0, s1], dim=-1))
    m0 = torch.randn_like(s0)
    assert torch.equal(
        t2d.triton_mul_cat2_lastdim(m0, s0, s1, (32, 1944, 1, 3, 192), True),
        torch.cat([m0 * s0, s1], dim=-1),
    )

    # small_mul_sum (D=3, 4)
    class ModSmallSum(torch.nn.Module):
        def forward(self, a3: torch.Tensor, b3: torch.Tensor, a4: torch.Tensor, b4: torch.Tensor):
            return (a3 * b3).sum(dim=-1, keepdim=True), (a4 * b4).sum(dim=-1, keepdim=True)

    a3 = torch.randn((16384, 3), device=dev, dtype=torch.float32)
    b3 = torch.randn_like(a3)
    a4 = torch.randn((16384, 4), device=dev, dtype=torch.float32)
    b4 = torch.randn_like(a4)
    gm_ss = fmo.rewrite_fx_for_musa(make_fx(ModSmallSum())(a3, b3, a4, b4))
    ref_s0, ref_s1 = gm_ss(a3, b3, a4, b4)
    gm_ss, st_ss = t2d.apply_triton_2d_fusion(gm_ss)
    opt_s0, opt_s1 = gm_ss(a3, b3, a4, b4)
    assert st_ss["small_mul_sum"] == 2
    assert torch.allclose(opt_s0, ref_s0, atol=1e-5, rtol=1e-5)
    assert torch.allclose(opt_s1, ref_s1, atol=1e-5, rtol=1e-5)

    # mid_sum + nhd_mixed
    class ModMidNhd(torch.nn.Module):
        def forward(self, x: torch.Tensor, w: torch.Tensor):
            m = (x * w).sum(dim=1, keepdim=True)
            return m + 1.0

    x_m = torch.randn((256, 16, 32), device=dev, dtype=torch.float32)
    w_m = torch.randn((256, 16, 32), device=dev, dtype=torch.float32)
    gm_m = fmo.rewrite_fx_for_musa(make_fx(ModMidNhd())(x_m, w_m))
    ref_m = gm_m(x_m, w_m)
    gm_m, st_m = t2d.apply_triton_2d_fusion(gm_m)
    assert st_m["mid_sum"] == 1
    assert torch.allclose(gm_m(x_m, w_m), ref_m, atol=1e-4, rtol=1e-5)

    class ModNhd(torch.nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor):
            return (a + b) * c

    a_n = torch.randn((256, 16, 32), device=dev, dtype=torch.float32)
    b_n = torch.randn((256, 1, 32), device=dev, dtype=torch.float32)
    c_n = torch.randn((1, 16, 32), device=dev, dtype=torch.float32)
    gm_n = fmo.rewrite_fx_for_musa(make_fx(ModNhd())(a_n, b_n, c_n))
    ref_n = gm_n(a_n, b_n, c_n)
    gm_n, st_n = t2d.apply_triton_2d_fusion(gm_n)
    assert st_n["nhd_kernels"] >= 1
    assert torch.allclose(gm_n(a_n, b_n, c_n), ref_n, atol=1e-5, rtol=1e-5)

    # multi-dim mid_sum ((N, H1, 1, H2, D) with dims=[1, 3] and D > 128)
    class ModMid5D(torch.nn.Module):
        def forward(self, x: torch.Tensor, w: torch.Tensor):
            return x.sum(dim=(1, 3)), (x * w).sum(dim=(1, 3))

    x_5d = torch.randn((256, 16, 1, 3, 192), device=dev, dtype=torch.float32)
    w_5d = torch.randn((1, 16, 1, 3, 1), device=dev, dtype=torch.float32)
    gm_5d = fmo.rewrite_fx_for_musa(make_fx(ModMid5D())(x_5d, w_5d))
    ref_5d0, ref_5d1 = gm_5d(x_5d, w_5d)
    gm_5d, st_5d = t2d.apply_triton_2d_fusion(gm_5d)
    opt_5d0, opt_5d1 = gm_5d(x_5d, w_5d)
    assert st_5d["mid_sum"] == 2
    assert torch.allclose(opt_5d0, ref_5d0, atol=1e-4, rtol=1e-4)
    assert torch.allclose(opt_5d1, ref_5d1, atol=1e-4, rtol=1e-4)

    # horizontal sibling merge in 1D elemwise pass
    class ModSib1D(torch.nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor):
            return a * b, a * c

    a_s = torch.randn((16384, 8), device=dev, dtype=torch.float32)
    b_s = torch.randn_like(a_s)
    c_s = torch.randn_like(a_s)
    gm_sb = fmo.rewrite_fx_for_musa(make_fx(ModSib1D())(a_s, b_s, c_s))
    ref_sb0, ref_sb1 = gm_sb(a_s, b_s, c_s)
    gm_sb, st_sb = t2d.apply_triton_2d_fusion(gm_sb)
    opt_sb0, opt_sb1 = gm_sb(a_s, b_s, c_s)
    assert st_sb["elem_1d_kernels"] == 1
    assert torch.allclose(opt_sb0, ref_sb0, atol=1e-5, rtol=1e-5)
    assert torch.allclose(opt_sb1, ref_sb1, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("D", [8, 16])
def test_sharded_index_add_uniform_cta(D):
    from deepmd_musa_ext.triton_scatter import sharded_index_add

    dev = torch.device("musa:0")
    torch.manual_seed(0)
    M, E = 119, 32768
    base = torch.randn((M, D), device=dev, dtype=torch.float32)
    src = torch.randn((E, D), device=dev, dtype=torch.float32)
    idx = torch.cat([
        torch.randint(0, M - 1, (24000,), device=dev, dtype=torch.int64),
        torch.full((E - 24000,), M - 1, device=dev, dtype=torch.int64),
    ])
    ref = torch.index_add(base, 0, idx, src)
    out = sharded_index_add(base, 0, idx, src, shards=64)
    assert torch.allclose(out, ref, atol=1e-3, rtol=1e-3)


def test_elide_clone_before_pw_cat():
    dev = torch.device("musa:0")
    torch.manual_seed(0)

    class ModPwCatClone(torch.nn.Module):
        def forward(self, x: torch.Tensor, b0: torch.Tensor, a1: torch.Tensor, b1: torch.Tensor):
            s = x[..., :64].clone().reshape(128, 8, 1, 192)
            return torch.cat([s * b0, a1 + b1], dim=-1)

    x = torch.randn((128, 8, 1, 3, 128), device=dev, dtype=torch.float32)
    b0 = torch.randn((128, 8, 1, 192), device=dev, dtype=torch.float32)
    a1 = torch.randn_like(b0)
    b1 = torch.randn_like(b0)
    gm = fmo.rewrite_fx_for_musa(make_fx(ModPwCatClone())(x, b0, a1, b1))
    ref = gm(x, b0, a1, b1)
    gm, st = t2d.apply_triton_2d_fusion(gm)
    assert st["pw_cat"] == 1
    assert not any(n.op == "call_function" and "clone" in str(n.target) for n in gm.graph.nodes)
    assert torch.allclose(gm(x, b0, a1, b1), ref, atol=1e-5, rtol=1e-5)


def test_fuse_cat2_mid_pw():
    dev = torch.device("musa:0")
    torch.manual_seed(0)

    class ModCatMidPw(torch.nn.Module):
        def forward(self, p0: torch.Tensor, p1: torch.Tensor, other: torch.Tensor):
            return torch.cat([p0, p1], dim=2) + other

    p0 = torch.randn((1, 4096, 1, 16), device=dev, dtype=torch.float32)
    p1 = torch.randn((1, 4096, 6, 16), device=dev, dtype=torch.float32)
    other = torch.randn((1, 4096, 7, 16), device=dev, dtype=torch.float32)
    gm = fmo.rewrite_fx_for_musa(make_fx(ModCatMidPw())(p0, p1, other))
    ref = gm(p0, p1, other)
    gm, st = t2d.apply_triton_2d_fusion(gm)
    assert st["cat2_mid_pw"] == 1
    assert torch.allclose(gm(p0, p1, other), ref, atol=1e-5, rtol=1e-5)


def test_triton_2d_fuse_where_bool_guard_musa() -> None:
    dev = _dev()

    def make_where(dtype: torch.dtype) -> torch.fx.GraphModule:
        g = torch.fx.Graph()
        cond, x, y = (g.placeholder(n) for n in ("cond", "x", "y"))
        cond.meta["val"] = torch.empty((4096,), device=dev, dtype=dtype)
        x.meta["val"] = torch.empty((4096,), device=dev, dtype=torch.float32)
        y.meta["val"] = torch.empty((4096,), device=dev, dtype=torch.float32)
        out = g.call_function(torch.ops.aten.where.self, args=(cond, x, y))
        out.meta["val"] = torch.empty((4096,), device=dev, dtype=torch.float32)
        g.output(out)
        return torch.fx.GraphModule(torch.nn.Module(), g)

    good = make_where(torch.bool)
    bad_i64 = make_where(torch.int64)
    bad_f32 = make_where(torch.float32)
    assert t2d._fuse_1d_elemwise_pass(good, min_numel=1, min_ops=1)[0] == 1
    assert t2d._fuse_1d_elemwise_pass(bad_i64, min_numel=1, min_ops=1)[0] == 0
    assert t2d._fuse_1d_elemwise_pass(bad_f32, min_numel=1, min_ops=1)[0] == 0

    cpu_gm = make_fx(lambda x, y: x + y)(torch.randn(4, 8), torch.randn(4, 8))
    before = str(cpu_gm.graph)
    got, stats = t2d.apply_triton_2d_fusion(cpu_gm, min_numel=1)
    assert got is cpu_gm and str(cpu_gm.graph) == before and not any(stats.values())

