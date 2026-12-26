"""CPU-side regression checks for Route 2 dispatch and compatibility logic."""
from __future__ import annotations

import importlib
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch


def _ensure_triton_stub():
    if "triton" in sys.modules or importlib.util.find_spec("triton") is not None:
        return
    triton = ModuleType("triton")
    triton.jit = lambda fn=None, **kwargs: (lambda f: f) if fn is None else fn
    triton.cdiv = lambda x, y: (x + y - 1) // y
    tl = ModuleType("triton.language")
    tl.constexpr = object()
    triton.language = tl
    sys.modules["triton"] = triton
    sys.modules["triton.language"] = tl


def test_triton_2d_fusion_leaves_cpu_fx_graph_unchanged():
    _ensure_triton_stub()
    import deepmd_musa_ext.triton_2d_fuse as t2d
    from torch.fx.experimental.proxy_tensor import make_fx

    gm = make_fx(lambda x, y: (x * y).sum(-1))(torch.randn(4, 32), torch.randn(4, 32))
    before = str(gm.graph)
    got, counts = t2d.apply_triton_2d_fusion(gm, min_numel=1)
    assert got is gm and str(gm.graph) == before
    assert not any(counts.values())


def test_triton_2d_fuse_rejects_non_bool_where_condition():
    _ensure_triton_stub()
    import deepmd_musa_ext.triton_2d_fuse as t2d

    def graph(cond_dtype):
        g = torch.fx.Graph()
        cond, x, y = (g.placeholder(n) for n in ("cond", "x", "y"))
        cond.meta["val"] = torch.empty((1024,), dtype=cond_dtype, device="meta")
        x.meta["val"] = torch.empty((1024,), dtype=torch.float32, device="meta")
        y.meta["val"] = torch.empty((1024,), dtype=torch.float32, device="meta")
        out = g.call_function(torch.ops.aten.where.self, args=(cond, x, y))
        out.meta["val"] = torch.empty((1024,), dtype=torch.float32, device="meta")
        g.output(out)
        return torch.fx.GraphModule(torch.nn.Module(), g)

    bad, good = graph(torch.int64), graph(torch.bool)
    assert t2d._fuse_1d_elemwise_pass(bad, min_numel=1)[0] == 0
    assert t2d._fuse_1d_elemwise_pass(good, min_numel=1, min_ops=1)[0] == 1


def test_fx_musa_opt_csr_and_sorted_index_add_skip_cpu():
    from deepmd_musa_ext import fx_musa_opt as fmo

    g = torch.fx.Graph()
    idx, src, rp = (g.placeholder(n) for n in ("idx", "src", "rowptr"))
    idx.meta["val"] = torch.empty((65536,), dtype=torch.int64)
    src.meta["val"] = torch.empty((65536, 8), dtype=torch.float32)
    rp.meta["val"] = torch.empty((4097,), dtype=torch.int64)
    z = g.call_function(torch.ops.aten.zeros.default, args=([4096, 8],), kwargs={"dtype": torch.float32})
    z.meta["val"] = torch.empty((4096, 8), dtype=torch.float32)
    ia = g.call_function(fmo.fast_index_add, args=(z, 0, idx, src))
    ia.meta["val"] = torch.empty((4096, 8), dtype=torch.float32)
    g.output(ia)
    gm = torch.fx.GraphModule(torch.nn.Module(), g)
    before = str(gm.graph)
    assert not fmo._opt_csr_index_add(gm)
    assert not fmo._opt_sorted_index_add(gm)
    assert str(gm.graph) == before


def test_so2_bwd_pair_key_keeps_higher_order_nodes_distinct():
    from deepmd_musa_ext.fx_musa_opt import _so2_bwd_pair_key

    a, b, c = object(), object(), object()
    args = [None] * 28
    args[0] = a
    args[14], args[15], args[16], args[17], args[18], args[19], args[20] = a, b, c, a, b, c, a
    key0 = _so2_bwd_pair_key(tuple(args))
    args[15] = c
    assert _so2_bwd_pair_key(tuple(args)) != key0


def test_triton_2d_temp_module_cleanup(tmp_path):
    _ensure_triton_stub()
    import deepmd_musa_ext.triton_2d_fuse as t2d

    p = tmp_path / "triton_test_fuse_x.py"
    p.write_text("VALUE = 1\n")
    t2d._TEMP_MODULES.add(str(p))
    t2d._cleanup_temp_modules()
    assert not p.exists() and str(p) not in t2d._TEMP_MODULES


def test_triton_wigner_reset_clears_exp_cache():
    from deepmd_musa_ext.sezm import triton_wigner

    triton_wigner._EXP_CACHE[((), "cpu", 0)] = torch.ones(1)
    triton_wigner.reset_for_tests()
    assert not triton_wigner._EXP_CACHE


def test_musa_compat_numpy_normalize_guard():
    from deepmd_musa_ext import plugin

    compat = ModuleType("musa_compat")
    compat.normalize_coord = lambda coord, cell=None: coord.device.type
    region = ModuleType("deepmd.dpmodel.utils.region")
    region.normalize_coord = lambda coord, cell=None: ("numpy-orig", coord.shape)
    region.phys2inter = lambda coord, cell: coord
    region.inter2phys = lambda icoord, cell: icoord
    compat.install_geometry_remainder = lambda: setattr(region, "normalize_coord", compat.normalize_coord)
    with patch.dict(
        sys.modules,
        {
            "musa_compat": compat,
            "deepmd": ModuleType("deepmd"),
            "deepmd.dpmodel": ModuleType("deepmd.dpmodel"),
            "deepmd.dpmodel.utils": ModuleType("deepmd.dpmodel.utils"),
            "deepmd.dpmodel.utils.region": region,
            "deepmd.dpmodel.utils.nlist": ModuleType("deepmd.dpmodel.utils.nlist"),
        },
    ):
        receipt = {"hooks": []}
        plugin._install_musa_compat(receipt)
        arr = np.zeros((2, 3))
        assert compat.normalize_coord(arr) == ("numpy-orig", (2, 3))
        assert region.normalize_coord(arr) == ("numpy-orig", (2, 3))
        assert region.normalize_coord(torch.zeros((2, 3))) == "cpu"


def test_gemm_dispatch_is_n1_only_and_cpu_fallback():
    _ensure_triton_stub()
    mod = importlib.import_module("deepmd_musa_ext.triton_gemm")
    tensor = SimpleNamespace(device=SimpleNamespace(type="cpu"), dtype=torch.float32, ndim=2, shape=(64, 64))
    assert mod.should_splitk_mm(tensor, tensor) is False
    assert mod.should_splitk_mm(SimpleNamespace(**{**tensor.__dict__, "device": SimpleNamespace(type="musa"), "shape": (64, 4096)}), SimpleNamespace(device=SimpleNamespace(type="musa"), dtype=torch.float32, ndim=2, shape=(4096, 1)))


def test_index_add_invalid_indices_still_raise_eager_cpu():
    from deepmd_musa_ext.fx_musa_opt import fast_index_add

    with pytest.raises(IndexError):
        fast_index_add(torch.zeros(2), 0, torch.tensor([2]), torch.ones(1))


def test_triton_mixing_split_fwd_bwd_autograd_parity_cpu():
    _ensure_triton_stub()
    from deepmd_musa_ext.sezm import triton_mixing_split as tms

    class _Launcher:
        def __init__(self, fn):
            self.fn = fn

        def __getitem__(self, grid):
            return self.fn

    def kernel_math(name):
        def run(*a, **kw):
            L, CF = kw.get("L", 2), kw["CF"]
            m0, m1, rw = (L + 1) * CF, 2 * L * CF, (3 * L + 1) * CF
            if name == "fwd":
                z0, z1, q, u0, u1 = a[:5]
                u0[:, :CF] += z0[:, :CF] * torch.sigmoid(z0[:, :CF].float()).to(u0.dtype)
                for i in range(L):
                    s = torch.sigmoid(q[:, i*CF:(i+1)*CF].float()).to(u0.dtype)
                    for dst, z, u, start in ((u0,z0,u0,(i+1)*CF),(u1,z1,u1,i*CF),(u1,z1,u1,(L+i)*CF)):
                        dst[:, start:start+CF] += z[:, start:start+CF] * s
            elif name == "final":
                u0,u1,z0,z1,out=a[:5]
                out[:, :m0] = u0.float()+z0.float(); out[:, m0:] = u1.float()+z1.float()
            elif name == "split":
                src,o0,o1=a[:3]; o0.copy_(src[:,:m0].to(o0.dtype)); o1.copy_(src[:,m0:].to(o1.dtype))
            elif name == "gbwd":
                g0,g1,z0,z1,q,un0,un1=a[:7]
                gu0_up,gu1_up,gz0_up,gz1_up=a[7:11]
                go0,go1=a[11:13]; gz0,gz1,gl,up0,up1=a[13:18]
                g0s=g0[:,:CF].float()+(gu0_up[:,:CF].float() if kw.get("HAS_GU") else 0.0)
                if kw.get("HAS_GU"):
                    go0[:,:CF].copy_(g0s.to(go0.dtype))
                s0=torch.sigmoid(z0[:,:CF].float()); gz0[:,:CF].copy_((g0s*s0*(1+z0[:,:CF].float()*(1-s0))+(gz0_up[:,:CF].float() if kw.get("HAS_GZ") else 0.0)).to(gz0.dtype))
                up0[:,:CF].copy_((un0[:,:CF].float()-z0[:,:CF].float()*s0).to(up0.dtype))
                for i in range(L):
                    s=torch.sigmoid(q[:,i*CF:(i+1)*CF].float())
                    g0_v=g0.float()+(gu0_up.float() if kw.get("HAS_GU") else 0.0); g1_n=g1.float()+(gu1_up.float() if kw.get("HAS_GU") else 0.0); g1_p=g1.float()+(gu1_up.float() if kw.get("HAS_GU") else 0.0)
                    for gv,z,u,off,dest,udest,zup in ((g0_v,z0,un0,(i+1)*CF,gz0,up0,gz0_up),(g1_n,z1,un1,i*CF,gz1,up1,gz1_up),(g1_p,z1,un1,(L+i)*CF,gz1,up1,gz1_up)):
                        zv=z[:,off:off+CF].float(); dest[:,off:off+CF].copy_((gv[:,off:off+CF]*s+(zup[:,off:off+CF].float() if kw.get("HAS_GZ") else 0.0)).to(dest.dtype)); udest[:,off:off+CF].copy_((u[:,off:off+CF].float()-zv*s).to(udest.dtype))
                    if kw.get("HAS_GU"):
                        go0[:,(i+1)*CF:(i+2)*CF].copy_(g0_v[:,(i+1)*CF:(i+2)*CF])
                        go1[:,i*CF:(i+1)*CF].copy_(g1_n[:,i*CF:(i+1)*CF])
                        go1[:,(L+i)*CF:(L+i+1)*CF].copy_(g1_p[:,(L+i)*CF:(L+i+1)*CF])
                    z0_v=z0[:,(i+1)*CF:(i+2)*CF].float(); z1_n=z1[:,i*CF:(i+1)*CF].float(); z1_p=z1[:,(L+i)*CF:(L+i+1)*CF].float()
                    gl[:,i*CF:(i+1)*CF].copy_((g0_v[:,(i+1)*CF:(i+2)*CF]*z0_v + g1_n[:,i*CF:(i+1)*CF]*z1_n + g1_p[:,(L+i)*CF:(L+i+1)*CF]*z1_p)*s*(1-s))
            elif name == "addcf":
                dst,src=a[:2]; dst[:,:CF].add_(src)
            elif name == "add":
                g0,g1,x0,x1,o0,o1=a[:6]; o0.copy_((g0.float()+x0.float()).to(o0.dtype)); o1.copy_((g1.float()+x1.float()).to(o1.dtype))
        return run

    names=("_gate_fwd_split_k","_final_split_f32_k","_split_f32_to_bf16_k","_gate_bwd_split_k","_add_split_k","_add_cf_k")
    fns=("fwd","final","split","gbwd","add","addcf")
    patches=[patch.object(tms,n,_Launcher(kernel_math(f))) for n,f in zip(names,fns)]
    for p in patches: p.start()
    try:
        L,CF,G,FE=2,32,2,8; m0,m1=(L+1)*CF,2*L*CF; rw=(3*L+1)*CF
        torch.manual_seed(0)
        rand=lambda shape: (torch.randn(shape)*.2).to(torch.bfloat16)
        u0,u1=rand((FE,m0)),rand((FE,m1)); w0,w1=rand((G+1,m0,m0)),rand((G+1,m1,m1)); gw=rand((G,CF,L*CF)); gout=torch.randn(FE,rw)
        z0,z1=torch.empty((G,FE,m0),dtype=torch.bfloat16),torch.empty((G,FE,m1),dtype=torch.bfloat16)
        out=torch.empty((FE,rw)); u0_fin,u1_fin=u0.clone(),u1.clone(); tms.mixing_fwd_bf16_split(u0_fin,u1_fin,w0,w1,gw,None,out,z0,z1,L,CF,G)
        # Reference uses the same staged BF16 inputs and float32 autograd math.
        a0=u0.float().requires_grad_(); a1=u1.float().requires_grad_()
        b0=w0.float().requires_grad_(); b1=w1.float().requires_grad_(); bg=gw.float().requires_grad_()
        v0,v1=a0,a1
        for g in range(G):
            z00=v0@b0[g]; z11=v1@b1[g]
            q=z00[:,:CF]@bg[g]
            s=torch.sigmoid(q)
            v0=torch.cat((v0[:,:CF]+z00[:,:CF]*torch.sigmoid(z00[:,:CF]), v0[:,CF:]+z00[:,CF:]*s),1)
            v1=torch.cat((v1[:,:L*CF]+z11[:,:L*CF]*s, v1[:,L*CF:]+z11[:,L*CF:]*s),1)
        ref=torch.cat((v0 + v0 @ b0[G], v1 + v1 @ b1[G]), 1)
        rg=torch.autograd.grad(ref,(a0,a1,b0,b1,bg),gout)
        got=[torch.empty_like(u0),torch.empty_like(u1),torch.empty_like(w0),torch.empty_like(w1),torch.empty_like(gw)]
        gl_fwd=torch.empty((G,FE,L*CF),dtype=torch.bfloat16)
        tms.mixing_bwd_h_bf16_split(gout,u0_fin,u1_fin,w0,w1,None,gw,z0,z1,got[0],got[1],None,got[2],got[3],got[4],torch.empty((G,FE,m0),dtype=torch.bfloat16),torch.empty((G,FE,m1),dtype=torch.bfloat16),torch.empty((G,FE,m0),dtype=torch.bfloat16),torch.empty((G,FE,m1),dtype=torch.bfloat16),None,L,CF,G,True,True,gl_out=gl_fwd)
        assert torch.allclose(out,ref.detach(),atol=.05,rtol=.05)
        for x,y in zip(got,rg): assert torch.allclose(x.float(),y,atol=.05,rtol=.05)
    finally:
        for p in patches: p.stop()


def test_scatter_bounds_check_skips_item_during_simulated_capture():
    _ensure_triton_stub()
    mod = importlib.import_module("deepmd_musa_ext.triton_scatter")
    with patch.object(torch, "musa", SimpleNamespace(is_current_stream_capturing=lambda: True), create=True), \
         patch.object(torch.Tensor, "item", side_effect=AssertionError("host sync")):
        assert mod._indices_in_bounds(torch.tensor([-1, 7]), 3)
    with patch.object(torch, "musa", SimpleNamespace(is_current_stream_capturing=lambda: False), create=True):
        assert not mod._indices_in_bounds(torch.tensor([-1]), 3)


@pytest.mark.parametrize("route", ["small", "sharded"])
def test_fast_index_add_capture_skips_item_and_keeps_triton_routes(route):
    _ensure_triton_stub()
    from deepmd_musa_ext import triton_scatter
    from deepmd_musa_ext.fx_musa_opt import fast_index_add

    class FakeMusaTensor:
        device = SimpleNamespace(type="musa")
        dtype = torch.float32
        ndim = 2

        def __init__(self, rows, elements):
            self.shape = (rows, 1)
            self._elements = elements

        def numel(self):
            return self._elements

        def is_contiguous(self):
            return True

    if route == "small":
        tensor = FakeMusaTensor(2, 2)
        index = torch.tensor([0, 1])
        src = torch.ones((2, 1))
        selected = triton_scatter.small_me_index_add
    else:
        tensor = FakeMusaTensor(4, 4)
        index = torch.zeros(16384, dtype=torch.long)
        src = torch.ones(16384)
        selected = triton_scatter.sharded_index_add

    result = object()
    with patch.object(torch, "musa", SimpleNamespace(is_current_stream_capturing=lambda: True), create=True), \
         patch.object(torch, "is_tensor", side_effect=lambda value: value is tensor or isinstance(value, torch.Tensor)), \
         patch.object(torch.Tensor, "item", side_effect=AssertionError("host sync")), \
         patch.object(triton_scatter, "small_me_index_add", return_value=result) as small, \
         patch.object(triton_scatter, "sharded_index_add", return_value=result) as sharded:
        assert fast_index_add(tensor, 0, index, src) is result

    (small if route == "small" else sharded).assert_called_once()
    (sharded if route == "small" else small).assert_not_called()


def test_bf16_policy_rejects_highest_and_disabled_autocast():
    import deepmd_musa_ext.sezm.so2_value as so2

    with patch.object(so2._abi, "use_native_bf16", return_value=True), patch.object(torch, "get_float32_matmul_precision", return_value="highest"):
        assert not so2._bf16_policy_enabled()


def test_so2_kept_state_requires_nonempty_tensors():
    import deepmd_musa_ext.sezm.so2_value as so2

    empty = torch.empty(0)
    valid = torch.ones(1)
    assert not so2._has_state(valid, valid, valid, empty)
    assert not so2._has_state(valid, None, valid, valid)
    assert so2._has_state(valid, valid, valid, valid)


def test_so2_fp32_kernel_inputs_accept_bf16_and_keep_grad_dtype():
    import deepmd_musa_ext.sezm.so2_value as so2

    value = torch.ones((2,), dtype=torch.bfloat16)
    prepared = so2._fp32_contiguous(value)
    assert prepared.dtype == torch.float32
    assert prepared.is_contiguous()
    assert value.dtype == torch.bfloat16
    with patch.object(torch, "is_autocast_enabled", return_value=True):
        with patch.object(so2._abi, "use_native_bf16", return_value=True), patch.object(torch, "get_float32_matmul_precision", return_value="highest"):
            assert not so2._bf16_policy_enabled()
    with patch.object(so2._abi, "use_native_bf16", return_value=True), patch.object(torch, "get_float32_matmul_precision", return_value="high"), patch.object(torch, "is_autocast_enabled", return_value=False):
        assert not so2._bf16_policy_enabled()


def test_so2_bfloat16_and_empty_kept_state_end_to_end():
    import deepmd_musa_ext.sezm.so2_value as so2

    seen = {name: [] for name in (
        "rm_fwd_f32", "rm_bwd_f32", "rm_fwd_pair_f32", "rm_bwd2_f32", "rm_segment_sum_f32",
        "competition_fwd_f32_launch", "competition_bwd_f32_launch",
        "competition_bwd2_f32_launch", "mixing_fwd_f32", "mixing_bwd_h_f32",
        "mixing_bwd2_f32",
    )}
    def ok(name):
        def call(*args):
            seen[name].append(args)
            return 0
        return call

    libs = {
        "rm": SimpleNamespace(**{n: ok(n) for n in ("rm_fwd_f32", "rm_bwd_f32", "rm_fwd_pair_f32", "rm_bwd2_f32", "rm_segment_sum_f32")}),
        "comp": SimpleNamespace(**{n: ok(n) for n in ("competition_fwd_f32_launch", "competition_bwd_f32_launch", "competition_bwd2_f32_launch")}),
        "mix": SimpleNamespace(**{n: ok(n) for n in ("mixing_fwd_f32", "mixing_bwd_h_f32", "mixing_bwd2_f32")}),
    }
    # Small nonzero dimensions exercise all FP32 ABI branches without Triton.
    bf = lambda shape: torch.randn(shape, dtype=torch.bfloat16)
    x, runs, kc, cb = bf((2, 4, 2)), bf((1, 1)), bf((1, 1)), bf((1, 2))
    w_fc, bias, scale = bf((2, 2)), bf((2,)), bf((2,))
    w0, w1, gw = bf((2, 2, 2)), bf((2, 2, 2)), bf((1, 2, 2))
    src = torch.tensor([[0, 1]], dtype=torch.int64)
    order, rowptr = torch.tensor([0]), torch.tensor([0, 1, 1])
    args = (x, src, runs, kc, cb, w_fc, bias, scale, w0, w1, gw, 1, 1, 1)
    with patch.object(so2, "_HAS_TRITON", False), \
         patch.object(so2._abi, "libs", return_value=libs), \
         patch.object(so2._abi, "get_ws", return_value=(0, 0)), \
         patch.object(so2._abi, "stream", return_value=0), \
         patch.object(so2._abi, "use_native_bf16", return_value=False):
        for apply_alpha in (False, True):
            out, z, uf, alpha = so2.sezm_so2_value_fwd(
                *args, apply_alpha, 1.0, 0.0, 1e-6)
            bwd = so2.sezm_so2_value_bwd(
                bf((1, 1, 2)), x, src, order, rowptr, runs, kc, cb,
                w_fc, bias, scale, w0, w1, gw, out, z, uf, alpha,
                None, None, None, 1, 1, 1, apply_alpha, 1.0, 0.0, 1e-6,
                True, True)
            for grad, inp in zip((bwd[0], bwd[1], bwd[2], bwd[3], bwd[4], bwd[5], bwd[6], bwd[7], bwd[8]),
                                 (x, runs, kc, cb, w_fc, bias, w0, w1, gw)):
                assert grad.dtype == inp.dtype
            if apply_alpha:
                assert bwd[14].dtype == scale.dtype
            empty = torch.empty((0,), dtype=torch.float32)
            before = len(seen["rm_bwd2_f32"])
            bwd2 = so2.sezm_so2_value_bwd2(
                bf((2, 4, 2)), bf((1, 1)), bf((1, 1)), bf((1, 1, 2)),
                x, src, order, rowptr, runs, kc, cb, w_fc, bias, scale,
                w0, w1, gw, out, z, uf, alpha,
                empty, bwd[10], bwd[11], bwd[12], empty,
                1, 1, 1, apply_alpha, 1.0, 0.0, 1e-6)
            assert len(seen["rm_bwd2_f32"]) > before
            # rm_bwd2's first pointer is grad_u0; recompute must replace empty kept state.
            assert seen["rm_bwd2_f32"][-1][2] != empty.data_ptr()
            for i in (0, 1, 2, 3, 4, 5, 6, 8, 9, 10):
                assert bwd2[i].dtype == torch.bfloat16
            if apply_alpha:
                assert bwd2[7].dtype == scale.dtype
        bf16_ptrs = {t.data_ptr() for t in (x, runs, kc, cb, w_fc, bias, scale, w0, w1, gw)}
        for name, calls in seen.items():
            if name != "rm_segment_sum_f32":
                assert calls, f"mocked {name} path was not exercised"
            for call in calls:
                assert not (bf16_ptrs & {v for v in call if isinstance(v, int)}), name
