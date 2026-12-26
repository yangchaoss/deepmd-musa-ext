# SPDX-License-Identifier: LGPL-3.0-or-later
"""Rewrite make_fx GraphModule aten ops to MUSA-safe Triton implementations."""
from __future__ import annotations

import torch

from torch.utils._python_dispatch import TorchDispatchMode

from .triton_gemm import should_splitk_mm, triton_bmm, triton_mm, triton_splitk_mm
from .triton_pointwise import (
    _OP_ADD,
    _OP_DIV,
    _OP_MUL,
    _OP_SUB,
    _is_scalar,
    _launch_binop,
    _launch_scalar_binop,
    _should_use_triton,
    triton_add,
    triton_div,
    triton_mul,
    triton_sub,
)
from .triton_scatter import (
    musa_stream_capturing,
    sh_deg_sum_l3,
    sorted_zeros_index_add,
    triton_index_put_acc,
    triton_index_select,
    triton_scatter_reduce_two,
)


_SH_DEG_L3_IDX = [0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2]


def _sh_deg_sum_l3_add(tensor: torch.Tensor, dim: int, index: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
    return tensor + sh_deg_sum_l3(source)


def _eval_const_node(gm: torch.fx.GraphModule, node: torch.fx.Node, depth: int = 0) -> torch.Tensor | None:
    if depth > 8 or not isinstance(node, torch.fx.Node):
        return None
    if node.op == "get_attr":
        v = getattr(gm, str(node.target), None)
        return v if torch.is_tensor(v) else None
    if node.op == "call_function" and not node.kwargs:
        args = []
        for a in node.args:
            if isinstance(a, torch.fx.Node):
                ev = _eval_const_node(gm, a, depth + 1)
                if ev is None:
                    return None
                args.append(ev)
            else:
                args.append(a)
        try:
            res = node.target(*args)
            return res if torch.is_tensor(res) else None
        except Exception:
            return None
    return None


def _is_sh_deg_l3_index_add(gm: torch.fx.GraphModule, node: torch.fx.Node) -> bool:
    if len(node.args) < 4 or node.kwargs:
        return False
    tensor_n, dim, idx_n, src_n = node.args[:4]
    if dim != 1 or not isinstance(idx_n, torch.fx.Node):
        return False
    t_val = tensor_n.meta.get("val") if isinstance(tensor_n, torch.fx.Node) else None
    s_val = src_n.meta.get("val") if isinstance(src_n, torch.fx.Node) else None
    if not (
        torch.is_tensor(t_val)
        and torch.is_tensor(s_val)
        and t_val.dtype == torch.float32
        and s_val.dtype == torch.float32
        and t_val.ndim == 3
        and s_val.ndim == 3
        and t_val.shape[1] == 3
        and s_val.shape[1] == 15
    ):
        return False
    idx_val = _eval_const_node(gm, idx_n)
    if not torch.is_tensor(idx_val) or tuple(idx_val.shape) != (15,):
        return False
    return idx_val.detach().cpu().tolist() == _SH_DEG_L3_IDX


def _try_scatter_add_via_index_add(tensor, dim, index, src):
    if (
        dim == 0
        and torch.is_tensor(tensor)
        and tensor.device.type == "musa"
        and tensor.dtype == torch.float32
        and tensor.ndim >= 2
        and index.ndim == tensor.ndim
        and index.shape == src.shape
        and all(index.stride(d) == 0 for d in range(1, index.ndim))
    ):
        idx_1d = index[(slice(None),) + (0,) * (index.ndim - 1)]
        return torch.ops.aten.index_add.default(tensor, 0, idx_1d, src)
    return None


def _try_stride0_bmm_via_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor | None:
    if (
        a.device.type == "musa"
        and a.dtype == torch.float32
        and b.dtype == torch.float32
        and a.ndim == 3
        and b.ndim == 3
        and a.shape[0] > 1
        and b.stride(0) == 0
        and b.shape[2] > 1
        and a.is_contiguous()
    ):
        B, M, K = a.shape
        N = b.shape[2]
        return torch.mm(a.reshape(B * M, K), b[0]).reshape(B, M, N)
    return None


def _fast_bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    res = _try_stride0_bmm_via_mm(a, b)
    if res is not None:
        return res
    return triton_bmm(a, b)


def _i64_1d_scatter_via_i32(tensor: torch.Tensor, index: torch.Tensor, src: torch.Tensor, alpha: int | float = 1) -> torch.Tensor:
    src_i32 = src.to(torch.int32)
    if alpha != 1:
        src_i32 = src_i32 * int(alpha)
    return tensor.to(torch.int32).index_add(0, index, src_i32).to(torch.int64)


def fast_scatter_add(tensor, dim, index, src):
    res = _try_scatter_add_via_index_add(tensor, dim, index, src)
    if res is not None:
        return res
    if (
        dim == 0
        and torch.is_tensor(tensor)
        and tensor.device.type == "musa"
        and tensor.dtype == torch.int64
        and tensor.ndim == 1
        and index.ndim == 1
        and src.ndim == 1
        and src.shape[0] == index.shape[0]
        and src.numel() < (1 << 30)
    ):
        return _i64_1d_scatter_via_i32(tensor, index, src)
    return torch.ops.aten.scatter_add.default(tensor, dim, index, src)


def fast_index_add(tensor, dim, index, src, *, alpha=1):
    capturing = musa_stream_capturing() if torch.is_tensor(tensor) and tensor.device.type == "musa" else False
    if dim == 0 and torch.is_tensor(tensor) and tensor.device.type == "musa" and index.numel() and not capturing:
        if not bool(((index >= 0) & (index < tensor.shape[0])).all().item()):
            return torch.ops.aten.index_add.default(tensor, dim, index, src, alpha=alpha)
    if (
        dim == 0
        and torch.is_tensor(tensor)
        and tensor.device.type == "musa"
        and tensor.dtype == torch.int64
        and tensor.ndim == 1
        and index.ndim == 1
        and src.ndim == 1
        and src.shape[0] == index.shape[0]
        and src.numel() < (1 << 30)
    ):
        return _i64_1d_scatter_via_i32(tensor, index, src, alpha=alpha)
    if (
        dim == 0
        and alpha == 1
        and torch.is_tensor(tensor)
        and tensor.device.type == "musa"
        and tensor.dtype == torch.float32
        and src.dtype == torch.float32
        and index.ndim == 1
        and tensor.ndim >= 1
        and tensor.shape[0] <= 128
        and index.shape[0] >= 16384
        and src.shape[0] == index.shape[0]
        and (tensor.numel() // max(1, tensor.shape[0])) <= 16
        and (src.numel() // max(1, src.shape[0])) == (tensor.numel() // max(1, tensor.shape[0]))
    ):
        from deepmd_musa_ext.triton_scatter import sharded_index_add

        return sharded_index_add(tensor, 0, index, src, shards=64)
    if (
        dim == 0
        and alpha == 1
        and torch.is_tensor(tensor)
        and tensor.device.type == "musa"
        and tensor.dtype == torch.float32
        and src.dtype == torch.float32
        and index.ndim == 1
        and tensor.ndim >= 2
        and 0 < tensor.shape[0] <= 16
        and 0 < index.shape[0] <= 64
        and tuple(src.shape) == (index.shape[0], *tensor.shape[1:])
        and tensor.is_contiguous()
    ):
        from deepmd_musa_ext.triton_scatter import small_me_index_add

        return small_me_index_add(tensor, index, src)
    if torch.is_tensor(src) and src.device.type == "musa" and not src.is_contiguous():
        src = src.contiguous()
    if alpha == 1:
        return torch.ops.aten.index_add.default(tensor, dim, index, src)
    return torch.ops.aten.index_add.default(tensor, dim, index, src, alpha=alpha)


class MusaGraphSafeDispatch(TorchDispatchMode):
    """Intercept float64/scalar aten binops during warmup+capture (zero replay cost)."""

    _SCALAR_OPS = {
        torch.ops.aten.add.Scalar: _OP_ADD,
        torch.ops.aten.sub.Scalar: _OP_SUB,
        torch.ops.aten.mul.Scalar: _OP_MUL,
        torch.ops.aten.div.Scalar: _OP_DIV,
    }
    _TENSOR_OPS = {
        torch.ops.aten.add.Tensor: _OP_ADD,
        torch.ops.aten.sub.Tensor: _OP_SUB,
        torch.ops.aten.mul.Tensor: _OP_MUL,
        torch.ops.aten.div.Tensor: _OP_DIV,
    }

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        if torch.is_grad_enabled():
            return func(*args, **kw)
        if func in self._SCALAR_OPS and not kw:
            t, s = args[0], args[1]
            if torch.is_tensor(t) and t.device.type == "musa" and t.dtype == torch.float64 and _is_scalar(s):
                return _launch_scalar_binop(t, float(s), self._SCALAR_OPS[func], False)
        elif func in self._TENSOR_OPS and not kw:
            a, b = args[0], args[1]
            op_id = self._TENSOR_OPS[func]
            if torch.is_tensor(a) and a.device.type == "musa" and a.dtype == torch.float64 and _is_scalar(b):
                return _launch_scalar_binop(a, float(b), op_id, False)
            if torch.is_tensor(b) and b.device.type == "musa" and b.dtype == torch.float64 and _is_scalar(a):
                return _launch_scalar_binop(b, float(a), op_id, True)
            if _should_use_triton(a, b) and (a.dtype == torch.float64 or b.dtype == torch.float64):
                return _launch_binop(a, b, op_id)
        elif func is torch.ops.aten.mm.default and not kw:
            a, b = args[0], args[1]
            if should_splitk_mm(a, b):
                return triton_splitk_mm(a, b)
        elif func is torch.ops.aten.bmm.default and not kw:
            a, b = args[0], args[1]
            res = _try_stride0_bmm_via_mm(a, b)
            if res is not None:
                return res
            if (
                a.device.type == "musa"
                and a.dtype == torch.float32
                and b.dtype == torch.float32
                and a.ndim == 3
                and b.ndim == 3
                and a.shape[0] == 1
                and a.shape[2] >= 1024
                and a.shape[1] <= 256
                and b.shape[2] <= 256
            ):
                return triton_splitk_mm(a[0], b[0]).unsqueeze(0)
        elif func is torch.ops.aten.scatter_add.default and not kw:
            return fast_scatter_add(args[0], args[1], args[2], args[3])
        elif func is torch.ops.aten.index_add.default:
            return fast_index_add(args[0], args[1], args[2], args[3], **kw)
        return func(*args, **kw)


def _unwrap_pass_alias(node):
    while isinstance(node, torch.fx.Node) and node.op == "call_function" and str(node.target) in (
        "aten.detach.default",
        "aten.alias.default",
    ):
        node = node.args[0]
    return node


def _so2_bwd_pair_key(args: tuple) -> tuple:
    return (
        _unwrap_pass_alias(args[0]),
        args[1], args[2], args[3], args[4], args[5], args[6], args[7],
        args[11], args[12], args[13],
        _unwrap_pass_alias(args[14]), _unwrap_pass_alias(args[15]),
        _unwrap_pass_alias(args[16]), _unwrap_pass_alias(args[17]),
        _unwrap_pass_alias(args[18]), _unwrap_pass_alias(args[19]), _unwrap_pass_alias(args[20]),
        args[21], args[22], args[23], args[24], args[25], args[26], args[27],
    )


def _has_live_getitem(node: torch.fx.Node, idx: int) -> torch.fx.Node | None:
    for u in node.users:
        if getattr(u.target, "__name__", None) == "getitem" and len(u.args) >= 2 and u.args[1] == idx:
            return u if len(u.users) > 0 else None
    return None


def _get_or_make_getitem(gm: torch.fx.GraphModule, node: torch.fx.Node, idx: int) -> torch.fx.Node:
    import operator as _op
    for u in node.users:
        if getattr(u.target, "__name__", None) == "getitem" and len(u.args) >= 2 and u.args[1] == idx:
            return u
    with gm.graph.inserting_after(node):
        gi = gm.graph.call_function(_op.getitem, args=(node, idx))
    return gi


def _opt_so2_value_bwd_pair(gm: torch.fx.GraphModule) -> bool:
    """Share ``gl_cache`` from ``so2_value_train_fwd_opts`` to all matching ``bwd``s and skip dead ``runs/cb``."""
    import operator as _op
    opts_op = getattr(getattr(torch.ops, "deepmd_cuda", None), "so2_value_train_bwd_opts", None)
    if opts_op is None:
        return False
    opts_default = getattr(opts_op, "default", opts_op)
    fwd_opts_op = getattr(getattr(torch.ops, "deepmd_cuda", None), "so2_value_train_fwd_opts", None)
    fwd_opts_default = getattr(fwd_opts_op, "default", fwd_opts_op) if fwd_opts_op is not None else None

    bwd_ks: dict[tuple, list[tuple[int, torch.fx.Node]]] = {}
    pairs: list[tuple[torch.fx.Node, torch.fx.Node]] = []
    bwd_nodes: list[torch.fx.Node] = []
    fwd_nodes: dict[torch.fx.Node, torch.fx.Node] = {}

    for pos, node in enumerate(list(gm.graph.nodes)):
        if node.op != "call_function" or node.kwargs:
            continue
        tstr = str(node.target)
        if "so2_value_train" in tstr and "bwd" not in tstr and "opts" not in tstr and (
            (len(node.args) == 18 and node.args[14] is False)
            or (len(node.args) == 20 and node.args[16] is False)
        ):
            fwd_nodes[node] = None
            continue
        if (
            "so2_value_train_bwd" not in tstr
            or "bwd2" in tstr
            or "opts" in tstr
            or len(node.args) != 30
            or node.args[24] is not False
        ):
            continue
        bwd_nodes.append(node)
        key = _so2_bwd_pair_key(node.args)
        if node.args[28] is True and node.args[29] is False:
            bwd_ks.setdefault(key, []).append((pos, node))
        elif node.args[28] is False and node.args[29] is True and key in bwd_ks:
            _, k_node = bwd_ks[key].pop(0)
            if not bwd_ks[key]:
                del bwd_ks[key]
            pairs.append((k_node, node))

    if not bwd_nodes or not any(n.args[29] is True for n in bwd_nodes):
        return False

    # Link bwd nodes to their producing so2_value_train fwd node via z_all (fwd[1]).
    def _find_fwd_for_bwd(bnode: torch.fx.Node) -> torch.fx.Node | None:
        z_src = _unwrap_pass_alias(bnode.args[15])
        if (
            isinstance(z_src, torch.fx.Node)
            and z_src.op == "call_function"
            and getattr(z_src.target, "__name__", None) == "getitem"
            and len(z_src.args) >= 2
            and z_src.args[1] == 1
            and z_src.args[0] in fwd_nodes
        ):
            return z_src.args[0]
        return None

    fwd_gl_cache: dict[torch.fx.Node, torch.fx.Node] = {}
    if fwd_opts_default is not None:
        for bnode in bwd_nodes:
            fnode = _find_fwd_for_bwd(bnode)
            if fnode is not None and fnode not in fwd_gl_cache:
                fnode.target = fwd_opts_default
                fnode.args = (
                    tuple(fnode.args[:2]) + tuple(fnode.args[4:20])
                    if len(fnode.args) == 20
                    else tuple(fnode.args[:18])
                )
                fnode.kwargs = {"return_gl_cache": True}
                with gm.graph.inserting_after(fnode):
                    fwd_gl_cache[fnode] = gm.graph.call_function(_op.getitem, args=(fnode, 4))

    paired_set = {n for p in pairs for n in p}
    for k_node, w_node in pairs:
        has_cb_k = _has_live_getitem(k_node, 3) is not None
        has_runs_w = _has_live_getitem(w_node, 1) is not None
        fk = _find_fwd_for_bwd(k_node)
        fw = _find_fwd_for_bwd(w_node)
        gl_k = fwd_gl_cache.get(fk)
        gl_w = fwd_gl_cache.get(fw)
        k_node.target = opts_default
        k_node.kwargs = {
            "compute_runs": True,
            "compute_cb": has_cb_k,
            "cache_gl_in": gl_k,
            "cache_gsplit_in": None,
            "cache_upstream_in": None,
            "return_gl_cache": (gl_k is None),
        }
        k_gsplit = _get_or_make_getitem(gm, k_node, 13)
        k_up = _get_or_make_getitem(gm, k_node, 10)
        if gl_w is None:
            with gm.graph.inserting_after(k_node):
                gl_w = gm.graph.call_function(_op.getitem, args=(k_node, 15))
        w_node.target = opts_default
        w_node.kwargs = {
            "compute_runs": has_runs_w,
            "compute_cb": True,
            "cache_gl_in": gl_w,
            "cache_gsplit_in": k_gsplit,
            "cache_upstream_in": k_up,
            "return_gl_cache": False,
        }

    changed = bool(pairs)
    for u_node in bwd_nodes:
        if u_node in paired_set:
            continue
        has_cb = _has_live_getitem(u_node, 3) is not None
        has_runs = _has_live_getitem(u_node, 1) is not None
        gl_u = fwd_gl_cache.get(_find_fwd_for_bwd(u_node))
        if not has_cb or not has_runs or gl_u is not None:
            u_node.target = opts_default
            u_node.kwargs = {
                "compute_runs": has_runs,
                "compute_cb": has_cb,
                "cache_gl_in": gl_u,
                "cache_gsplit_in": None,
                "cache_upstream_in": None,
                "return_gl_cache": False,
            }
            changed = True

    bwd2_opts_op = getattr(getattr(torch.ops, "deepmd", None), "sezm_so2_value_bwd2_opts", None)
    bwd2_opts_default = getattr(bwd2_opts_op, "default", None) if bwd2_opts_op is not None else None
    if bwd2_opts_default is not None:
        for b2_node in list(gm.graph.nodes):
            if b2_node.op != "call_function" or b2_node.kwargs:
                continue
            tstr = str(b2_node.target)
            if "sezm_so2_value_bwd2" in tstr and "opts" not in tstr and len(b2_node.args) in (33, 34):
                if _has_live_getitem(b2_node, 2) is None:
                    b2_node.target = bwd2_opts_default
                    b2_node.kwargs = {"compute_runs": False}
                    changed = True
    return changed


def _opt_csr_index_add(gm: torch.fx.GraphModule) -> bool:
    """Route zero-base large-E float32 fast_index_add to csr_segment_sum when (order, rowptr) already exist."""
    from deepmd_musa_ext.triton_scatter import csr_segment_sum

    topo_pos = {n: i for i, n in enumerate(gm.graph.nodes)}
    # Map structural sort-key signature -> (order_node, rowptr_node, n_nodes, ready_pos)
    csr_map: dict[tuple, tuple[torch.fx.Node, torch.fx.Node, int, int]] = {}
    for n in gm.graph.nodes:
        if n.op != "call_function":
            continue
        ts = str(n.target)
        is_zonal = "dpa4_zonal_scatter.default" in ts and len(n.args) >= 5
        is_so2_bwd = (
            ("so2_value_train_bwd" in ts or "sezm_so2_value_bwd" in ts)
            and "bwd2" not in ts
            and len(n.args) >= 5
        )
        if is_zonal or is_so2_bwd:
            ord_n, rp_n = n.args[3], n.args[4]
            if not (isinstance(ord_n, torch.fx.Node) and isinstance(rp_n, torch.fx.Node)):
                continue
            # ord_n may be getitem(sort_node, 1) -> sort_node.args[0] is the sorted 1D index tensor.
            idx_raw = None
            if (
                ord_n.op == "call_function"
                and getattr(ord_n.target, "__name__", None) == "getitem"
                and len(ord_n.args) >= 2
                and ord_n.args[1] == 1
                and isinstance(ord_n.args[0], torch.fx.Node)
                and "sort" in str(ord_n.args[0].target)
                and len(ord_n.args[0].args) >= 1
                and isinstance(ord_n.args[0].args[0], torch.fx.Node)
            ):
                idx_raw = ord_n.args[0].args[0]
            elif ord_n.op == "placeholder" and is_so2_bwd and isinstance(n.args[2], torch.fx.Node):
                idx_raw = n.args[2]
            if idx_raw is not None:
                key_sig = _unwrap_sort_key(idx_raw)
                rpv = rp_n.meta.get("val") if rp_n.meta.get("val") is not None else rp_n.meta.get("tensor_meta")
                if key_sig not in csr_map and rpv is not None and len(rpv.shape) == 1 and rpv.shape[0] >= 2:
                    n_nodes = int(rpv.shape[0]) - 1
                    ready = max(topo_pos[ord_n], topo_pos[rp_n])
                    csr_map[key_sig] = (ord_n, rp_n, n_nodes, ready)
    if not csr_map:
        return False

    src_cache: dict[str, str] = {}

    def _is_wrap_e1d(fn: object, n_nodes: int) -> bool:
        if getattr(fn, "_wrap_n", None) == n_nodes:
            return True
        fname = getattr(fn, "__name__", "")
        if not fname.startswith("e1d_run_"):
            return False
        import inspect
        p = inspect.getsourcefile(fn)
        if not p:
            return False
        txt = src_cache.get(p)
        if txt is None:
            with open(p) as f:
                txt = f.read()
            src_cache[p] = txt
        kname = fname.replace("e1d_run_", "_e1d_kernel_")
        s = txt.find(f"def {kname}(")
        if s < 0:
            return False
        e = txt.find(f"def {fname}(", s)
        if e < 0:
            return False
        body = txt[s:e]
        return (
            "v0 = in0 < 0\n" in body
            and f"v1 = in0 + {n_nodes}\n" in body
            and "v2 = tl.where(v0, v1, in0)\n" in body
            and "tl.store(out0_ptr + offs, v2, mask=mask)" in body
        )

    def _unwrap_idx(idx_n: torch.fx.Node, n_nodes: int) -> tuple | None:
        sig = _unwrap_sort_key(idx_n)
        if sig in csr_map:
            return sig
        if idx_n.op != "call_function":
            return None
        t = str(idx_n.target)
        # 1-arg index-wrapping e1d_run
        if len(idx_n.args) == 1 and isinstance(idx_n.args[0], torch.fx.Node):
            s0 = _unwrap_sort_key(idx_n.args[0])
            if s0 in csr_map and _is_wrap_e1d(idx_n.target, n_nodes):
                return s0
        # where(lt(idx_raw, 0), add(idx_raw, n_nodes), idx_raw)
        if "where" in t and len(idx_n.args) >= 3:
            cond, t_br, f_br = idx_n.args[0], idx_n.args[1], idx_n.args[2]
            if isinstance(f_br, torch.fx.Node) and isinstance(cond, torch.fx.Node) and isinstance(t_br, torch.fx.Node):
                sf = _unwrap_sort_key(f_br)
                if sf in csr_map and "lt" in str(cond.target) and cond.args[:2] == (f_br, 0) and "add" in str(t_br.target) and t_br.args[:2] == (f_br, n_nodes):
                    return sf
        return None

    changed = False
    for n in list(gm.graph.nodes):
        if n.op != "call_function" or n.target is not fast_index_add or n.kwargs:
            continue
        if len(n.args) < 4:
            continue
        t_n, dim, idx_n, src_n = n.args[0], n.args[1], n.args[2], n.args[3]
        if dim != 0 or not (isinstance(t_n, torch.fx.Node) and isinstance(idx_n, torch.fx.Node) and isinstance(src_n, torch.fx.Node)):
            continue
        if t_n.op != "call_function" or ("zeros" not in str(t_n.target)) or len(t_n.users) != 1:
            continue
        tv = t_n.meta.get("val") if t_n.meta.get("val") is not None else t_n.meta.get("tensor_meta")
        sv = src_n.meta.get("val") if src_n.meta.get("val") is not None else src_n.meta.get("tensor_meta")
        iv = idx_n.meta.get("val") if idx_n.meta.get("val") is not None else idx_n.meta.get("tensor_meta")
        if tv is None or sv is None or iv is None:
            continue
        if any(getattr(v, "device", None) is None or v.device.type != "musa" for v in (tv, sv, iv)):
            continue
        if tv.dtype != torch.float32 or sv.dtype != torch.float32 or len(iv.shape) != 1 or iv.shape[0] < 16384:
            continue
        n_nodes = int(tv.shape[0])
        if len(tv.shape) < 2 or n_nodes <= 128 or tuple(sv.shape) != (int(iv.shape[0]), *tv.shape[1:]):
            continue
        base_idx = _unwrap_idx(idx_n, n_nodes)
        if base_idx is None:
            continue
        ord_n, rp_n, map_n, ready_pos = csr_map[base_idx]
        if map_n != n_nodes or ready_pos >= topo_pos[n]:
            continue
        with gm.graph.inserting_before(n):
            csr_n = gm.graph.call_function(csr_segment_sum, args=(src_n, ord_n, rp_n, n_nodes))
            csr_n.meta["val"] = tv
        n.replace_all_uses_with(csr_n)
        gm.graph.erase_node(n)
        if len(t_n.users) == 0:
            gm.graph.erase_node(t_n)
        changed = True
    return changed


def _unwrap_sort_key(n: torch.fx.Node, depth: int = 0) -> tuple:
    """Return a structural signature for a sort key tensor (unwrapping alias/cast/remainder/select)."""
    cur = n
    for _ in range(6):
        if cur.op != "call_function" or not cur.args or not isinstance(cur.args[0], torch.fx.Node):
            break
        t = str(cur.target)
        if any(op in t for op in ("aten.alias", "aten.detach", "aten.contiguous")):
            cur = cur.args[0]
            continue
        if "aten.remainder.Scalar" in t and len(cur.args) >= 2 and isinstance(cur.args[1], int) and cur.args[1] > 0:
            cur = cur.args[0]
            continue
        if "aten._to_copy" in t:
            vm = cur.meta.get("val") if cur.meta.get("val") is not None else cur.meta.get("tensor_meta")
            am = cur.args[0].meta.get("val") if cur.args[0].meta.get("val") is not None else cur.args[0].meta.get("tensor_meta")
            if vm is not None and am is not None and vm.dtype in (torch.int32, torch.int64) and am.dtype in (torch.int32, torch.int64):
                if vm.dtype == torch.int64 or am.dtype == torch.int32:
                    cur = cur.args[0]
                    continue
        if "aten.select.int" in t and len(cur.args) >= 3 and depth < 4:
            return ("select", _unwrap_sort_key(cur.args[0], depth + 1), int(cur.args[1]), int(cur.args[2]))
        break
    return ("node", cur)


def _opt_dedup_sort_with_order_ph(gm: torch.fx.GraphModule) -> bool:
    """Reuse precomputed order placeholders (e.g. dst_order/source_order) to eliminate redundant aten.sort.stable."""
    key_to_order_ph: dict[tuple, torch.fx.Node] = {}
    for n in gm.graph.nodes:
        if n.op != "call_function":
            continue
        ts = str(n.target)
        key_n = None
        ord_n = None
        if "csr_segment_sum_dst" in ts and len(n.args) >= 4:
            ord_n, key_n = n.args[1], n.args[3]
        elif ("sezm_env_outer_agg.default" in ts or "dpa4_zonal_scatter.default" in ts) and len(n.args) >= 4:
            key_n, ord_n = n.args[2], n.args[3]
        elif ("so2_value_train_bwd" in ts or "sezm_so2_value_bwd" in ts) and "bwd2" not in ts and len(n.args) >= 4:
            key_n, ord_n = n.args[2], n.args[3]
        if isinstance(key_n, torch.fx.Node) and isinstance(ord_n, torch.fx.Node) and ord_n.op == "placeholder":
            uk = _unwrap_sort_key(key_n)
            if uk not in key_to_order_ph:
                key_to_order_ph[uk] = ord_n

    if not key_to_order_ph:
        return False

    changed = False
    for n in list(gm.graph.nodes):
        if n.op != "call_function" or "aten.sort" not in str(n.target):
            continue
        if not n.args or not isinstance(n.args[0], torch.fx.Node):
            continue
        dim = n.args[1] if len(n.args) >= 2 else -1
        descending = n.args[2] if len(n.args) >= 3 else n.kwargs.get("descending", False)
        if dim not in (-1, 0, None) or descending:
            continue
        uk = _unwrap_sort_key(n.args[0])
        ord_ph = key_to_order_ph.get(uk)
        if ord_ph is None:
            continue

        val_users = []
        idx_users = []
        other_users = False
        for u in n.users:
            if u.op == "call_function" and getattr(u.target, "__name__", None) == "getitem" and len(u.args) >= 2:
                if u.args[1] == 0:
                    val_users.append(u)
                elif u.args[1] == 1:
                    idx_users.append(u)
                else:
                    other_users = True
            else:
                other_users = True
        if other_users or any(len(vu.users) > 0 for vu in val_users) or not idx_users:
            continue

        om = ord_ph.meta.get("val") if ord_ph.meta.get("val") is not None else ord_ph.meta.get("tensor_meta")
        im = idx_users[0].meta.get("val") if idx_users[0].meta.get("val") is not None else idx_users[0].meta.get("tensor_meta")
        if om is None or im is None or tuple(om.shape) != tuple(im.shape) or om.dtype != im.dtype:
            continue

        for iu in idx_users:
            iu.replace_all_uses_with(ord_ph)
            gm.graph.erase_node(iu)
        for vu in val_users:
            if len(vu.users) == 0:
                gm.graph.erase_node(vu)
        if len(n.users) == 0:
            gm.graph.erase_node(n)
            changed = True
    return changed


def fast_index_select(x: torch.Tensor, dim: int, index: torch.Tensor) -> torch.Tensor:
    if (
        dim == 0
        and torch.is_tensor(x)
        and torch.is_tensor(index)
        and x.device.type == "musa"
        and not (torch.is_grad_enabled() and x.requires_grad)
        and x.is_contiguous()
        and x.ndim >= 1
        and x.shape[0] > 0
        and index.ndim == 1
        and index.shape[0] >= 16384
        and index.dtype in (torch.int32, torch.int64)
        and x.dtype in (torch.float32, torch.float64, torch.bfloat16, torch.float16, torch.int32, torch.int64)
        and 1 <= (x.numel() // x.shape[0]) <= 32
    ):
        return triton_index_select(x, 0, index)
    return torch.index_select(x, dim, index)


def _opt_sorted_index_add(gm: torch.fx.GraphModule) -> bool:
    """Group >=2 large-M zero-init fast_index_add calls sharing an index via 1x sort + CTA run-reduction."""
    import operator
    groups: dict[torch.fx.Node, list[tuple[torch.fx.Node, torch.fx.Node, torch.fx.Node, int, tuple[int, ...]]]] = {}
    for n in gm.graph.nodes:
        if n.op != "call_function" or n.target is not fast_index_add or n.kwargs or len(n.args) < 4:
            continue
        t_n, dim, idx_n, src_n = n.args[0], n.args[1], n.args[2], n.args[3]
        if dim != 0 or not (isinstance(t_n, torch.fx.Node) and isinstance(idx_n, torch.fx.Node) and isinstance(src_n, torch.fx.Node)):
            continue
        if t_n.op != "call_function" or "zeros" not in str(t_n.target) or len(t_n.users) != 1:
            continue
        tv = t_n.meta.get("val") if t_n.meta.get("val") is not None else t_n.meta.get("tensor_meta")
        sv = src_n.meta.get("val") if src_n.meta.get("val") is not None else src_n.meta.get("tensor_meta")
        iv = idx_n.meta.get("val") if idx_n.meta.get("val") is not None else idx_n.meta.get("tensor_meta")
        if tv is None or sv is None or iv is None:
            continue
        if any(getattr(v, "device", None) is None or v.device.type != "musa" for v in (tv, sv, iv)):
            continue
        if tv.dtype != torch.float32 or sv.dtype != torch.float32 or len(iv.shape) != 1 or int(iv.shape[0]) < 65536:
            continue
        M = int(tv.shape[0])
        D = 1
        for d in tv.shape[1:]:
            D *= int(d)
        if not (1 <= D <= 64) or tuple(sv.shape) != (int(iv.shape[0]), *tv.shape[1:]):
            continue
        if M < 4096:
            continue
        groups.setdefault(idx_n, []).append((n, t_n, src_n, M, tuple(int(d) for d in tv.shape)))

    changed = False
    for idx_n, items in groups.items():
        if len(items) < 2:
            continue
        first_n = items[0][0]
        with gm.graph.inserting_before(first_n):
            sort_n = gm.graph.call_function(torch.sort, args=(idx_n,))
            s_idx = gm.graph.call_function(operator.getitem, args=(sort_n, 0))
            ord_e = gm.graph.call_function(operator.getitem, args=(sort_n, 1))
        for n, t_n, src_n, M, out_shp in items:
            with gm.graph.inserting_before(n):
                new_n = gm.graph.call_function(sorted_zeros_index_add, args=(s_idx, ord_e, src_n, M, out_shp))
                new_n.meta["val"] = n.meta.get("val")
            n.replace_all_uses_with(new_n)
            gm.graph.erase_node(n)
            if len(t_n.users) == 0:
                gm.graph.erase_node(t_n)
            changed = True
    return changed


def rewrite_fx_for_musa(gm: torch.fx.GraphModule) -> torch.fx.GraphModule:
    """Replace MUSA-slow or graph-unsafe aten ops in ``gm`` with Triton ops."""
    replacements = {
        torch.ops.aten.add.Tensor: triton_add,
        torch.ops.aten.sub.Tensor: triton_sub,
        torch.ops.aten.mul.Tensor: triton_mul,
        torch.ops.aten.div.Tensor: triton_div,
        torch.ops.aten.add.Scalar: triton_add,
        torch.ops.aten.sub.Scalar: triton_sub,
        torch.ops.aten.mul.Scalar: triton_mul,
        torch.ops.aten.div.Scalar: triton_div,
        torch.ops.aten.bmm.default: _fast_bmm,
        torch.ops.aten.mm.default: triton_mm,
        torch.ops.aten.index_put.default: triton_index_put_acc,
        torch.ops.aten.scatter_reduce.two: triton_scatter_reduce_two,
        torch.ops.aten.scatter_add.default: fast_scatter_add,
        torch.ops.aten.index_add.default: fast_index_add,
        torch.ops.aten.index_select.default: fast_index_select,
    }
    changed = False
    _WEIGHT_GRAD_OUT_IDXS = {3, 4, 5, 6, 7, 8, 14}
    for node in gm.graph.nodes:
        if (
            node.op == "call_function"
            and ("so2_value_train_bwd" in str(node.target) or "sezm_so2_value_bwd" in str(node.target))
            and "bwd2" not in str(node.target)
            and len(node.args) >= 2
            and node.args[-1] is True
        ):
            live_w = any(
                getattr(u.target, "__name__", None) == "getitem"
                and len(u.args) >= 2
                and u.args[1] in _WEIGHT_GRAD_OUT_IDXS
                and len(u.users) > 0
                for u in node.users
            )
            if not live_w:
                new_args = list(node.args)
                new_args[-1] = False
                node.args = tuple(new_args)
                changed = True
                continue
        if node.op == "call_function" and node.target is torch.ops.aten.index_add.default:
            if _is_sh_deg_l3_index_add(gm, node):
                node.target = _sh_deg_sum_l3_add
                changed = True
                continue
        if node.op == "call_function" and node.target in replacements:
            node.target = replacements[node.target]
            changed = True
    if _opt_so2_value_bwd_pair(gm):
        changed = True
    if _opt_csr_index_add(gm):
        changed = True
    if _opt_dedup_sort_with_order_ph(gm):
        changed = True
    if _opt_sorted_index_add(gm):
        changed = True
    if changed:
        gm.recompile()
    return gm
