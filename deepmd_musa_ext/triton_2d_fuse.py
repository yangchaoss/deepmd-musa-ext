"""Targeted 2D/3D/4D Triton fusion pass for FX graphs on MUSA.

Fuses two high-payoff patterns (verified 1.33x-2.54x at E=151,552 with 0.00e+00 parity):
1. ``mul -> sum(dim=-1)`` for contiguous float32 tensors with ``D >= 32``, ``D <= 512``,
   and ``numel >= 65536``.
2. Cross-view 2D/3D/4D ``(E, K, D)`` ``mul/add/sub/div/neg/sigmoid`` broadcast chains
   (``D >= 32``, ``numel >= 65536``) across ``view/reshape/squeeze/unsqueeze/expand``,
   supporting arbitrary 3-bit ``(E, K, D)`` broadcast masks such as ``(E, 15, 32)`` with
   ``(E, 15, 1)``, ``(E, 1, 10, 32)`` with ``(E, 1, 1, 1)``, and ``(E, 4, 32)`` with
   ``(E, 1, 32)`` / ``(E, 4, 1)`` / ``(E, 1, 1)``.
"""
from __future__ import annotations

import importlib.util
import operator
import os
import tempfile
import atexit
import sys
import torch
import triton
import triton.language as tl

_TEMP_MODULES: set[str] = set()

def _is_musa_tensor_meta(node: torch.fx.Node) -> bool:
    """Return true only when FX metadata identifies a MUSA tensor value."""
    value = node.meta.get("val", node.meta.get("tensor_meta"))
    device = getattr(value, "device", None)
    return device is not None and device.type == "musa"


def _graph_has_only_musa_tensors(gm: torch.fx.GraphModule) -> bool:
    tensor_nodes = [n for n in gm.graph.nodes if n.meta.get("val") is not None or n.meta.get("tensor_meta") is not None]
    return bool(tensor_nodes) and all(_is_musa_tensor_meta(n) for n in tensor_nodes)

def _cleanup_temp_modules() -> None:
    for path in tuple(_TEMP_MODULES):
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        _TEMP_MODULES.discard(path)

atexit.register(_cleanup_temp_modules)

def _load_temp_module(mod_name: str, path: str):
    _TEMP_MODULES.add(path)
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        _TEMP_MODULES.discard(path)
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        raise
    return mod

_BIN_OPS = {
    "aten.mul.Tensor": "*",
    "aten.add.Tensor": "+",
    "aten.sub.Tensor": "-",
    "aten.div.Tensor": "/",
    "aten.mul.Scalar": "*",
    "aten.add.Scalar": "+",
    "aten.sub.Scalar": "-",
    "aten.div.Scalar": "/",
    "triton_mul": "*",
    "triton_add": "+",
    "triton_sub": "-",
    "triton_div": "/",
}
_CMP_OPS = {
    "aten.gt.Tensor": ">",
    "aten.gt.Scalar": ">",
    "aten.lt.Tensor": "<",
    "aten.lt.Scalar": "<",
    "aten.ge.Tensor": ">=",
    "aten.ge.Scalar": ">=",
    "aten.le.Tensor": "<=",
    "aten.le.Scalar": "<=",
    "aten.eq.Tensor": "==",
    "aten.eq.Scalar": "==",
    "aten.ne.Tensor": "!=",
    "aten.ne.Scalar": "!=",
}
_UNARY_OPS = {
    "aten.neg.default": lambda x: f"(-{x})",
    "aten.sigmoid.default": lambda x: f"tl.sigmoid({x})",
    "aten.sqrt.default": lambda x: f"tl.sqrt({x})",
    "aten.rsqrt.default": lambda x: f"tl.rsqrt({x})",
    "aten.reciprocal.default": lambda x: f"(1.0 / ({x}))",
    "aten.exp.default": lambda x: f"tl.exp({x})",
    "aten.silu.default": lambda x: f"(({x}) * tl.sigmoid({x}))",
}
_TERNARY_OPS = {
    "aten.where.self": lambda c, x, y: f"tl.where({c}, {x}, {y})",
}
_BINARY_FN_OPS = {
    "aten.sigmoid_backward.default": lambda g, o: f"(({g}) * ({o}) * (1.0 - ({o})))",
    "aten.tanh_backward.default": lambda g, o: f"(({g}) * (1.0 - ({o}) * ({o})))",
}
_SCALAR_RIGHT_OPS = {
    "aten.rsub.Scalar": lambda x, s: f"(({s}) - ({x}))",
    "aten.pow.Tensor_Scalar": None,  # handled for exponent == 2
}
_CAST_F32_OP = "aten._to_copy.default"
_COMPUTE_OPS = set(_BIN_OPS) | set(_UNARY_OPS)
_VIEW_OPS = {
    "aten.reshape.default",
    "aten.view.default",
    "aten.squeeze.dim",
    "aten.squeeze.dims",
    "aten.unsqueeze.default",
    "aten.expand.default",
}
_PASS_VIEW_OPS = {
    "aten.reshape.default",
    "aten.view.default",
    "aten._unsafe_view.default",
    "aten.squeeze.dim",
    "aten.squeeze.dims",
    "aten.unsqueeze.default",
    "aten.detach.default",
    "aten.alias.default",
}


@triton.jit
def _mul_sum_last_dim_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    M,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    rm = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    rd = tl.arange(0, BLOCK_D)
    mask = (rm[:, None] < M) & (rd[None, :] < D)
    offs = rm[:, None] * D + rd[None, :]
    a = tl.load(a_ptr + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0)
    s = tl.sum(a * b, axis=1)
    tl.store(out_ptr + rm, s, mask=rm < M)


def fused_mul_sum_last_dim(a: torch.Tensor, b: torch.Tensor, out_shape: tuple[int, ...]) -> torch.Tensor:
    """Compute ``(a * b).sum(dim=-1)`` into ``out_shape`` using a single Triton kernel."""
    if a.device.type != "musa" or b.device.type != "musa":
        raise RuntimeError("fused_mul_sum_last_dim requires MUSA tensors")
    D = a.shape[-1]
    M = a.numel() // D
    out = torch.empty(out_shape, device=a.device, dtype=a.dtype)
    bd = triton.next_power_of_2(D)
    bm = 4 if bd >= 256 else 32
    _mul_sum_last_dim_kernel[(triton.cdiv(M, bm),)](
        a.contiguous(),
        b.contiguous(),
        out,
        M,
        D=D,
        BLOCK_M=bm,
        BLOCK_D=bd,
        num_warps=4,
    )
    return out


@triton.jit
def _mul_sum_idx_last_dim_kernel(
    base_ptr,
    idx_ptr,
    b_ptr,
    out_ptr,
    M,
    D: tl.constexpr,
    D_BASE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    rm = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    rd = tl.arange(0, BLOCK_D)
    mm = rm < M
    md = rd < D
    mask = mm[:, None] & md[None, :]
    r_idx = tl.load(idx_ptr + rm, mask=mm, other=0)
    if D_BASE > 1:
        a = tl.load(base_ptr + r_idx[:, None] * D_BASE + rd[None, :], mask=mask, other=0.0)
    else:
        a = tl.load(base_ptr + r_idx, mask=mm, other=0.0)[:, None]
    b = tl.load(b_ptr + rm[:, None] * D + rd[None, :], mask=mask, other=0.0)
    s = tl.sum(a * b, axis=1)
    tl.store(out_ptr + rm, s, mask=mm)


def fused_mul_sum_idx_last_dim(
    base: torch.Tensor,
    idx: torch.Tensor,
    b: torch.Tensor,
    out_shape: tuple[int, ...],
) -> torch.Tensor:
    """Compute ``(index_select(base, 0, idx) * b).sum(dim=-1)`` in a single Triton kernel."""
    D = b.shape[-1]
    M = b.numel() // D
    d_base = base.numel() // max(1, base.shape[0])
    out = torch.empty(out_shape, device=b.device, dtype=b.dtype)
    bd = triton.next_power_of_2(D)
    bm = 4 if bd >= 256 else 32
    _mul_sum_idx_last_dim_kernel[(triton.cdiv(M, bm),)](
        base.contiguous(),
        idx.contiguous(),
        b.contiguous(),
        out,
        M,
        D=D,
        D_BASE=d_base,
        BLOCK_M=bm,
        BLOCK_D=bd,
        num_warps=4,
    )
    return out


def _tname(n: torch.fx.Node) -> str:
    if n.op != "call_function":
        return ""
    s = str(n.target)
    if s.startswith("aten."):
        return s
    return getattr(n.target, "__name__", s)


def _shape(n: torch.fx.Node) -> tuple[int, ...] | None:
    v = n.meta.get("val", None)
    return tuple(int(d) for d in v.shape) if hasattr(v, "shape") else None


def _dtype(n: torch.fx.Node):
    v = n.meta.get("val", None)
    return getattr(v, "dtype", None)


def _numel(shp: tuple[int, ...] | None) -> int | None:
    if shp is None:
        return None
    p = 1
    for d in shp:
        p *= int(d)
    return p


def _fuse_mul_sum_pass(
    gm: torch.fx.GraphModule,
    min_d: int = 32,
    max_d: int = 512,
    min_numel: int = 65536,
) -> int:
    fused = 0
    for n in list(gm.graph.nodes):
        if _tname(n) != "aten.sum.dim_IntList" or n.kwargs:
            continue
        if len(n.args) < 2 or not isinstance(n.args[0], torch.fx.Node):
            continue
        mul_n = n.args[0]
        if _tname(mul_n) != "aten.mul.Tensor" or len(mul_n.users) != 1 or mul_n.kwargs:
            continue
        if len(mul_n.args) != 2:
            continue
        a, b = mul_n.args
        if not (isinstance(a, torch.fx.Node) and isinstance(b, torch.fx.Node)):
            continue
        if _dtype(a) != torch.float32 or _dtype(b) != torch.float32:
            continue
        sa, sb = _shape(a), _shape(b)
        if sa is None or sb is None or sa != sb or len(sa) < 2:
            continue
        dims = n.args[1]
        if not isinstance(dims, (list, tuple)) or len(dims) != 1:
            continue
        dim = dims[0]
        if dim not in (-1, len(sa) - 1):
            continue
        D = sa[-1]
        ne = _numel(sa)
        if D < min_d or D > max_d or ne is None or ne < min_numel:
            continue
        out_shp = _shape(n)
        if out_shp is None:
            continue

        M_rows = ne // D
        uw_a = _unwrap_index_select(a, M_rows, D)
        uw_b = _unwrap_index_select(b, M_rows, D) if uw_a is None else None
        uw = uw_a if uw_a is not None else uw_b
        other = b if uw_a is not None else a
        with gm.graph.inserting_before(n):
            if uw is not None:
                base_n, idx_n, _, dead_chain = uw
                new_n = gm.graph.call_function(fused_mul_sum_idx_last_dim, args=(base_n, idx_n, other, out_shp))
            else:
                dead_chain = []
                new_n = gm.graph.call_function(fused_mul_sum_last_dim, args=(a, b, out_shp))
            new_n.meta["val"] = n.meta.get("val")
        n.replace_all_uses_with(new_n)
        gm.graph.erase_node(n)
        if len(mul_n.users) == 0:
            gm.graph.erase_node(mul_n)
        for dn in dead_chain:
            if dn.graph is gm.graph and len(dn.users) == 0:
                gm.graph.erase_node(dn)
        fused += 1
    return fused


def _canonical_ekd(shp: tuple[int, ...] | None) -> tuple[int, int, int] | None:
    if shp is None or len(shp) < 2:
        return None
    D = shp[-1]
    if len(shp) == 2:
        return (shp[0], 1, D)
    E = shp[0]
    K = 1
    for d in shp[1:-1]:
        K *= d
    return (E, K, D)


def _bcast_mask_ekd(ashp: tuple[int, ...] | None, out_shp: tuple[int, ...]) -> tuple[int, int, int] | None:
    """Return (b_e, b_k, b_d) 3-bit broadcast mask of ``ashp`` against ``out_shp``."""
    if ashp is None or len(ashp) > len(out_shp):
        return None
    pad = (1,) * (len(out_shp) - len(ashp)) + ashp
    for da, do in zip(pad, out_shp):
        if da != do and da != 1:
            return None
    if len(out_shp) == 2:
        be = 1 if (pad[0] == out_shp[0] and out_shp[0] > 1) else (0 if pad[0] == 1 else None)
        bd = 1 if (pad[1] == out_shp[1] and out_shp[1] > 1) else (0 if pad[1] == 1 else None)
        if be is None or bd is None:
            return None
        return (be, 0, bd)

    be = 1 if (pad[0] == out_shp[0] and out_shp[0] > 1) else (0 if pad[0] == 1 else None)
    bd = 1 if (pad[-1] == out_shp[-1] and out_shp[-1] > 1) else (0 if pad[-1] == 1 else None)
    mid_a = pad[1:-1]
    mid_o = out_shp[1:-1]
    if mid_a == mid_o:
        bk = 1 if _numel(mid_o) > 1 else 0
    elif all(d == 1 for d in mid_a):
        bk = 0
    else:
        return None
    if be is None or bd is None:
        return None
    return (be, bk, bd)


def _unwrap_index_select(
    node: torch.fx.Node,
    expected_e: int,
    expected_d: int,
    max_base_n: int = 16384,
    min_e: int = 16384,
) -> tuple[torch.fx.Node, torch.fx.Node, int, list[torch.fx.Node]] | None:
    """If ``node`` (through single-user contiguous view/expand) is ``index_select(base, 0, idx)``, return ``(base, idx, d_base, dead_chain)``."""
    if expected_e < min_e:
        return None
    cur = node
    dead_chain: list[torch.fx.Node] = []
    for _ in range(4):
        t = _tname(cur)
        if t in ("aten.index_select.default", "fast_index_select"):
            if len(cur.args) < 3 or cur.args[1] != 0:
                return None
            base, idx = cur.args[0], cur.args[2]
            if not (isinstance(base, torch.fx.Node) and isinstance(idx, torch.fx.Node)):
                return None
            bv, iv = base.meta.get("val"), idx.meta.get("val")
            if not (torch.is_tensor(bv) and torch.is_tensor(iv)):
                return None
            if not (bv.is_contiguous() and iv.is_contiguous() and iv.ndim == 1):
                return None
            if iv.dtype not in (torch.int64, torch.int32) or bv.dtype != _dtype(node):
                return None
            if bv.ndim < 1 or bv.shape[0] > max_base_n or iv.shape[0] != expected_e:
                return None
            d_base = bv.numel() // max(1, bv.shape[0])
            if d_base not in (1, expected_d):
                return None
            dead_chain.append(cur)
            return base, idx, d_base, dead_chain
        if t in ("aten.view.default", "aten._unsafe_view.default", "aten.squeeze.dim", "aten.unsqueeze.default", "aten.expand.default"):
            if not isinstance(cur.args[0], torch.fx.Node):
                return None
            dead_chain.append(cur)
            cur = cur.args[0]
            continue
        return None
    return None


def _hoist_inputs_before(
    gm: torch.fx.GraphModule,
    nodes: list[torch.fx.Node],
    topo_pos: dict[torch.fx.Node, int],
    ext_ins: list[torch.fx.Node],
    sub_set: set[torch.fx.Node],
    locked: set[torch.fx.Node],
    min_u: torch.fx.Node,
    min_pos: int,
) -> bool:
    """Hoist late external ancestors before ``min_u`` if DAG-acyclic and cycle-free."""
    to_hoist: set[torch.fx.Node] = set()
    stack = [a for a in ext_ins if topo_pos[a] >= min_pos]
    while stack:
        cur = stack.pop()
        if cur in to_hoist or topo_pos[cur] < min_pos:
            continue
        if cur in sub_set or cur in locked or cur.op in ("placeholder", "output", "get_attr"):
            return False
        if getattr(cur.target, "is_impure", None) and cur.is_impure():
            return False
        to_hoist.add(cur)
        if len(to_hoist) > 64:
            return False
        for arg in cur.all_input_nodes:
            if arg in sub_set or arg in locked:
                return False
            if topo_pos[arg] >= min_pos and arg not in to_hoist:
                stack.append(arg)
    if not to_hoist:
        return True
    for h in sorted(to_hoist, key=lambda x: topo_pos[x]):
        min_u.prepend(h)
    nodes[:] = list(gm.graph.nodes)
    topo_pos.clear()
    for i, nd in enumerate(nodes):
        topo_pos[nd] = i
    return True


def _fuse_3d_bcast_pass(
    gm: torch.fx.GraphModule,
    min_d: int = 32,
    min_numel: int = 65536,
    min_ops: int = 2,
    min_numel_long: int = 16384,
) -> tuple[int, int]:
    nodes = list(gm.graph.nodes)
    node_to_cluster: dict[torch.fx.Node, int] = {}
    clusters: list[tuple[tuple[int, ...], tuple[int, int, int], list[torch.fx.Node]]] = []
    b3_ops = _COMPUTE_OPS | set(_BINARY_FN_OPS) | set(_SCALAR_RIGHT_OPS)

    def _merge_3d(cids: list[int]) -> int:
        keep = min(cids)
        for cid in sorted(cids):
            if cid == keep:
                continue
            for mn in clusters[cid][2]:
                node_to_cluster[mn] = keep
            clusters[keep][2].extend(clusters[cid][2])
            clusters[cid][2].clear()
        return keep

    for n in nodes:
        t = _tname(n)
        if t not in b3_ops and t not in _VIEW_OPS:
            continue
        shp = _shape(n)
        dt = _dtype(n)
        ne = _numel(shp)
        ekd = _canonical_ekd(shp)
        if dt != torch.float32 or shp is None or ekd is None or ne is None or ne < min_numel_long or n.kwargs:
            continue
        if t == "aten.pow.Tensor_Scalar" and (len(n.args) != 2 or isinstance(n.args[1], torch.fx.Node) or float(n.args[1]) != 2.0):
            continue
        E, K, D = ekd
        if D < min_d or E < 1024:
            continue

        ok = True
        parent_clusters = []
        for a in n.args:
            if isinstance(a, torch.fx.Node):
                ashp = _shape(a)
                adt = _dtype(a)
                if adt != torch.float32 or ashp is None:
                    ok = False
                    break
                ane = _numel(ashp)
                if ane == ne:
                    if t == "aten.expand.default" and _bcast_mask_ekd(ashp, shp) is None:
                        ok = False
                        break
                    if a in node_to_cluster:
                        cid = node_to_cluster[a]
                        if clusters[cid][1] == ekd and cid not in parent_clusters:
                            parent_clusters.append(cid)
                else:
                    if t in _VIEW_OPS and t != "aten.expand.default":
                        ok = False
                        break
                    if _bcast_mask_ekd(ashp, shp) is None:
                        ok = False
                        break
            elif not isinstance(a, (int, float, list, tuple)):
                ok = False
                break
        if not ok:
            continue

        if parent_clusters:
            keep = _merge_3d(parent_clusters) if len(parent_clusters) > 1 else parent_clusters[0]
            clusters[keep][2].append(n)
            node_to_cluster[n] = keep
        else:
            cid = len(clusters)
            clusters.append((shp, ekd, [n]))
            node_to_cluster[n] = cid

    topo_pos = {n: i for i, n in enumerate(nodes)}
    valid = []
    locked: set[torch.fx.Node] = set()

    def _try_add_3d(sub_cl: list[torch.fx.Node], out_shp: tuple[int, ...], ekd: tuple[int, int, int]) -> None:
        pw_cnt = sum(1 for x in sub_cl if _tname(x) in b3_ops)
        if pw_cnt < min_ops:
            return
        ne_out = _numel(out_shp) or 0
        if pw_cnt < 3 and ne_out < min_numel:
            return
        sub_set = set(sub_cl)
        ext_outs = [x for x in sub_cl if any(u not in sub_set for u in x.users)]
        ext_ins = []
        seen_in = set()
        for x in sub_cl:
            for a in x.args:
                if isinstance(a, torch.fx.Node) and a not in sub_set and a not in seen_in:
                    seen_in.add(a)
                    ext_ins.append(a)
        if len(ext_outs) == 1 and ext_outs[0] is sub_cl[-1] and len(ext_ins) <= 12:
            min_user_pos = min(topo_pos[u] for u in ext_outs[0].users if u not in sub_set)
            max_in_pos = max((topo_pos[a] for a in ext_ins), default=-1)
            if max_in_pos >= min_user_pos:
                if _hoist_inputs_before(gm, nodes, topo_pos, ext_ins, sub_set, locked, nodes[min_user_pos], min_user_pos):
                    min_user_pos = min(topo_pos[u] for u in ext_outs[0].users if u not in sub_set)
                    max_in_pos = max((topo_pos[a] for a in ext_ins), default=-1)
            if max_in_pos < min_user_pos:
                valid.append((out_shp, ekd, sub_cl, nodes[min_user_pos]))
                locked.update(sub_cl)
                locked.add(nodes[min_user_pos])
                return
        if len(sub_cl) >= 4:
            mid = len(sub_cl) // 2
            _try_add_3d(sub_cl[:mid], out_shp, ekd)
            _try_add_3d(sub_cl[mid:], out_shp, ekd)

    for out_shp, ekd, cl in clusters:
        pw_cnt = sum(1 for n in cl if _tname(n) in b3_ops)
        if pw_cnt < min_ops:
            continue
        cl.sort(key=lambda x: topo_pos[x])
        _try_add_3d(cl, out_shp, ekd)

    if not valid:
        return 0, 0

    lines = ["import torch, triton", "import triton.language as tl", ""]
    replacements = []
    total_ops = 0

    for idx, (out_shp, (E, K, D), cl, insert_before_node) in enumerate(valid):
        cl_set = set(cl)
        ext_inputs: list[torch.fx.Node] = []
        ext_mask: dict[torch.fx.Node, tuple[int, int, int]] = {}
        ext_map: dict[torch.fx.Node, str] = {}
        bad = False
        for n in cl:
            t = _tname(n)
            if t in _VIEW_OPS:
                a0 = n.args[0]
                if a0 not in cl_set and a0 not in ext_map:
                    m = _bcast_mask_ekd(_shape(a0), out_shp)
                    if m is None:
                        bad = True
                        break
                    ext_map[a0] = f"in{len(ext_inputs)}"
                    ext_mask[a0] = m
                    ext_inputs.append(a0)
            else:
                for a in n.args:
                    if isinstance(a, torch.fx.Node) and a not in cl_set and a not in ext_map:
                        m = _bcast_mask_ekd(_shape(a), out_shp)
                        if m is None:
                            bad = True
                            break
                        ext_map[a] = f"in{len(ext_inputs)}"
                        ext_mask[a] = m
                        ext_inputs.append(a)
            if bad:
                break
        if bad or not ext_inputs or len(ext_inputs) > 12:
            continue

        out_node = cl[-1]
        final_shp = _shape(out_node)
        total_ops += sum(1 for n in cl if _tname(n) in b3_ops)

        # Map any eligible single-user index_select external inputs to (base, idx, d_base)
        idx_sel_map: dict[torch.fx.Node, tuple[torch.fx.Node, torch.fx.Node, int, list[torch.fx.Node]]] = {}
        real_inputs: list[torch.fx.Node] = []
        real_map: dict[torch.fx.Node, str] = {}
        for x in ext_inputs:
            be, bk, bd = ext_mask[x]
            unwrapped = None
            if (be, bk) == (1, 0):
                unwrapped = _unwrap_index_select(x, E, D if bd == 1 else 1)
            if unwrapped is not None and len(real_inputs) + 2 <= 14:
                base, idx_n, d_base, chain = unwrapped
                idx_sel_map[x] = unwrapped
                for rn in (base, idx_n):
                    if rn not in real_map:
                        real_map[rn] = f"in{len(real_inputs)}"
                        real_inputs.append(rn)
            else:
                if x not in real_map:
                    real_map[x] = f"in{len(real_inputs)}"
                    real_inputs.append(x)

        in_params = ", ".join(f"{real_map[x]}_ptr" for x in real_inputs)
        kname = f"_b3d_kernel_{idx}"
        wname = f"b3d_run_{idx}"
        lines.append("@triton.jit")
        lines.append(
            f"def {kname}({in_params}, out_ptr, E, K: tl.constexpr, D: tl.constexpr, BLOCK_E: tl.constexpr, BLOCK_D: tl.constexpr):"
        )
        lines.append("    pid_e = tl.program_id(0)")
        lines.append("    pid_k = tl.program_id(1)")
        lines.append("    pid_d = tl.program_id(2)")
        lines.append("    re = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)")
        lines.append("    rd = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)")
        lines.append("    me = re < E")
        lines.append("    md = rd < D")
        lines.append("    mask = me[:, None] & md[None, :]")
        for x in ext_inputs:
            v = ext_map[x]
            be, bk, bd = ext_mask[x]
            if x in idx_sel_map:
                base, idx_n, d_base, _ = idx_sel_map[x]
                bp, ip = real_map[base], real_map[idx_n]
                lines.append(f"    {v}_r = tl.load({ip}_ptr + re, mask=me, other=0)")
                if d_base > 1 and bd == 1:
                    lines.append(f"    {v} = tl.load({bp}_ptr + {v}_r[:, None] * {d_base} + rd[None, :], mask=mask, other=0.0)")
                else:
                    lines.append(f"    {v} = tl.load({bp}_ptr + {v}_r, mask=me, other=0.0)[:, None]")
            else:
                rp = real_map[x]
                if (be, bk, bd) == (1, 1, 1):
                    lines.append(f"    {v} = tl.load({rp}_ptr + re[:, None] * (K * D) + pid_k * D + rd[None, :], mask=mask, other=0.0)")
                elif (be, bk, bd) == (1, 0, 1):
                    lines.append(f"    {v} = tl.load({rp}_ptr + re[:, None] * D + rd[None, :], mask=mask, other=0.0)")
                elif (be, bk, bd) == (1, 1, 0):
                    lines.append(f"    {v} = tl.load({rp}_ptr + re[:, None] * K + pid_k, mask=me[:, None], other=0.0)")
                elif (be, bk, bd) == (1, 0, 0):
                    lines.append(f"    {v} = tl.load({rp}_ptr + re[:, None], mask=me[:, None], other=0.0)")
                elif (be, bk, bd) == (0, 1, 1):
                    lines.append(f"    {v} = tl.load({rp}_ptr + pid_k * D + rd[None, :], mask=md[None, :], other=0.0)")
                elif (be, bk, bd) == (0, 0, 1):
                    lines.append(f"    {v} = tl.load({rp}_ptr + rd[None, :], mask=md[None, :], other=0.0)")
                elif (be, bk, bd) == (0, 1, 0):
                    lines.append(f"    {v} = tl.load({rp}_ptr + pid_k)")
                else:
                    lines.append(f"    {v} = tl.load({rp}_ptr)")

        val_map = dict(ext_map)
        def _arg(a):
            return val_map[a] if isinstance(a, torch.fx.Node) else repr(float(a))

        for j, n in enumerate(cl):
            t = _tname(n)
            vname = f"v{j}"
            if t in _VIEW_OPS:
                val_map[n] = val_map[n.args[0]]
            elif t in _UNARY_OPS:
                lines.append(f"    {vname} = {_UNARY_OPS[t](_arg(n.args[0]))}")
                val_map[n] = vname
            elif t in _BINARY_FN_OPS:
                lines.append(f"    {vname} = {_BINARY_FN_OPS[t](_arg(n.args[0]), _arg(n.args[1]))}")
                val_map[n] = vname
            elif t == "aten.pow.Tensor_Scalar":
                ax = _arg(n.args[0])
                lines.append(f"    {vname} = ({ax}) * ({ax})")
                val_map[n] = vname
            elif t in _SCALAR_RIGHT_OPS:
                lines.append(f"    {vname} = {_SCALAR_RIGHT_OPS[t](_arg(n.args[0]), _arg(n.args[1]))}")
                val_map[n] = vname
            else:
                op = _BIN_OPS[t]
                lines.append(f"    {vname} = {_arg(n.args[0])} {op} {_arg(n.args[1])}")
                val_map[n] = vname
        lines.append(f"    tl.store(out_ptr + re[:, None] * (K * D) + pid_k * D + rd[None, :], {val_map[out_node]}, mask=mask)")
        lines.append("")

        bd = min(64, triton.next_power_of_2(D))
        be = 32 if bd >= 64 else 64
        in_args = ", ".join(f"x{i}" for i in range(len(real_inputs)))
        cont_args = ", ".join(f"x{i}.contiguous()" for i in range(len(real_inputs)))
        lines.append(f"def {wname}({in_args}):")
        lines.append(f"    out = torch.empty({final_shp}, device=x0.device, dtype=torch.float32)")
        lines.append(f"    grid = (({E} + {be - 1}) // {be}, {K}, ({D} + {bd - 1}) // {bd})")
        lines.append(f"    {kname}[grid]({cont_args}, out, {E}, K={K}, D={D}, BLOCK_E={be}, BLOCK_D={bd}, num_warps=4)")
        lines.append("    return out")
        lines.append("")
        dead_idx_nodes = [dn for info in idx_sel_map.values() for dn in info[3]]
        replacements.append((cl, real_inputs, out_node, wname, insert_before_node, dead_idx_nodes))

    if not replacements:
        return 0, 0

    fd, mod_path = tempfile.mkstemp(prefix="triton_3d_fuse_", suffix=".py")
    os.close(fd)
    with open(mod_path, "w") as f:
        f.write("\n".join(lines))
    mod = _load_temp_module("triton_3d_fuse_kernels", mod_path)

    remap: dict[torch.fx.Node, torch.fx.Node] = {}
    emitted: list[tuple[list[torch.fx.Node], list[torch.fx.Node]]] = []
    for cl, real_inputs, out_node, wname, insert_before_node, dead_idx_nodes in replacements:
        if insert_before_node.graph is not gm.graph:
            continue
        fn = getattr(mod, wname)
        mapped_inputs = tuple(remap.get(x, x) for x in real_inputs)
        cur_order = {n: i for i, n in enumerate(gm.graph.nodes)}
        ins_pos = cur_order.get(insert_before_node, -1)
        if ins_pos < 0 or any(isinstance(x, torch.fx.Node) and cur_order.get(x, ins_pos) >= ins_pos for x in mapped_inputs):
            continue
        if len(cl) == 3 and len(mapped_inputs) == 1 and {_tname(x) for x in cl} <= {"aten.lt.Scalar", "aten.add.Scalar", "triton_add", "aten.where.self"}:
            for x in cl:
                if _tname(x) in ("aten.add.Scalar", "triton_add") and len(x.args) >= 2 and isinstance(x.args[1], int):
                    fn._wrap_n = int(x.args[1])
        with gm.graph.inserting_before(insert_before_node):
            new_node = gm.graph.call_function(fn, args=mapped_inputs)
            new_node.meta["val"] = out_node.meta.get("val")
        out_node.replace_all_uses_with(new_node)
        remap[out_node] = new_node
        emitted.append((cl, dead_idx_nodes))
    for cl, dead_idx_nodes in emitted:
        for n in reversed(cl):
            if len(n.users) == 0:
                gm.graph.erase_node(n)
        for dn in dead_idx_nodes:
            if dn.graph is gm.graph and len(dn.users) == 0:
                gm.graph.erase_node(dn)

    return len(emitted), total_ops


def _fuse_mm_add_to_addmm(gm: torch.fx.GraphModule) -> int:
    """Fuse ``add(mm(a, b), c)`` / ``add(c, mm(a, b))`` into ``aten.addmm(c, a, b)`` when safe and faster."""
    fused = 0
    for n in list(gm.graph.nodes):
        if n.op != "call_function" or _tname(n) not in ("aten.add.Tensor", "triton_add") or n.kwargs:
            continue
        if len(n.args) != 2 or not all(isinstance(x, torch.fx.Node) for x in n.args):
            continue
        out_shp = _shape(n)
        out_dt = _dtype(n)
        if out_shp is None or len(out_shp) != 2 or out_dt != torch.float32:
            continue
        M, N = out_shp
        mm_node = None
        c_node = None
        for idx in (0, 1):
            cand = n.args[idx]
            other = n.args[1 - idx]
            if _tname(cand) == "aten.mm.default" and not cand.kwargs and len(cand.users) == 1:
                mm_node = cand
                c_node = other
                break
        if mm_node is None or c_node is None or len(mm_node.args) != 2:
            continue
        a_node, b_node = mm_node.args
        if not (isinstance(a_node, torch.fx.Node) and isinstance(b_node, torch.fx.Node)):
            continue
        ashp, bshp, cshp = _shape(a_node), _shape(b_node), _shape(c_node)
        if (
            _dtype(a_node) != torch.float32
            or _dtype(b_node) != torch.float32
            or _dtype(c_node) != torch.float32
            or ashp is None
            or bshp is None
            or cshp is None
            or len(ashp) != 2
            or len(bshp) != 2
            or len(cshp) > 2
        ):
            continue
        # Keep skinny-K N==1 mm for triton_splitk_mm
        if bshp[1] == 1 and ashp[1] >= 4096 and ashp[0] <= 256:
            continue
        # Check broadcast compatibility of c into (M, N)
        pad_c = (1,) * (2 - len(cshp)) + cshp
        if not ((pad_c[0] in (1, M)) and (pad_c[1] in (1, N))):
            continue
        with gm.graph.inserting_after(n):
            addmm_node = gm.graph.call_function(torch.ops.aten.addmm.default, args=(c_node, a_node, b_node))
            addmm_node.meta["val"] = n.meta.get("val")
        n.replace_all_uses_with(addmm_node)
        gm.graph.erase_node(n)
        if len(mm_node.users) == 0:
            gm.graph.erase_node(mm_node)
        fused += 1
    return fused


_CSE_PURE_OPS = frozenset({
    "aten._to_copy.default",
    "aten.sort.stable",
    "aten.sort.default",
    "aten.argsort.default",
    "aten.argsort.stable",
    "aten.searchsorted.Tensor",
    "aten.cumsum.default",
    "aten.arange.start_step",
    "aten.arange.default",
    "operator.getitem",
})


def _freeze_arg(v):
    if isinstance(v, torch.fx.Node):
        return ("N", id(v))
    if isinstance(v, (list, tuple)):
        return tuple(_freeze_arg(x) for x in v)
    if isinstance(v, dict):
        return tuple(sorted((k, _freeze_arg(val)) for k, val in v.items()))
    return v


def _eliminate_noop_tocopy(gm: torch.fx.GraphModule) -> int:
    removed = 0
    for n in list(gm.graph.nodes):
        if n.op != "call_function" or _tname(n) not in ("aten._to_copy.default", "aten.clone.default"):
            continue
        if len(n.args) != 1 or not isinstance(n.args[0], torch.fx.Node):
            continue
        if n.kwargs.get("layout") not in (None, torch.strided):
            continue
        if n.kwargs.get("pin_memory") not in (None, False):
            continue
        if any(
            u.op == "call_function" and (str(u.target).endswith("_") or ".out" in str(u.target))
            for u in n.users
        ):
            continue
        x = n.args[0]
        xv = x.meta.get("val")
        nv = n.meta.get("val")
        if not (torch.is_tensor(xv) and torch.is_tensor(nv)):
            continue
        if xv.dtype != nv.dtype or xv.device != nv.device or xv.shape != nv.shape:
            continue
        mf = n.kwargs.get("memory_format")
        if xv.is_contiguous() or (mf in (None, torch.preserve_format) and xv.stride() == nv.stride()):
            n.replace_all_uses_with(x)
            gm.graph.erase_node(n)
            removed += 1
            continue
        # Rule B: contiguous-only copy whose all consumers are stride-agnostic 2-tensor Triton binops (ndim <= 4)
        if n.users and all(
            u.op == "call_function"
            and _tname(u) in ("triton_add", "triton_sub", "triton_mul", "triton_div")
            and not u.kwargs
            and len(u.args) == 2
            and isinstance(u.args[0], torch.fx.Node)
            and isinstance(u.args[1], torch.fx.Node)
            and torch.is_tensor(u.meta.get("val"))
            and u.meta["val"].ndim <= 4
            for u in n.users
        ):
            n.replace_all_uses_with(x)
            gm.graph.erase_node(n)
            removed += 1
    return removed


def _eliminate_size1_sum_pass(gm: torch.fx.GraphModule) -> int:
    """Rule C: eliminate ``sum.dim_IntList`` over size-1 dimensions (0-kernel squeeze or passthrough)."""
    removed = 0
    for n in list(gm.graph.nodes):
        if n.op != "call_function" or _tname(n) != "aten.sum.dim_IntList" or n.kwargs or len(n.args) < 2:
            continue
        x = n.args[0]
        dims = n.args[1]
        if not isinstance(x, torch.fx.Node) or not isinstance(dims, (list, tuple)) or len(dims) == 0:
            continue
        xv = x.meta.get("val")
        nv = n.meta.get("val")
        if not (torch.is_tensor(xv) and torch.is_tensor(nv)) or xv.dtype != nv.dtype:
            continue
        norm_dims = [int(d) + xv.ndim if int(d) < 0 else int(d) for d in dims]
        if len(set(norm_dims)) != len(norm_dims):
            continue
        if not all(0 <= d < xv.ndim and xv.shape[d] == 1 for d in norm_dims):
            continue
        keepdim = bool(n.args[2]) if len(n.args) >= 3 else False
        if keepdim:
            n.replace_all_uses_with(x)
        else:
            with gm.graph.inserting_before(n):
                sq = gm.graph.call_function(torch.ops.aten.squeeze.dims, args=(x, sorted(norm_dims)))
                sq.meta["val"] = nv
            n.replace_all_uses_with(sq)
        gm.graph.erase_node(n)
        removed += 1
    return removed


def _eliminate_noop_select_backward(gm: torch.fx.GraphModule) -> int:
    """Replace ``select_backward(g, shp, dim, 0)`` with ``unsqueeze(g, dim)`` when ``shp[dim] == 1``."""
    replaced = 0
    for n in list(gm.graph.nodes):
        if n.op != "call_function" or _tname(n) != "aten.select_backward.default" or n.kwargs or len(n.args) != 4:
            continue
        g, shp, dim, idx = n.args
        if not (isinstance(g, torch.fx.Node) and isinstance(shp, (list, tuple)) and isinstance(dim, int) and isinstance(idx, int)):
            continue
        d = dim if dim >= 0 else dim + len(shp)
        if 0 <= d < len(shp) and int(shp[d]) == 1 and idx == 0:
            with gm.graph.inserting_before(n):
                un = gm.graph.call_function(torch.ops.aten.unsqueeze.default, args=(g, d))
                un.meta["val"] = n.meta.get("val")
            n.replace_all_uses_with(un)
            gm.graph.erase_node(n)
            replaced += 1
    return replaced


def _cse_pure_pass(gm: torch.fx.GraphModule) -> int:
    seen: dict[tuple, torch.fx.Node] = {}
    removed = 0
    for n in list(gm.graph.nodes):
        if n.op != "call_function":
            continue
        t = _tname(n)
        if t not in _CSE_PURE_OPS:
            continue
        try:
            if t in ("aten.sort.stable", "aten.sort.default", "aten.argsort.default", "aten.argsort.stable"):
                x_node = n.args[0]
                ndim = len(x_node.meta["val"].shape) if isinstance(x_node, torch.fx.Node) and hasattr(x_node.meta.get("val"), "shape") else 1
                dim = int(n.args[1]) if len(n.args) > 1 else int(n.kwargs.get("dim", -1))
                if ndim > 0:
                    dim = dim % ndim
                desc = bool(n.args[2]) if len(n.args) > 2 else bool(n.kwargs.get("descending", False))
                stable = bool(n.kwargs.get("stable", "stable" in t))
                key = ("aten.sort", _freeze_arg(x_node), dim, desc, stable)
            else:
                key = (t, _freeze_arg(n.args), _freeze_arg(n.kwargs))
            hash(key)
        except TypeError:
            continue
        prev = seen.get(key)
        if prev is not None and prev.graph is gm.graph:
            n.replace_all_uses_with(prev)
            gm.graph.erase_node(n)
            removed += 1
        else:
            seen[key] = n
    return removed


def _dce_pure_pass(gm: torch.fx.GraphModule) -> int:
    """Erase dead pure view/compute nodes (e.g., unused detach.default from make_fx)."""
    erased = 0
    pure_ops = _COMPUTE_OPS | set(_CMP_OPS) | set(_TERNARY_OPS) | _PASS_VIEW_OPS | {
        "aten.slice_backward.default",
        "aten.select_backward.default",
    }
    changed = True
    while changed:
        changed = False
        for n in reversed(list(gm.graph.nodes)):
            if n.op == "call_function" and len(n.users) == 0 and _tname(n) in pure_ops:
                gm.graph.erase_node(n)
                erased += 1
                changed = True
    return erased


def _fuse_select_backward_to_stack(gm: torch.fx.GraphModule) -> int:
    """Replace complementary ``add(select_backward(...), ...)`` trees with ``torch.stack``."""
    def _collect_selb(node: torch.fx.Node, out_shp: tuple[int, ...], dim: int, dt: torch.dtype, roots: set):
        t = _tname(node)
        if t == "aten.select_backward.default" and not node.kwargs and len(node.args) >= 4:
            inp, shp, d, idx = node.args[:4]
            if (
                isinstance(inp, torch.fx.Node)
                and tuple(shp) == out_shp
                and (int(d) % len(out_shp)) == dim
                and _dtype(inp) == dt
                and _shape(inp) is not None
            ):
                ii = int(idx)
                if ii < 0:
                    ii += out_shp[dim]
                roots.add(node)
                return [(ii, inp)]
            return None
        if t in ("aten.add.Tensor", "triton_add") and not node.kwargs and len(node.args) == 2:
            a, b = node.args
            if not (isinstance(a, torch.fx.Node) and isinstance(b, torch.fx.Node)):
                return None
            if len(a.users) != 1 or len(b.users) != 1:
                return None
            la = _collect_selb(a, out_shp, dim, dt, roots)
            lb = _collect_selb(b, out_shp, dim, dt, roots)
            if la is None or lb is None:
                return None
            roots.add(node)
            return la + lb
        return None

    replaced = 0
    for n in list(gm.graph.nodes):
        if n.op != "call_function" or _tname(n) not in ("aten.add.Tensor", "triton_add") or n.kwargs:
            continue
        if len(n.args) != 2 or not all(isinstance(a, torch.fx.Node) for a in n.args):
            continue
        out_shp = _shape(n)
        dt = _dtype(n)
        if out_shp is None or dt is None:
            continue
        cur = n.args[0]
        while _tname(cur) in ("aten.add.Tensor", "triton_add") and cur.args and isinstance(cur.args[0], torch.fx.Node):
            cur = cur.args[0]
        if _tname(cur) != "aten.select_backward.default" or len(cur.args) < 4:
            continue
        dim = int(cur.args[2]) % len(out_shp)
        roots: set[torch.fx.Node] = set()
        leaves = _collect_selb(n, out_shp, dim, dt, roots)
        if not leaves or len(leaves) != out_shp[dim]:
            continue
        leaves.sort(key=lambda x: x[0])
        if [x[0] for x in leaves] != list(range(out_shp[dim])):
            continue
        stack_inputs = [x[1] for x in leaves]
        with gm.graph.inserting_after(n):
            st_node = gm.graph.call_function(torch.ops.aten.stack.default, args=(stack_inputs, dim))
            st_node.meta["val"] = n.meta.get("val")
        n.replace_all_uses_with(st_node)
        roots.add(n)
        for rn in reversed(list(gm.graph.nodes)):
            if rn in roots and len(rn.users) == 0:
                gm.graph.erase_node(rn)
        replaced += 1
    return replaced


def _fuse_slice_backward_to_cat(gm: torch.fx.GraphModule) -> int:
    """Replace complementary ``add(slice_backward(...), ...)`` trees with ``torch.cat``."""
    def _collect_sb(node: torch.fx.Node, out_shp: tuple[int, ...], dim: int, dt: torch.dtype, roots: set) -> list[tuple[int, int, torch.fx.Node]] | None:
        t = _tname(node)
        if t == "aten.slice_backward.default" and not node.kwargs and len(node.args) >= 6:
            inp, shp, d, start, end, step = node.args[:6]
            if (
                isinstance(inp, torch.fx.Node)
                and tuple(shp) == out_shp
                and (int(d) % len(out_shp)) == dim
                and int(step) == 1
                and _dtype(inp) == dt
                and _shape(inp) is not None
            ):
                fd = out_shp[dim]
                st = max(0, min(int(start), fd)) if int(start) >= 0 else max(0, fd + int(start))
                en = max(0, min(int(end), fd)) if int(end) >= 0 else max(0, fd + int(end))
                roots.add(node)
                return [(st, en, inp)]
            return None
        if t in ("aten.add.Tensor", "triton_add") and not node.kwargs and len(node.args) == 2:
            a, b = node.args
            if not (isinstance(a, torch.fx.Node) and isinstance(b, torch.fx.Node)):
                return None
            if len(a.users) != 1 or len(b.users) != 1:
                return None
            la = _collect_sb(a, out_shp, dim, dt, roots)
            lb = _collect_sb(b, out_shp, dim, dt, roots)
            if la is None or lb is None:
                return None
            roots.add(node)
            return la + lb
        return None

    replaced = 0
    for n in list(gm.graph.nodes):
        if n.op != "call_function" or _tname(n) not in ("aten.add.Tensor", "triton_add") or n.kwargs:
            continue
        if len(n.args) != 2 or not all(isinstance(a, torch.fx.Node) for a in n.args):
            continue
        out_shp = _shape(n)
        dt = _dtype(n)
        if out_shp is None or dt is None:
            continue
        cur = n.args[0]
        while _tname(cur) in ("aten.add.Tensor", "triton_add") and cur.args and isinstance(cur.args[0], torch.fx.Node):
            cur = cur.args[0]
        if _tname(cur) != "aten.slice_backward.default" or len(cur.args) < 6:
            continue
        dim = int(cur.args[2]) % len(out_shp)
        roots: set[torch.fx.Node] = set()
        leaves = _collect_sb(n, out_shp, dim, dt, roots)
        if not leaves or len(leaves) < 2:
            continue
        leaves.sort(key=lambda x: x[0])
        full_d = out_shp[dim]
        if leaves[0][0] != 0 or leaves[-1][1] != full_d:
            continue
        if any(leaves[i][1] != leaves[i + 1][0] for i in range(len(leaves) - 1)):
            continue
        cat_inputs = [x[2] for x in leaves]
        with gm.graph.inserting_after(n):
            cat_node = gm.graph.call_function(torch.ops.aten.cat.default, args=(cat_inputs, dim))
            cat_node.meta["val"] = n.meta.get("val")
        n.replace_all_uses_with(cat_node)
        roots.add(n)
        for rn in reversed(list(gm.graph.nodes)):
            if rn in roots and len(rn.users) == 0:
                gm.graph.erase_node(rn)
        replaced += 1
    return replaced


def _bcast_mode(ashp: tuple[int, ...], out_shp: tuple[int, ...], ne: int):
    """Return ('same',), ('scalar',), ('tail', span), ('head', div), or ('span', div, span) if contiguous broadcastable."""
    ane = _numel(ashp)
    if ane is None:
        return None
    if ane == ne:
        return ("same",)
    if ane == 1:
        return ("scalar",)
    if len(ashp) > len(out_shp):
        return None
    pad_a = (1,) * (len(out_shp) - len(ashp)) + ashp
    if any(p != o and p != 1 for p, o in zip(pad_a, out_shp)):
        return None
    non1 = [i for i, p in enumerate(pad_a) if p != 1]
    if not non1:
        return ("scalar",)
    l, r = non1[0], non1[-1] + 1
    if non1 != list(range(l, r)):
        return None
    span = _numel(out_shp[l:r])
    div = _numel(out_shp[r:])
    if span is None or div is None:
        return None
    if r == len(out_shp):
        return ("tail", span)
    if l == 0:
        return ("head", div)
    return ("span", div, span)


def _nd_stride_expr(ashp: tuple[int, ...], astr: tuple[int, ...], out_shp: tuple[int, ...]) -> str | None:
    """Return Triton offset expression in terms of `offs` for a non-contiguous input broadcastable to `out_shp`."""
    if len(ashp) > len(out_shp):
        return None
    pad_sh = (1,) * (len(out_shp) - len(ashp)) + ashp
    pad_st = (0,) * (len(out_shp) - len(ashp)) + astr
    if any(p != o and p != 1 for p, o in zip(pad_sh, out_shp)):
        return None
    # Effective non-1 output dims
    terms = []
    rem_prod = 1
    for o, p, s in reversed(list(zip(out_shp, pad_sh, pad_st))):
        if o == 1:
            continue
        if p == o and s != 0:
            coord = f"(offs // {rem_prod})" if rem_prod > 1 else "offs"
            if rem_prod * o < (_numel(out_shp) or 0):
                coord = f"({coord} % {o})"
            terms.append(f"{coord} * {s}" if s != 1 else coord)
        rem_prod *= o
    if not terms:
        return "0"
    if len(terms) > 3:
        return None
    return " + ".join(reversed(terms))


def _canonical_perm(shp: tuple[int, ...], stride: tuple[int, ...]) -> tuple[int, ...] | None:
    """Return permutation putting dense non-overlapping tensor in contiguous storage order, or None."""
    if len(shp) != len(stride) or len(shp) == 0:
        return None
    active = sorted((d for d in range(len(shp)) if shp[d] > 1), key=lambda d: stride[d])
    expected = 1
    for d in active:
        if stride[d] != expected:
            return None
        expected *= shp[d]
    units = [d for d in range(len(shp)) if shp[d] == 1]
    return tuple(active[::-1] + units)


def _fuse_1d_elemwise_pass(
    gm: torch.fx.GraphModule,
    min_numel: int = 512,
    min_ops: int = 2,
    allow_bcast: bool = True,
) -> tuple[int, int]:
    """Fuse contiguous float32/int64 elementwise DAGs (1D-4D, with views, strides & broadcasts) into 1D Triton kernels."""
    nodes = list(gm.graph.nodes)
    node_to_cluster: dict[torch.fx.Node, int] = {}
    clusters: list[tuple[tuple[int, ...], int, list[torch.fx.Node]]] = []
    elem_ops = (_COMPUTE_OPS | set(_CMP_OPS) | set(_TERNARY_OPS) | set(_BINARY_FN_OPS) | set(_SCALAR_RIGHT_OPS) | {_CAST_F32_OP}) if allow_bcast else (_COMPUTE_OPS | set(_BINARY_FN_OPS))

    def _is_f32_cast(node: torch.fx.Node) -> bool:
        if _tname(node) != _CAST_F32_OP or len(node.args) != 1 or not isinstance(node.args[0], torch.fx.Node):
            return False
        if node.kwargs.get("dtype") != torch.float32 or node.kwargs.get("device") is not None:
            return False
        if not set(node.kwargs.keys()).issubset({"dtype", "layout", "device", "pin_memory", "memory_format"}):
            return False
        return _dtype(node.args[0]) in (torch.bfloat16, torch.float16, torch.float32)

    def _merge_clusters(cids: list[int]) -> int:
        keep = min(cids)
        for cid in sorted(cids):
            if cid == keep:
                continue
            for mn in clusters[cid][2]:
                node_to_cluster[mn] = keep
            clusters[keep][2].extend(clusters[cid][2])
            clusters[cid][2].clear()
        return keep

    for n in nodes:
        t = _tname(n)
        if t not in elem_ops and t not in _PASS_VIEW_OPS:
            continue
        nv = n.meta.get("val")
        shp = _shape(n)
        dt = _dtype(n)
        ne = _numel(shp)
        if t == _CAST_F32_OP:
            if not _is_f32_cast(n):
                continue
        elif t == "aten.pow.Tensor_Scalar":
            if n.kwargs or len(n.args) != 2 or isinstance(n.args[1], torch.fx.Node) or float(n.args[1]) != 2.0:
                continue
        elif n.kwargs:
            continue
        if allow_bcast:
            allowed_dt = (torch.float32, torch.int64, torch.bool) if (t in _CMP_OPS or t in _PASS_VIEW_OPS or t in _TERNARY_OPS or t in _BIN_OPS) else (torch.float32,)
        else:
            allowed_dt = (torch.float32, torch.bool) if (t in _CMP_OPS or t in _PASS_VIEW_OPS) else (torch.float32,)
        nv_contig = nv.is_contiguous() if torch.is_tensor(nv) else False
        nv_perm = None
        if torch.is_tensor(nv) and not nv_contig and shp is not None:
            nv_perm = _canonical_perm(shp, tuple(int(s) for s in nv.stride()))
            # Verify permute(nv_perm) is contiguous/1D-viewable without copy
            if nv_perm is not None:
                p_shp = tuple(shp[d] for d in nv_perm)
                p_str = tuple(int(nv.stride()[d]) for d in nv_perm)
                if _nd_stride_expr(p_shp, p_str, p_shp) is None:
                    nv_perm = None
        if (
            dt not in allowed_dt
            or shp is None
            or ne is None
            or ne < min_numel
            or not torch.is_tensor(nv)
            or (not nv_contig and (nv_perm is None or t in _PASS_VIEW_OPS))
        ):
            continue

        if t in _PASS_VIEW_OPS:
            src = n.args[0] if n.args else None
            if not isinstance(src, torch.fx.Node) or src not in node_to_cluster:
                continue
            sv = src.meta.get("val")
            if not torch.is_tensor(sv) or not sv.is_contiguous() or _numel(_shape(src)) != ne:
                continue
            cid = node_to_cluster[src]
            if clusters[cid][1] == ne:
                clusters[cid][2].append(n)
                node_to_cluster[n] = cid
            continue

        ok = True
        parent_cids = []
        # For cmp ops, operands share dtype with each other (float32 or int64); for others, match output dtype (except where cond).
        cmp_dt = _dtype(n.args[0]) if (t in _CMP_OPS and isinstance(n.args[0], torch.fx.Node)) else dt
        for ai, a in enumerate(n.args):
            if isinstance(a, torch.fx.Node):
                av = a.meta.get("val")
                ashp = _shape(a)
                adt = _dtype(a)
                is_cond = (t in _TERNARY_OPS and ai == 0)
                if t == _CAST_F32_OP:
                    exp_dts = (torch.bfloat16, torch.float16, torch.float32)
                elif is_cond:
                    exp_dts = (torch.bool,)
                elif t in _CMP_OPS:
                    exp_dts = (cmp_dt,) if cmp_dt in (torch.float32, torch.int64) else (torch.float32,)
                else:
                    exp_dts = (dt,)
                if adt not in exp_dts or ashp is None or not torch.is_tensor(av):
                    ok = False
                    break
                if av.is_contiguous():
                    if allow_bcast:
                        bm = _bcast_mode(ashp, shp, ne)
                        if bm is None:
                            ok = False
                            break
                        is_same = (bm[0] == "same")
                    else:
                        if ashp != shp:
                            ok = False
                            break
                        is_same = True
                else:
                    if (not allow_bcast and ashp != shp) or _nd_stride_expr(ashp, tuple(int(s) for s in av.stride()), shp) is None:
                        ok = False
                        break
                    is_same = (nv_perm is not None and ashp == shp and _canonical_perm(ashp, tuple(int(s) for s in av.stride())) == nv_perm)
                if is_same and a in node_to_cluster:
                    cid = node_to_cluster[a]
                    c_perm = clusters[cid][3] if len(clusters[cid]) > 3 else None
                    if clusters[cid][1] == ne and c_perm == nv_perm and (nv_contig or clusters[cid][0] == shp) and cid not in parent_cids:
                        parent_cids.append(cid)
            elif not isinstance(a, (int, float, bool)):
                ok = False
                break
        if not ok:
            continue

        if parent_cids:
            keep = _merge_clusters(parent_cids) if len(parent_cids) > 1 else parent_cids[0]
            clusters[keep][2].append(n)
            node_to_cluster[n] = keep
        else:
            cid = len(clusters)
            clusters.append((shp, ne, [n], nv_perm))
            node_to_cluster[n] = cid

    topo_pos = {n: i for i, n in enumerate(nodes)}
    valid = []
    locked: set[torch.fx.Node] = set()

    def _has_idx_sel_in(ins: list[torch.fx.Node], ne: int) -> bool:
        for a in ins:
            xs = _shape(a)
            if xs is not None and len(xs) >= 1 and xs[0] >= 16384 and ne % xs[0] == 0:
                if _unwrap_index_select(a, xs[0], ne // xs[0]) is not None:
                    return True
        return False

    def _try_add_cluster(sub_cl: list[torch.fx.Node], out_shp: tuple[int, ...], ne: int, cl_perm: tuple[int, ...] | None) -> None:
        sub_set = set(sub_cl)
        ext_outs = [n for n in sub_cl if any(u not in sub_set for u in n.users)]
        if not ext_outs or not any(_tname(eo) in elem_ops or _dtype(eo) == torch.float32 for eo in ext_outs):
            return
        if cl_perm is not None and not all(
            _shape(eo) == out_shp and _canonical_perm(out_shp, tuple(int(s) for s in eo.meta["val"].stride())) == cl_perm
            for eo in ext_outs
        ):
            return
        ext_ins = []
        seen_in = set()
        for n in sub_cl:
            if _tname(n) in elem_ops or _tname(n) in _PASS_VIEW_OPS:
                for a in n.args:
                    if isinstance(a, torch.fx.Node) and a not in sub_set and a not in seen_in:
                        seen_in.add(a)
                        ext_ins.append(a)
        n_comp = sum(1 for x in sub_cl if _tname(x) in elem_ops)
        if n_comp < min_ops and not (n_comp == 1 and _has_idx_sel_in(ext_ins, ne)):
            return
        min_user_pos = min(topo_pos[u] for eo in ext_outs for u in eo.users if u not in sub_set)
        max_in_pos = max((topo_pos[a] for a in ext_ins), default=-1)
        if max_in_pos >= min_user_pos and len(ext_outs) <= 8 and len(ext_ins) <= 22:
            if _hoist_inputs_before(gm, nodes, topo_pos, ext_ins, sub_set, locked, nodes[min_user_pos], min_user_pos):
                min_user_pos = min(topo_pos[u] for eo in ext_outs for u in eo.users if u not in sub_set)
                max_in_pos = max((topo_pos[a] for a in ext_ins), default=-1)
        if len(ext_outs) <= 8 and len(ext_ins) <= 22 and max_in_pos < min_user_pos:
            valid.append((out_shp, ne, sub_cl, ext_outs, nodes[min_user_pos], cl_perm))
            locked.update(sub_cl)
            locked.add(nodes[min_user_pos])
        elif len(sub_cl) >= 4:
            mid = len(sub_cl) // 2
            _try_add_cluster(sub_cl[:mid], out_shp, ne, cl_perm)
            _try_add_cluster(sub_cl[mid:], out_shp, ne, cl_perm)

    # Horizontal sibling merge: merge nearby independent 1D contiguous clusters sharing a full-size input.
    def _merge_sibling_clusters() -> None:
        from collections import defaultdict
        elig: dict[int, tuple[tuple[int, ...], int, set[torch.fx.Node], int, int]] = {}
        in_index: dict[tuple[torch.fx.Node, int], list[int]] = defaultdict(list)
        for cid, (c_shp, c_ne, c_cl, c_perm) in enumerate(clusters):
            if not c_cl or c_ne < 65536 or c_perm is not None:
                continue
            if sum(1 for x in c_cl if _tname(x) in elem_ops) == 0:
                continue
            if not all(torch.is_tensor(x.meta.get("val")) and x.meta["val"].is_contiguous() for x in c_cl):
                continue
            c_set = set(c_cl)
            p_min = min(topo_pos[x] for x in c_cl)
            p_max = max(topo_pos[x] for x in c_cl)
            f_ins = {
                a for x in c_cl for a in x.args
                if isinstance(a, torch.fx.Node) and a not in c_set and _numel(_shape(a)) == c_ne
            }
            if not f_ins:
                continue
            elig[cid] = (c_shp, c_ne, f_ins, p_min, p_max)
            for a in f_ins:
                in_index[(a, c_ne)].append(cid)

        def _reaches(src_nodes: list[torch.fx.Node], dst_set: set[torch.fx.Node], hi_pos: int) -> bool:
            q = list(src_nodes)
            seen = set(q)
            while q:
                cur = q.pop()
                for u in cur.users:
                    if u in dst_set:
                        return True
                    if u not in seen and topo_pos.get(u, hi_pos + 1) <= hi_pos:
                        seen.add(u)
                        q.append(u)
            return False

        cand_pairs: list[tuple[int, int, int]] = []
        seen_pairs: set[tuple[int, int]] = set()
        for (_, c_ne), cids in sorted(in_index.items(), key=lambda kv: -kv[0][1]):
            if len(cids) < 2:
                continue
            for i in range(len(cids)):
                for j in range(i + 1, len(cids)):
                    c1, c2 = cids[i], cids[j]
                    if c1 > c2:
                        c1, c2 = c2, c1
                    if (c1, c2) not in seen_pairs:
                        seen_pairs.add((c1, c2))
                        cand_pairs.append((c_ne, c1, c2))

        for _, c1, c2 in cand_pairs:
            if c1 not in elig or c2 not in elig:
                continue
            shp1, ne1, ins1, min1, max1 = elig[c1]
            shp2, ne2, ins2, min2, max2 = elig[c2]
            if shp1 != shp2 or ne1 != ne2:
                continue
            lo_p, hi_p = min(min1, min2), max(max1, max2)
            if hi_p - lo_p > 64:
                continue
            cl1, cl2 = clusters[c1][2], clusters[c2][2]
            if not cl1 or not cl2:
                continue
            s1, s2 = set(cl1), set(cl2)
            if _reaches(cl1, s2, hi_p) or _reaches(cl2, s1, hi_p):
                continue
            m_cl = cl1 + cl2
            m_set = s1 | s2
            m_outs = [x for x in m_cl if any(u not in m_set for u in x.users)]
            if not (1 <= len(m_outs) <= 4):
                continue
            m_ins = {
                a for x in m_cl if _tname(x) in elem_ops or _tname(x) in _PASS_VIEW_OPS
                for a in x.args if isinstance(a, torch.fx.Node) and a not in m_set
            }
            if len(m_ins) > 16:
                continue
            min_u = min(topo_pos[u] for eo in m_outs for u in eo.users if u not in m_set)
            max_i = max((topo_pos[a] for a in m_ins), default=-1)
            if max_i >= min_u:
                continue
            keep = _merge_clusters([c1, c2])
            drop = c2 if keep == c1 else c1
            elig.pop(drop, None)
            elig[keep] = (shp1, ne1, ins1 | ins2, lo_p, hi_p)

    _merge_sibling_clusters()

    for out_shp, ne, cl, cl_perm in clusters:
        n_comp = sum(1 for x in cl if _tname(x) in elem_ops)
        if n_comp == 0:
            continue
        cl.sort(key=lambda x: topo_pos[x])
        _try_add_cluster(cl, out_shp, ne, cl_perm)

    if not valid:
        return 0, 0

    import operator
    lines = ["import torch, triton", "import triton.language as tl", ""]
    replacements = []
    total_ops = 0

    for idx, (out_shp, ne, cl, ext_outs, insert_before_node, cl_perm) in enumerate(valid):
        cl_set = set(cl)
        ext_inputs: list[tuple[torch.fx.Node, tuple]] = []
        ext_map: dict[torch.fx.Node, str] = {}
        ref_shp = out_shp
        perm_ref_shp = tuple(out_shp[d] for d in cl_perm) if cl_perm is not None else None
        bcast_fail = False
        for n in cl:
            if _tname(n) in elem_ops or _tname(n) in _PASS_VIEW_OPS:
                s_n = _shape(n)
                if s_n is not None:
                    ref_shp = s_n
                for a in n.args:
                    if isinstance(a, torch.fx.Node) and a not in cl_set and a not in ext_map:
                        av = a.meta.get("val")
                        if cl_perm is not None:
                            ashp = _shape(a)
                            if not torch.is_tensor(av) or ashp is None:
                                bcast_fail = True
                                break
                            astr = tuple(int(s) for s in av.stride())
                            if _numel(ashp) == 1:
                                bm = ("scalar",)
                            elif ashp == out_shp and _canonical_perm(ashp, astr) == cl_perm:
                                bm = ("perm_linear", cl_perm)
                            elif ashp == out_shp:
                                p_str = tuple(astr[d] for d in cl_perm)
                                expr = _nd_stride_expr(perm_ref_shp, p_str, perm_ref_shp)
                                if expr is None:
                                    bcast_fail = True
                                    break
                                bm = ("perm_expr", cl_perm, expr)
                            elif len(ashp) <= len(out_shp):
                                pad_a = (1,) * (len(out_shp) - len(ashp)) + ashp
                                pad_s = (0,) * (len(out_shp) - len(ashp)) + astr
                                if any(da != do and da != 1 for da, do in zip(pad_a, out_shp)):
                                    bcast_fail = True
                                    break
                                p_str = tuple(0 if pad_a[d] == 1 else pad_s[d] for d in cl_perm)
                                expr = _nd_stride_expr(perm_ref_shp, p_str, perm_ref_shp)
                                if expr is None:
                                    bcast_fail = True
                                    break
                                bm = ("perm_bcast", cl_perm, len(out_shp) - len(ashp), expr)
                            else:
                                bcast_fail = True
                                break
                        elif torch.is_tensor(av) and not av.is_contiguous():
                            expr = _nd_stride_expr(_shape(a), tuple(int(s) for s in av.stride()), ref_shp)
                            if expr is None:
                                bcast_fail = True
                                break
                            bm = ("scalar",) if expr == "0" else ("expr", expr)
                        else:
                            bm = _bcast_mode(_shape(a), ref_shp, ne)
                            if bm is None:
                                bcast_fail = True
                                break
                        ext_map[a] = f"in{len(ext_inputs)}"
                        ext_inputs.append((a, bm))
                if bcast_fail:
                    break
        if bcast_fail or not ext_inputs or len(ext_inputs) > 22:
            continue

        idx_sel_map: dict[torch.fx.Node, tuple[torch.fx.Node, torch.fx.Node, int, list[torch.fx.Node]]] = {}
        real_inputs: list[torch.fx.Node] = []
        real_map: dict[torch.fx.Node, str] = {}
        for x, bm in ext_inputs:
            unwrapped = None
            if bm[0] in ("same", "head"):
                xs = _shape(x)
                if xs is not None and len(xs) >= 1 and xs[0] >= 16384 and ne % xs[0] == 0:
                    unwrapped = _unwrap_index_select(x, xs[0], ne // xs[0])
            if unwrapped is not None and len(real_inputs) + 2 <= 24:
                base, idx_n, d_base, _ = unwrapped
                idx_sel_map[x] = unwrapped
                for rn in (base, idx_n):
                    if rn not in real_map:
                        real_map[rn] = f"in{len(real_inputs)}"
                        real_inputs.append(rn)
            else:
                if x not in real_map:
                    real_map[x] = f"in{len(real_inputs)}"
                    real_inputs.append(x)

        total_ops += sum(1 for x in cl if _tname(x) in elem_ops)
        in_params = ", ".join(f"{real_map[x]}_ptr" for x in real_inputs)
        out_params = ", ".join(f"out{i}_ptr" for i in range(len(ext_outs)))
        kname = f"_e1d_kernel_{idx}"
        wname = f"e1d_run_{idx}"
        lines.append("@triton.jit")
        lines.append(f"def {kname}({in_params}, {out_params}, N_el, BLOCK: tl.constexpr):")
        lines.append("    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)")
        lines.append("    mask = offs < N_el")
        for x, bm in ext_inputs:
            v = ext_map[x]
            if x in idx_sel_map:
                base, idx_n, d_base, _ = idx_sel_map[x]
                bp, ip = real_map[base], real_map[idx_n]
                d_out = ne // _shape(x)[0]
                if d_out == 1:
                    lines.append(f"    {v}_r = tl.load({ip}_ptr + offs, mask=mask, other=0)")
                else:
                    lines.append(f"    {v}_r = tl.load({ip}_ptr + (offs // {d_out}), mask=mask, other=0)")
                if d_base > 1:
                    lines.append(f"    {v} = tl.load({bp}_ptr + {v}_r * {d_base} + (offs % {d_base}), mask=mask, other=0)")
                else:
                    lines.append(f"    {v} = tl.load({bp}_ptr + {v}_r, mask=mask, other=0)")
                continue
            rp = real_map[x]
            if bm[0] in ("expr",):
                lines.append(f"    {v} = tl.load({rp}_ptr + ({bm[1]}), mask=mask, other=0)")
            elif bm[0] in ("perm_expr",):
                lines.append(f"    {v} = tl.load({rp}_ptr + ({bm[2]}), mask=mask, other=0)")
            elif bm[0] == "perm_bcast":
                lines.append(f"    {v} = tl.load({rp}_ptr + ({bm[3]}), mask=mask, other=0)")
            elif bm[0] in ("same", "perm_linear"):
                lines.append(f"    {v} = tl.load({rp}_ptr + offs, mask=mask, other=0)")
            elif bm[0] == "scalar":
                lines.append(f"    {v} = tl.load({rp}_ptr)")
            elif bm[0] == "tail":
                lines.append(f"    {v} = tl.load({rp}_ptr + (offs % {bm[1]}), mask=mask, other=0)")
            elif bm[0] == "head":
                lines.append(f"    {v} = tl.load({rp}_ptr + (offs // {bm[1]}), mask=mask, other=0)")
            else:
                lines.append(f"    {v} = tl.load({rp}_ptr + ((offs // {bm[1]}) % {bm[2]}), mask=mask, other=0)")

        val_map = dict(ext_map)
        def _arg(a, is_int=False):
            if isinstance(a, torch.fx.Node):
                return val_map[a]
            if isinstance(a, bool):
                return repr(a)
            if is_int:
                return repr(int(a))
            return repr(float(a))

        for j, n in enumerate(cl):
            t = _tname(n)
            if t in _PASS_VIEW_OPS:
                val_map[n] = val_map[n.args[0]]
                continue
            vname = f"v{j}"
            is_int = (_dtype(n) == torch.int64) or (t in _CMP_OPS and isinstance(n.args[0], torch.fx.Node) and _dtype(n.args[0]) == torch.int64)
            if t in _UNARY_OPS:
                lines.append(f"    {vname} = {_UNARY_OPS[t](_arg(n.args[0], is_int))}")
            elif t == _CAST_F32_OP:
                lines.append(f"    {vname} = ({_arg(n.args[0], False)}).to(tl.float32)")
            elif t in _BINARY_FN_OPS:
                lines.append(f"    {vname} = {_BINARY_FN_OPS[t](_arg(n.args[0], is_int), _arg(n.args[1], is_int))}")
            elif t == "aten.pow.Tensor_Scalar":
                ax = _arg(n.args[0], is_int)
                lines.append(f"    {vname} = ({ax}) * ({ax})")
            elif t in _SCALAR_RIGHT_OPS:
                lines.append(f"    {vname} = {_SCALAR_RIGHT_OPS[t](_arg(n.args[0], is_int), _arg(n.args[1], is_int))}")
            elif t in _CMP_OPS:
                lines.append(f"    {vname} = {_arg(n.args[0], is_int)} {_CMP_OPS[t]} {_arg(n.args[1], is_int)}")
            elif t in _TERNARY_OPS:
                lines.append(f"    {vname} = {_TERNARY_OPS[t](_arg(n.args[0], False), _arg(n.args[1], is_int), _arg(n.args[2], is_int))}")
            else:
                lines.append(f"    {vname} = {_arg(n.args[0], is_int)} {_BIN_OPS[t]} {_arg(n.args[1], is_int)}")
            val_map[n] = vname

        for oi, eo in enumerate(ext_outs):
            lines.append(f"    tl.store(out{oi}_ptr + offs, {val_map[eo]}, mask=mask)")
        lines.append("")

        blk = 1024 if ne >= 65536 else 256
        nwarps = 8 if ne >= 65536 else 4
        in_args = ", ".join(f"x{i}" for i in range(len(real_inputs)))
        if cl_perm is not None:
            bm_by_rn = {}
            for x_n, bm_x in ext_inputs:
                if x_n not in idx_sel_map:
                    bm_by_rn[real_map[x_n]] = bm_x
            call_in_args = []
            for ri, rn in enumerate(real_inputs):
                rbm = bm_by_rn.get(f"in{ri}")
                if rbm is not None and rbm[0] == "perm_linear":
                    call_in_args.append(f"x{ri}.permute({cl_perm}).reshape(-1)")
                elif rbm is not None and rbm[0] == "perm_expr":
                    call_in_args.append(f"x{ri}.permute({cl_perm})")
                elif rbm is not None and rbm[0] == "perm_bcast":
                    pad_n = rbm[2]
                    if pad_n > 0:
                        call_in_args.append(f"x{ri}.reshape((1,) * {pad_n} + x{ri}.shape).permute({cl_perm})")
                    else:
                        call_in_args.append(f"x{ri}.permute({cl_perm})")
                else:
                    call_in_args.append(f"x{ri}")
            k_in_str = ", ".join(call_in_args)
            out_allocs = [
                f"    out{i} = torch.empty_strided({_shape(eo)}, {tuple(int(s) for s in eo.meta['val'].stride())}, device=x0.device, dtype={_dtype(eo)})"
                for i, eo in enumerate(ext_outs)
            ]
            k_out_str = ", ".join(f"out{i}.permute({cl_perm}).reshape(-1)" for i in range(len(ext_outs)))
        else:
            k_in_str = in_args
            out_allocs = [
                f"    out{i} = torch.empty({_shape(eo)}, device=x0.device, dtype={_dtype(eo)})"
                for i, eo in enumerate(ext_outs)
            ]
            k_out_str = ", ".join(f"out{i}" for i in range(len(ext_outs)))
        out_vars = ", ".join(f"out{i}" for i in range(len(ext_outs)))
        lines.append(f"def {wname}({in_args}):")
        lines.extend(out_allocs)
        lines.append(f"    {kname}[(({ne} + {blk - 1}) // {blk},)]({k_in_str}, {k_out_str}, {ne}, BLOCK={blk}, num_warps={nwarps})")
        lines.append(f"    return {out_vars}" if len(ext_outs) == 1 else f"    return ({out_vars})")
        lines.append("")
        dead_idx_nodes = [dn for info in idx_sel_map.values() for dn in info[3]]
        replacements.append((cl, real_inputs, ext_outs, wname, insert_before_node, dead_idx_nodes))

    if not replacements:
        return 0, 0

    fd, mod_path = tempfile.mkstemp(prefix="triton_1d_fuse_", suffix=".py")
    os.close(fd)
    with open(mod_path, "w") as f:
        f.write("\n".join(lines))
    mod = _load_temp_module("triton_1d_fuse_kernels", mod_path)

    remap: dict[torch.fx.Node, torch.fx.Node] = {}
    emitted: list[tuple[list[torch.fx.Node], list[torch.fx.Node]]] = []
    for cl, real_inputs, ext_outs, wname, insert_before_node, dead_idx_nodes in replacements:
        if insert_before_node.graph is not gm.graph:
            continue
        fn = getattr(mod, wname)
        mapped_inputs = tuple(remap.get(x, x) for x in real_inputs)
        # Ensure topological placement: skip this cluster if any mapped input is not strictly before insert_before_node.
        cur_order = {n: i for i, n in enumerate(gm.graph.nodes)}
        ins_pos = cur_order.get(insert_before_node, -1)
        if ins_pos < 0 or any(isinstance(x, torch.fx.Node) and cur_order.get(x, ins_pos) >= ins_pos for x in mapped_inputs):
            continue
        if len(cl) == 3 and len(mapped_inputs) == 1 and {_tname(x) for x in cl} <= {"aten.lt.Scalar", "aten.add.Scalar", "triton_add", "aten.where.self"}:
            for x in cl:
                if _tname(x) in ("aten.add.Scalar", "triton_add") and len(x.args) >= 2 and isinstance(x.args[1], int):
                    fn._wrap_n = int(x.args[1])
        with gm.graph.inserting_before(insert_before_node):
            new_node = gm.graph.call_function(fn, args=mapped_inputs)
            if len(ext_outs) == 1:
                new_node.meta["val"] = ext_outs[0].meta.get("val")
                ext_outs[0].replace_all_uses_with(new_node)
                remap[ext_outs[0]] = new_node
            else:
                new_node.meta["val"] = tuple(eo.meta.get("val") for eo in ext_outs)
                prev = new_node
                for oi, eo in enumerate(ext_outs):
                    with gm.graph.inserting_after(prev):
                        gi = gm.graph.call_function(operator.getitem, args=(new_node, oi))
                        gi.meta["val"] = eo.meta.get("val")
                    eo.replace_all_uses_with(gi)
                    remap[eo] = gi
                    prev = gi
        emitted.append((cl, dead_idx_nodes))
    for cl, dead_idx_nodes in emitted:
        for n in reversed(cl):
            if len(n.users) == 0:
                gm.graph.erase_node(n)
        for dn in dead_idx_nodes:
            if dn.graph is gm.graph and len(dn.users) == 0:
                gm.graph.erase_node(dn)

    return len(emitted), total_ops


@triton.jit
def _pw_cat2_kernel(
    a0_ptr, b0_ptr, a1_ptr, b1_ptr, out_ptr,
    D: tl.constexpr, BLOCK_D: tl.constexpr, OP0: tl.constexpr, OP1: tl.constexpr,
    DA0: tl.constexpr, SA0, DB0: tl.constexpr, SB0,
    DA1: tl.constexpr, SA1, DB1: tl.constexpr, SB1,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    off_a0 = (row * D + offs) if DA0 == 0 else ((row * (D // DA0) + (offs // DA0)) * SA0 + (offs % DA0))
    off_b0 = (row * D + offs) if DB0 == 0 else ((row * (D // DB0) + (offs // DB0)) * SB0 + (offs % DB0))
    a0 = tl.load(a0_ptr + off_a0, mask=mask, other=0.0)
    b0 = tl.load(b0_ptr + off_b0, mask=mask, other=0.0)
    v0 = (a0 + b0) if OP0 == 0 else (a0 * b0)
    tl.store(out_ptr + row * (2 * D) + offs, v0, mask=mask)
    off_a1 = (row * D + offs) if DA1 == 0 else ((row * (D // DA1) + (offs // DA1)) * SA1 + (offs % DA1))
    off_b1 = (row * D + offs) if DB1 == 0 else ((row * (D // DB1) + (offs // DB1)) * SB1 + (offs % DB1))
    a1 = tl.load(a1_ptr + off_a1, mask=mask, other=0.0)
    b1 = tl.load(b1_ptr + off_b1, mask=mask, other=0.0)
    v1 = (a1 + b1) if OP1 == 0 else (a1 * b1)
    tl.store(out_ptr + row * (2 * D) + D + offs, v1, mask=mask)


def fused_pw_cat2(
    a0: torch.Tensor, b0: torch.Tensor, a1: torch.Tensor, b1: torch.Tensor,
    op0: int, op1: int, out_shp: tuple[int, ...],
    strided_info: tuple[tuple[int, int], ...] | None = None,
) -> torch.Tensor:
    D = out_shp[-1] // 2
    M = 1
    for s in out_shp[:-1]:
        M *= s
    out = torch.empty(out_shp, device=a0.device, dtype=a0.dtype)
    BLOCK_D = triton.next_power_of_2(D)
    if strided_info is None:
        da0, sa0, db0, sb0, da1, sa1, db1, sb1 = 0, 0, 0, 0, 0, 0, 0, 0
    else:
        (da0, sa0), (db0, sb0), (da1, sa1), (db1, sb1) = strided_info
    _pw_cat2_kernel[(M,)](
        a0, b0, a1, b1, out, D=D, BLOCK_D=BLOCK_D, OP0=op0, OP1=op1,
        DA0=da0, SA0=sa0, DB0=db0, SB0=sb0, DA1=da1, SA1=sa1, DB1=db1, SB1=sb1,
        num_warps=4,
    )
    return out


@triton.jit
def _outer_sum_stage1_kernel(
    x_ptr, part_ptr, M, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rd = tl.arange(0, BLOCK_D)
    mask = (rm[:, None] < M) & (rd[None, :] < D)
    vals = tl.load(x_ptr + rm[:, None] * D + rd[None, :], mask=mask, other=0.0)
    s_vec = tl.sum(tl.trans(vals), axis=1)
    tl.store(part_ptr + pid_m * D + rd, s_vec, mask=rd < D)


@triton.jit
def _mul_outer_sum_stage1_kernel(
    x_ptr, y_ptr, part_ptr, M, D: tl.constexpr,
    BCAST_Y: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rd = tl.arange(0, BLOCK_D)
    mask = (rm[:, None] < M) & (rd[None, :] < D)
    vx = tl.load(x_ptr + rm[:, None] * D + rd[None, :], mask=mask, other=0.0)
    if BCAST_Y:
        vy = tl.load(y_ptr + rd, mask=rd < D, other=0.0)[None, :]
    else:
        vy = tl.load(y_ptr + rm[:, None] * D + rd[None, :], mask=mask, other=0.0)
    s_vec = tl.sum(tl.trans(vx * vy), axis=1)
    tl.store(part_ptr + pid_m * D + rd, s_vec, mask=rd < D)


def fused_outer_sum(
    x: torch.Tensor, perm: tuple[int, ...], d_col: int, out_shp: tuple[int, ...],
) -> torch.Tensor:
    xp = x.permute(perm).reshape(-1, d_col)
    M = xp.shape[0]
    BLOCK_M = 64
    BLOCK_D = triton.next_power_of_2(d_col)
    nc = (M + BLOCK_M - 1) // BLOCK_M
    part = torch.empty((nc, d_col), device=x.device, dtype=torch.float32)
    _outer_sum_stage1_kernel[(nc,)](xp, part, M, D=d_col, BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D, num_warps=4)
    return part.sum(dim=0).view(out_shp)


def fused_mul_outer_sum(
    x: torch.Tensor, y: torch.Tensor, perm: tuple[int, ...], d_col: int, out_shp: tuple[int, ...], bcast_y: bool,
) -> torch.Tensor:
    xp = x.permute(perm).reshape(-1, d_col)
    yp = y.reshape(d_col) if bcast_y else y.permute(perm).reshape(-1, d_col)
    M = xp.shape[0]
    BLOCK_M = 64
    BLOCK_D = triton.next_power_of_2(d_col)
    nc = (M + BLOCK_M - 1) // BLOCK_M
    part = torch.empty((nc, d_col), device=x.device, dtype=torch.float32)
    _mul_outer_sum_stage1_kernel[(nc,)](
        xp, yp, part, M, D=d_col, BCAST_Y=bcast_y, BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D, num_warps=4
    )
    return part.sum(dim=0).view(out_shp)


def _fuse_outer_sum_pass(gm: torch.fx.GraphModule, min_m: int = 4096, max_d: int = 256) -> int:
    """Replace large outer-dim ``sum.dim_IntList`` on dense tensors with 2-stage vectorized Triton reduction."""
    fused = 0
    for n in list(gm.graph.nodes):
        if _tname(n) != "aten.sum.dim_IntList" or n.kwargs or len(n.args) < 2:
            continue
        a0, dims = n.args[0], n.args[1]
        if not (isinstance(a0, torch.fx.Node) and isinstance(dims, (list, tuple)) and dims):
            continue
        v, nv = a0.meta.get("val"), n.meta.get("val")
        if not (torch.is_tensor(v) and torch.is_tensor(nv)) or v.dtype != torch.float32 or v.ndim < 2:
            continue
        shp = tuple(v.shape)
        stride = tuple(v.stride())
        cperm = _canonical_perm(shp, stride)
        if cperm is None:
            continue
        nd = {d if d >= 0 else d + v.ndim for d in dims}
        keep = [d for d in range(v.ndim) if d not in nd]
        if not keep:
            continue
        non_unit_keep = [d for d in keep if shp[d] > 1]
        if len(non_unit_keep) != 1:
            continue
        kd = non_unit_keep[0]
        d_col = shp[kd]
        if d_col < 16 or d_col > max_d or stride[kd] != 1:
            continue
        m_rows = v.numel() // d_col
        if m_rows < min_m:
            continue
        # Only rewrite when all active dims in cperm other than kd are reduced (so perm puts reduced dims first, kd last).
        active = [d for d in cperm if shp[d] > 1]
        if not active or active[-1] != kd or not all(d in nd for d in active[:-1]):
            continue
        perm = tuple(d for d in active[:-1]) + tuple(d for d in range(v.ndim) if shp[d] == 1) + (kd,)
        out_shp = tuple(nv.shape)
        # Fold single-user pointwise mul producer if inputs share dense storage order or broadcast along d_col.
        mul_fused = False
        if (
            _tname(a0) in ("aten.mul.Tensor", "triton_mul")
            and not a0.kwargs
            and len(a0.users) == 1
            and len(a0.args) == 2
            and isinstance(a0.args[0], torch.fx.Node)
            and isinstance(a0.args[1], torch.fx.Node)
        ):
            mx, my = a0.args[0], a0.args[1]
            vx, vy = mx.meta.get("val"), my.meta.get("val")
            if (
                torch.is_tensor(vx)
                and torch.is_tensor(vy)
                and vx.dtype == torch.float32
                and vy.dtype == torch.float32
            ):
                same_x = tuple(vx.shape) == shp and tuple(vx.stride()) == stride
                same_y = tuple(vy.shape) == shp and tuple(vy.stride()) == stride
                bcast_x = vx.numel() == d_col and vx.shape[kd] == d_col and vx.stride(kd) == 1
                bcast_y = vy.numel() == d_col and vy.shape[kd] == d_col and vy.stride(kd) == 1
                if same_x and same_y:
                    args_m = (mx, my, perm, d_col, out_shp, False)
                    mul_fused = True
                elif same_x and bcast_y:
                    args_m = (mx, my, perm, d_col, out_shp, True)
                    mul_fused = True
                elif same_y and bcast_x:
                    args_m = (my, mx, perm, d_col, out_shp, True)
                    mul_fused = True
        with gm.graph.inserting_before(n):
            if mul_fused:
                new_n = gm.graph.call_function(fused_mul_outer_sum, args=args_m)
            else:
                new_n = gm.graph.call_function(fused_outer_sum, args=(a0, perm, d_col, out_shp))
            new_n.meta["val"] = nv
        n.replace_all_uses_with(new_n)
        gm.graph.erase_node(n)
        if mul_fused and len(a0.users) == 0:
            gm.graph.erase_node(a0)
        fused += 1
    return fused


def _fuse_pw_cat_pass(gm: torch.fx.GraphModule, min_d: int = 32, max_d: int = 1024, min_numel: int = 65536) -> int:
    """Fuse ``cat([op0(a0, b0), op1(a1, b1)], dim=-1)`` for contiguous float32 add/mul producers."""
    op_map = {"aten.add.Tensor": 0, "triton_add": 0, "aten.mul.Tensor": 1, "triton_mul": 1}
    def _is_contig(node: torch.fx.Node) -> bool:
        v = node.meta.get("val")
        return torch.is_tensor(v) and v.is_contiguous()
    fused = 0
    for n in list(gm.graph.nodes):
        if _tname(n) != "aten.cat.default" or n.kwargs or not n.args or not isinstance(n.args[0], (list, tuple)):
            continue
        ins = n.args[0]
        if len(ins) != 2:
            continue
        out_shp = _shape(n)
        if out_shp is None or len(out_shp) < 2 or _dtype(n) != torch.float32 or not _is_contig(n):
            continue
        ne_out = _numel(out_shp) or 0
        if ne_out < min_numel:
            continue
        dim = int(n.args[1]) if len(n.args) > 1 else 0
        if dim < 0:
            dim += len(out_shp)
        if dim != len(out_shp) - 1:
            continue
        p0, p1 = ins[0], ins[1]
        if not (isinstance(p0, torch.fx.Node) and isinstance(p1, torch.fx.Node)):
            continue
        if len(p0.users) != 1 or len(p1.users) != 1:
            continue
        op0 = op_map.get(_tname(p0))
        op1 = op_map.get(_tname(p1))
        if op0 is None or op1 is None:
            continue
        s0, s1 = _shape(p0), _shape(p1)
        if s0 is None or s0 != s1 or _dtype(p0) != torch.float32 or _dtype(p1) != torch.float32:
            continue
        if not (_is_contig(p0) and _is_contig(p1)):
            continue
        D = s0[-1]
        if D < min_d or D > max_d:
            continue
        args0, args1 = p0.args, p1.args
        if len(args0) < 2 or len(args1) < 2:
            continue
        a0, b0, a1, b1 = args0[0], args0[1], args1[0], args1[1]
        if not all(
            isinstance(x, torch.fx.Node) and _shape(x) == s0 and _dtype(x) == torch.float32 and _is_contig(x)
            for x in (a0, b0, a1, b1)
        ):
            continue
        with gm.graph.inserting_before(n):
            new_n = gm.graph.call_function(fused_pw_cat2, args=(a0, b0, a1, b1, op0, op1, out_shp))
            new_n.meta["val"] = n.meta.get("val")
        n.replace_all_uses_with(new_n)
        gm.graph.erase_node(n)
        if len(p0.users) == 0:
            gm.graph.erase_node(p0)
        if len(p1.users) == 0:
            gm.graph.erase_node(p1)
        fused += 1
    return fused


def _elide_clone_before_pw_cat(gm: torch.fx.GraphModule) -> int:
    """Bypass single-user ``clone -> view`` before ``fused_pw_cat2`` when source is a uniform 2D strided slice."""
    def _unwrap_strided(node: torch.fx.Node, m_out: int, d_out: int) -> tuple[torch.fx.Node, tuple[int, int], list[torch.fx.Node]] | None:
        cur = node
        dead: list[torch.fx.Node] = []
        while _tname(cur) in ("aten._unsafe_view.default", "aten.view.default", "aten.reshape.default") and len(cur.users) == 1:
            dead.append(cur)
            cur = cur.args[0]
        if _tname(cur) != "aten.clone.default" or cur.kwargs or len(cur.users) != 1:
            return None
        dead.append(cur)
        src = cur.args[0]
        if not isinstance(src, torch.fx.Node):
            return None
        sv = src.meta.get("val")
        if not torch.is_tensor(sv) or sv.dtype != torch.float32 or sv.ndim < 2 or sv.stride(-1) != 1:
            return None
        sq_shp = [int(s) for s in sv.shape if s != 1]
        sq_str = [int(st) for s, st in zip(sv.shape, sv.stride()) if s != 1]
        if len(sq_shp) < 2:
            return None
        d_in = sq_shp[-1]
        if d_out % d_in != 0:
            return None
        rows = 1
        for s in sq_shp[:-1]:
            rows *= s
        if rows != m_out * (d_out // d_in):
            return None
        sy = sq_str[-2]
        for i in range(len(sq_shp) - 3, -1, -1):
            if sq_str[i] != sq_shp[i + 1] * sq_str[i + 1]:
                return None
        return src, (d_in, sy), dead

    elided = 0
    for n in list(gm.graph.nodes):
        if n.op != "call_function" or n.target is not fused_pw_cat2 or len(n.args) != 7:
            continue
        out_shp = n.args[6]
        d_out = out_shp[-1] // 2
        m_out = 1
        for s in out_shp[:-1]:
            m_out *= s
        new_args = list(n.args[:4])
        info = []
        all_dead: list[torch.fx.Node] = []
        changed = False
        for i in range(4):
            res = _unwrap_strided(n.args[i], m_out, d_out)
            if res is not None:
                src, (d_in, sy), dead = res
                new_args[i] = src
                info.append((d_in, sy))
                all_dead.extend(dead)
                changed = True
            else:
                info.append((0, 0))
        if not changed:
            continue
        n.args = tuple(new_args) + tuple(n.args[4:7]) + (tuple(info),)
        for dn in all_dead:
            if dn.graph is gm.graph and len(dn.users) == 0:
                gm.graph.erase_node(dn)
        elided += 1
    return elided


@triton.jit
def _cat2_lastdim_k(
    a_ptr, b_ptr, out_ptr,
    R, sa_r, sb_r,
    D: tl.constexpr, BD: tl.constexpr, BR: tl.constexpr,
):
    pid = tl.program_id(0)
    rr = pid * BR + tl.arange(0, BR)
    rd = tl.arange(0, BD)
    mr = rr < R
    md = rd < D
    m = mr[:, None] & md[None, :]
    va = tl.load(a_ptr + rr[:, None] * sa_r + rd[None, :], mask=m, other=0.0)
    vb = tl.load(b_ptr + rr[:, None] * sb_r + rd[None, :], mask=m, other=0.0)
    out_base = out_ptr + rr[:, None] * (2 * D) + rd[None, :]
    tl.store(out_base, va, mask=m)
    tl.store(out_base + D, vb, mask=m)


@triton.jit
def _mul_cat2_lastdim_k(
    a0_ptr, a1_ptr, b_ptr, out_ptr,
    R, s0_r, s1_r, sb_r,
    D: tl.constexpr, BD: tl.constexpr, BR: tl.constexpr,
    MUL_FIRST: tl.constexpr,
):
    pid = tl.program_id(0)
    rr = pid * BR + tl.arange(0, BR)
    rd = tl.arange(0, BD)
    mr = rr < R
    md = rd < D
    m = mr[:, None] & md[None, :]
    v0 = tl.load(a0_ptr + rr[:, None] * s0_r + rd[None, :], mask=m, other=0.0)
    v1 = tl.load(a1_ptr + rr[:, None] * s1_r + rd[None, :], mask=m, other=0.0)
    vb = tl.load(b_ptr + rr[:, None] * sb_r + rd[None, :], mask=m, other=0.0)
    vm = v0 * v1
    out_base = out_ptr + rr[:, None] * (2 * D) + rd[None, :]
    if MUL_FIRST:
        tl.store(out_base, vm, mask=m)
        tl.store(out_base + D, vb, mask=m)
    else:
        tl.store(out_base, vb, mask=m)
        tl.store(out_base + D, vm, mask=m)


def triton_cat2_lastdim(a: torch.Tensor, b: torch.Tensor, out_shape: tuple[int, ...]) -> torch.Tensor:
    """2-input last-dim cat optimized for non-contiguous split/slice inputs."""
    D = a.shape[-1]
    R = a.numel() // D
    out = torch.empty(out_shape, device=a.device, dtype=a.dtype)
    if R == 0 or D == 0:
        return out
    av = a.view(R, D)
    bv = b.view(R, D)
    br = 4 if D >= 128 else 16
    bd = triton.next_power_of_2(D)
    _cat2_lastdim_k[(triton.cdiv(R, br),)](
        av, bv, out, R, av.stride(0), bv.stride(0), D=D, BD=bd, BR=br, num_warps=8
    )
    return out


def triton_mul_cat2_lastdim(
    a0: torch.Tensor, a1: torch.Tensor, b: torch.Tensor, out_shape: tuple[int, ...], mul_first: bool
) -> torch.Tensor:
    """Fuse ``cat([a0*a1, b], dim=-1)`` or ``cat([b, a0*a1], dim=-1)``."""
    D = b.shape[-1]
    R = b.numel() // D
    out = torch.empty(out_shape, device=b.device, dtype=b.dtype)
    if R == 0 or D == 0:
        return out
    v0, v1, vb = a0.view(R, D), a1.view(R, D), b.view(R, D)
    br = 4 if D >= 128 else 16
    bd = triton.next_power_of_2(D)
    _mul_cat2_lastdim_k[(triton.cdiv(R, br),)](
        v0, v1, vb, out, R, v0.stride(0), v1.stride(0), vb.stride(0),
        D=D, BD=bd, BR=br, MUL_FIRST=mul_first, num_warps=8,
    )
    return out


def _fuse_cat2_lastdim_pass(gm: torch.fx.GraphModule, min_rd: int = 5_000_000, max_d: int = 256) -> int:
    """Fuse large last-dim 2-input cat (non-contiguous inputs or single-user mul producer)."""
    def _is_flat2d(node: torch.fx.Node) -> bool:
        v = node.meta.get("val")
        if not torch.is_tensor(v) or v.dtype != torch.float32 or v.ndim < 2 or v.stride(-1) != 1:
            return False
        try:
            v.view(-1, v.shape[-1])
            return True
        except (RuntimeError, ValueError):
            return False

    fused = 0
    for n in list(gm.graph.nodes):
        if _tname(n) != "aten.cat.default" or n.kwargs or not n.args or not isinstance(n.args[0], (list, tuple)):
            continue
        ins = n.args[0]
        if len(ins) != 2:
            continue
        out_shp = _shape(n)
        nv = n.meta.get("val")
        if out_shp is None or len(out_shp) < 2 or not torch.is_tensor(nv) or nv.dtype != torch.float32 or not nv.is_contiguous():
            continue
        dim = int(n.args[1]) if len(n.args) > 1 else 0
        if dim < 0:
            dim += len(out_shp)
        if dim != len(out_shp) - 1:
            continue
        p0, p1 = ins[0], ins[1]
        if not (isinstance(p0, torch.fx.Node) and isinstance(p1, torch.fx.Node)):
            continue
        s0, s1 = _shape(p0), _shape(p1)
        if s0 is None or s0 != s1 or not (_is_flat2d(p0) and _is_flat2d(p1)):
            continue
        D = s0[-1]
        ne_in = _numel(s0) or 0
        if D > max_d or ne_in < min_rd:
            continue

        # Prefer mul+cat2 fusion when one branch is a single-user 2-tensor mul
        mul_fused = False
        for branch_idx, (br, other) in enumerate(((p0, p1), (p1, p0))):
            if _tname(br) in ("aten.mul.Tensor", "triton_mul") and not br.kwargs and len(br.users) == 1 and len(br.args) == 2:
                a0, a1 = br.args[0], br.args[1]
                if (
                    isinstance(a0, torch.fx.Node) and isinstance(a1, torch.fx.Node)
                    and _shape(a0) == s0 and _shape(a1) == s0
                    and _is_flat2d(a0) and _is_flat2d(a1)
                ):
                    with gm.graph.inserting_before(n):
                        new_n = gm.graph.call_function(
                            triton_mul_cat2_lastdim, args=(a0, a1, other, out_shp, branch_idx == 0)
                        )
                        new_n.meta["val"] = nv
                    n.replace_all_uses_with(new_n)
                    gm.graph.erase_node(n)
                    if len(br.users) == 0:
                        gm.graph.erase_node(br)
                    fused += 1
                    mul_fused = True
                    break
        if mul_fused:
            continue

        # Non-contiguous 2-input cat (e.g. split/slice outputs)
        v0, v1 = p0.meta.get("val"), p1.meta.get("val")
        if not v0.is_contiguous() or not v1.is_contiguous():
            with gm.graph.inserting_before(n):
                new_n = gm.graph.call_function(triton_cat2_lastdim, args=(p0, p1, out_shp))
                new_n.meta["val"] = nv
            n.replace_all_uses_with(new_n)
            gm.graph.erase_node(n)
            fused += 1
    return fused


@triton.jit
def _cat2_mid_pw_k(
    p0_ptr, p1_ptr, other_ptr, out_ptr,
    M, K0: tl.constexpr, K1: tl.constexpr, K: tl.constexpr, D: tl.constexpr,
    BM: tl.constexpr, BD: tl.constexpr, OP: tl.constexpr,
):
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    mask_m = rm < M
    rd = tl.arange(0, BD)
    mask_d = rd < D
    mask = mask_m[:, None] & mask_d[None, :]
    for k in tl.static_range(K):
        if k < K0:
            vp = tl.load(p0_ptr + rm[:, None] * (K0 * D) + k * D + rd[None, :], mask=mask, other=0.0)
        else:
            vp = tl.load(p1_ptr + rm[:, None] * (K1 * D) + (k - K0) * D + rd[None, :], mask=mask, other=0.0)
        vo = tl.load(other_ptr + rm[:, None] * (K * D) + k * D + rd[None, :], mask=mask, other=0.0)
        res = (vp + vo) if OP == 0 else (vp * vo)
        tl.store(out_ptr + rm[:, None] * (K * D) + k * D + rd[None, :], res, mask=mask)


def fused_cat2_mid_pw(
    p0: torch.Tensor, p1: torch.Tensor, other: torch.Tensor,
    op: int, m_dim: int, k0: int, k1: int, d_dim: int, out_shp: tuple[int, ...],
) -> torch.Tensor:
    """Fuse ``cat([p0, p1], dim=-2) (+|*) other`` on contiguous float32 tensors."""
    k = k0 + k1
    p0_3 = p0.reshape(m_dim, k0, d_dim)
    p1_3 = p1.reshape(m_dim, k1, d_dim)
    other_3 = other.reshape(m_dim, k, d_dim)
    out = torch.empty(out_shp, device=other.device, dtype=other.dtype)
    bd = triton.next_power_of_2(d_dim)
    bm = 16 if bd <= 32 else 8
    _cat2_mid_pw_k[(triton.cdiv(m_dim, bm),)](
        p0_3, p1_3, other_3, out, m_dim, K0=k0, K1=k1, K=k, D=d_dim, BM=bm, BD=bd, OP=op, num_warps=4,
    )
    return out


def _fuse_cat2_mid_pw_pass(gm: torch.fx.GraphModule, min_numel: int = 65536, max_k: int = 16, max_d: int = 128) -> int:
    """Fuse single-user ``cat([p0, p1], dim=-2) -> add/mul(other)``."""
    op_map = {"aten.add.Tensor": 0, "triton_add": 0, "aten.mul.Tensor": 1, "triton_mul": 1}

    def _is_sq_contig(v: object) -> bool:
        if not torch.is_tensor(v) or v.dtype != torch.float32:
            return False
        if v.is_contiguous():
            return True
        sq_shp = [int(s) for s in v.shape if s != 1]
        sq_str = [int(st) for s, st in zip(v.shape, v.stride()) if s != 1]
        if not sq_shp or sq_str[-1] != 1:
            return False
        for i in range(len(sq_shp) - 2, -1, -1):
            if sq_str[i] != sq_shp[i + 1] * sq_str[i + 1]:
                return False
        return True

    fused = 0
    for n in list(gm.graph.nodes):
        if _tname(n) != "aten.cat.default" or n.kwargs or not n.args or not isinstance(n.args[0], (list, tuple)):
            continue
        ins = n.args[0]
        if len(ins) != 2 or len(n.users) != 1:
            continue
        out_shp = _shape(n)
        nv = n.meta.get("val")
        if out_shp is None or len(out_shp) < 3 or not torch.is_tensor(nv) or nv.dtype != torch.float32 or not nv.is_contiguous():
            continue
        if (_numel(out_shp) or 0) < min_numel:
            continue
        dim = int(n.args[1]) if len(n.args) > 1 else 0
        if dim < 0:
            dim += len(out_shp)
        if dim != len(out_shp) - 2:
            continue
        p0, p1 = ins[0], ins[1]
        if not (isinstance(p0, torch.fx.Node) and isinstance(p1, torch.fx.Node)):
            continue
        v0, v1 = p0.meta.get("val"), p1.meta.get("val")
        if not (_is_sq_contig(v0) and _is_sq_contig(v1)):
            continue
        k0, k1 = int(v0.shape[dim]), int(v1.shape[dim])
        d_dim = int(out_shp[-1])
        m_dim = (_numel(out_shp) or 0) // ((k0 + k1) * d_dim)
        if m_dim < 1024 or (k0 + k1) > max_k or d_dim < 8 or d_dim > max_d:
            continue
        u = next(iter(n.users))
        op = op_map.get(_tname(u))
        if op is None or u.kwargs or len(u.args) != 2:
            continue
        if not all(isinstance(a, torch.fx.Node) for a in u.args):
            continue
        other = u.args[1] if u.args[0] is n else u.args[0]
        ov = other.meta.get("val")
        if _shape(other) != out_shp or not _is_sq_contig(ov):
            continue
        with gm.graph.inserting_before(u):
            new_n = gm.graph.call_function(fused_cat2_mid_pw, args=(p0, p1, other, op, m_dim, k0, k1, d_dim, out_shp))
            new_n.meta["val"] = u.meta.get("val")
        u.replace_all_uses_with(new_n)
        gm.graph.erase_node(u)
        if len(n.users) == 0:
            gm.graph.erase_node(n)
        fused += 1
    return fused


def _fuse_nhd_mixed_pass(
    gm: torch.fx.GraphModule,
    min_n: int = 256,
    max_h: int = 64,
    max_d: int = 128,
    min_numel: int = 65536,
) -> tuple[int, int]:
    """Fuse mixed-stride float32 elementwise DAGs on (N, H, [1,] D) with zero divmod."""
    nhd_ops = set(_BIN_OPS) | set(_UNARY_OPS) | set(_BINARY_FN_OPS) | set(_SCALAR_RIGHT_OPS)
    nodes = list(gm.graph.nodes)
    topo_pos = {n: i for i, n in enumerate(nodes)}

    def _nhd_dims(shp: tuple[int, ...]) -> tuple[int, int, int, tuple[int, int, int]] | None:
        if len(shp) == 3:
            N, H, D = shp
            dims = (0, 1, 2)
        elif len(shp) == 4 and shp[2] == 1:
            N, H, D = shp[0], shp[1], shp[3]
            dims = (0, 1, 3)
        else:
            return None
        if N < min_n or H < 2 or H > max_h or D < 16 or D > max_d or N * H * D < min_numel:
            return None
        return N, H, D, dims

    def _nhd_strides(v: torch.Tensor, ref_shp: tuple[int, ...], dims: tuple[int, int, int]) -> tuple[int, int] | None:
        shp = tuple(v.shape)
        st = tuple(int(s) for s in v.stride())
        if v.numel() == 1:
            return (0, 0)
        if len(shp) <= len(ref_shp):
            pad = (1,) * (len(ref_shp) - len(shp)) + shp
            pst = (0,) * (len(ref_shp) - len(shp)) + st
            if all(pa == pr or pa == 1 for pa, pr in zip(pad, ref_shp)):
                d0, d1, d2 = dims
                if pad[d2] == ref_shp[d2] and pst[d2] != 1:
                    return None
                if pad[d2] == 1:
                    return None
                s0 = 0 if pad[d0] == 1 else pst[d0]
                s1 = 0 if pad[d1] == 1 else pst[d1]
                return (s0, s1)
        return None

    node_to_cl: dict[torch.fx.Node, int] = {}
    clusters: list[tuple[tuple[int, ...], tuple[int, int, int, tuple[int, int, int]], list[torch.fx.Node]]] = []
    for n in nodes:
        t = _tname(n)
        if t not in nhd_ops and t not in _PASS_VIEW_OPS:
            continue
        nv = n.meta.get("val")
        shp = _shape(n)
        if not torch.is_tensor(nv) or nv.dtype != torch.float32 or shp is None or n.kwargs:
            continue
        if t in _PASS_VIEW_OPS:
            src = n.args[0] if n.args else None
            if isinstance(src, torch.fx.Node) and src in node_to_cl and _nhd_dims(shp) is not None and nv.stride(-1) == 1:
                cid = node_to_cl[src]
                if clusters[cid][1][:3] == _nhd_dims(shp)[:3]:
                    clusters[cid][2].append(n)
                    node_to_cl[n] = cid
            continue
        info = _nhd_dims(shp)
        if info is None or nv.stride(-1) != 1:
            continue
        parent_cids = []
        ok = True
        for a in n.args:
            if isinstance(a, torch.fx.Node):
                av = a.meta.get("val")
                if not torch.is_tensor(av) or av.dtype != torch.float32 or _nhd_strides(av, shp, info[3]) is None:
                    ok = False
                    break
                if a in node_to_cl and clusters[node_to_cl[a]][1][:3] == info[:3]:
                    parent_cids.append(node_to_cl[a])
            elif not isinstance(a, (int, float)):
                ok = False
                break
        if not ok:
            continue
        if parent_cids:
            keep = min(parent_cids)
            for cid in sorted(set(parent_cids)):
                if cid != keep:
                    for mn in clusters[cid][2]:
                        node_to_cl[mn] = keep
                    clusters[keep][2].extend(clusters[cid][2])
                    clusters[cid][2].clear()
            clusters[keep][2].append(n)
            node_to_cl[n] = keep
        else:
            cid = len(clusters)
            clusters.append((shp, info, [n]))
            node_to_cl[n] = cid

    valid = []
    for out_shp, info, cl in clusters:
        n_comp = sum(1 for x in cl if _tname(x) in nhd_ops)
        if n_comp < 2:
            continue
        cl.sort(key=lambda x: topo_pos[x])
        cl_set = set(cl)
        ext_outs = [n for n in cl if any(u not in cl_set for u in n.users)]
        if len(ext_outs) != 1:
            continue
        eo = ext_outs[0]
        if _shape(eo) != out_shp:
            continue
        ext_ins = []
        seen_in = set()
        for n in cl:
            for a in n.args:
                if isinstance(a, torch.fx.Node) and a not in cl_set and a not in seen_in:
                    seen_in.add(a)
                    ext_ins.append(a)
        if not ext_ins or len(ext_ins) > 16:
            continue
        if not all(torch.is_tensor(a.meta.get("val")) and _nhd_strides(a.meta["val"], out_shp, info[3]) is not None for a in ext_ins):
            continue
        min_user_pos = min(topo_pos[u] for u in eo.users if u not in cl_set)
        max_in_pos = max(topo_pos[a] for a in ext_ins)
        if max_in_pos < min_user_pos:
            valid.append((out_shp, info, cl, ext_ins, eo, nodes[min_user_pos]))

    if not valid:
        return 0, 0

    lines = ["import torch, triton", "import triton.language as tl", ""]
    repls = []
    total_ops = 0
    for idx, (out_shp, (N, H, D, dims), cl, ext_ins, eo, ins_node) in enumerate(valid):
        cl_set = set(cl)
        in_map = {a: f"in{i}" for i, a in enumerate(ext_ins)}
        bd = triton.next_power_of_2(D)
        bn = 8
        in_params = ", ".join(f"in{i}_ptr" for i in range(len(ext_ins)))
        str_params = ", ".join(f"s{i}_0, s{i}_1" for i in range(len(ext_ins)))
        kname = f"_nhd_kernel_{idx}"
        wname = f"nhd_run_{idx}"
        lines.append("@triton.jit")
        lines.append(f"def {kname}({in_params}, out_ptr, N, H, D: tl.constexpr, {str_params}, BN: tl.constexpr, BD: tl.constexpr):")
        lines.append("    pid_n = tl.program_id(0)")
        lines.append("    pid_h = tl.program_id(1)")
        lines.append("    rn = pid_n * BN + tl.arange(0, BN)")
        lines.append("    rd = tl.arange(0, BD)")
        lines.append("    mask = (rn[:, None] < N) & (rd[None, :] < D)")
        for i, a in enumerate(ext_ins):
            lines.append(f"    in{i} = tl.load(in{i}_ptr + rn[:, None] * s{i}_0 + pid_h * s{i}_1 + rd[None, :], mask=mask, other=0.0)")
        val_map: dict[torch.fx.Node, str] = {}
        def _arg(x):
            if isinstance(x, torch.fx.Node):
                return in_map[x] if x in in_map else val_map[x]
            return f"{float(x)!r}"
        for ni, n in enumerate(cl):
            t = _tname(n)
            if t in _PASS_VIEW_OPS:
                val_map[n] = _arg(n.args[0])
                continue
            v = f"v{ni}"
            if t in _UNARY_OPS:
                lines.append(f"    {v} = {_UNARY_OPS[t](_arg(n.args[0]))}")
            elif t in _BINARY_FN_OPS:
                lines.append(f"    {v} = {_BINARY_FN_OPS[t](_arg(n.args[0]), _arg(n.args[1]))}")
            elif t in _SCALAR_RIGHT_OPS:
                lines.append(f"    {v} = {_SCALAR_RIGHT_OPS[t](_arg(n.args[0]), _arg(n.args[1]))}")
            else:
                lines.append(f"    {v} = {_arg(n.args[0])} {_BIN_OPS[t]} {_arg(n.args[1])}")
            val_map[n] = v
        lines.append(f"    tl.store(out_ptr + rn[:, None] * (H * D) + pid_h * D + rd[None, :], {val_map[eo]}, mask=mask)")
        lines.append("")
        in_args = ", ".join(f"x{i}" for i in range(len(ext_ins)))
        lines.append(f"def {wname}({in_args}):")
        lines.append(f"    out = torch.empty({out_shp}, device=x0.device, dtype=torch.float32)")
        s_args = []
        for i, a in enumerate(ext_ins):
            s0, s1 = _nhd_strides(a.meta["val"], out_shp, dims)
            s_args.append(f"{s0}, {s1}")
        lines.append(f"    {kname}[(({N} + {bn - 1}) // {bn}, {H})]({in_args}, out, {N}, {H}, {D}, {', '.join(s_args)}, BN={bn}, BD={bd}, num_warps=4)")
        lines.append("    return out")
        lines.append("")
        total_ops += sum(1 for x in cl if _tname(x) in nhd_ops)
        repls.append((cl, ext_ins, eo, wname, ins_node))

    fd, mod_path = tempfile.mkstemp(prefix="triton_nhd_fuse_", suffix=".py")
    os.close(fd)
    with open(mod_path, "w") as f:
        f.write("\n".join(lines))
    mod = _load_temp_module("triton_nhd_fuse_kernels", mod_path)

    remap: dict[torch.fx.Node, torch.fx.Node] = {}
    emitted = []
    for cl, ext_ins, eo, wname, ins_node in repls:
        if ins_node.graph is not gm.graph:
            continue
        mapped = tuple(remap.get(x, x) for x in ext_ins)
        cur_order = {n: i for i, n in enumerate(gm.graph.nodes)}
        ins_pos = cur_order.get(ins_node, -1)
        if ins_pos < 0 or any(isinstance(x, torch.fx.Node) and cur_order.get(x, ins_pos) >= ins_pos for x in mapped):
            continue
        fn = getattr(mod, wname)
        with gm.graph.inserting_before(ins_node):
            nn = gm.graph.call_function(fn, args=mapped)
            nn.meta["val"] = eo.meta.get("val")
        eo.replace_all_uses_with(nn)
        remap[eo] = nn
        emitted.append(cl)
    for cl in emitted:
        for n in reversed(cl):
            if len(n.users) == 0:
                gm.graph.erase_node(n)
    return len(emitted), total_ops


@triton.jit
def _mid_sum_k(
    x_ptr, out_ptr, N, H: tl.constexpr, D: tl.constexpr, sx0, sx1, BN: tl.constexpr, BD: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_d = tl.program_id(1)
    rn = pid_n * BN + tl.arange(0, BN)
    rd = pid_d * BD + tl.arange(0, BD)
    mask = (rn[:, None] < N) & (rd[None, :] < D)
    acc = tl.zeros((BN, BD), dtype=tl.float32)
    for h in tl.static_range(H):
        acc += tl.load(x_ptr + rn[:, None] * sx0 + h * sx1 + rd[None, :], mask=mask, other=0.0)
    tl.store(out_ptr + rn[:, None] * D + rd[None, :], acc, mask=mask)


@triton.jit
def _mul_mid_sum_k(
    x_ptr, y_ptr, out_ptr, N, H: tl.constexpr, D: tl.constexpr,
    sx0, sx1, sy0, sy1, sy2, BN: tl.constexpr, BD: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_d = tl.program_id(1)
    rn = pid_n * BN + tl.arange(0, BN)
    rd = pid_d * BD + tl.arange(0, BD)
    mask = (rn[:, None] < N) & (rd[None, :] < D)
    acc = tl.zeros((BN, BD), dtype=tl.float32)
    for h in tl.static_range(H):
        vx = tl.load(x_ptr + rn[:, None] * sx0 + h * sx1 + rd[None, :], mask=mask, other=0.0)
        vy = tl.load(y_ptr + rn[:, None] * sy0 + h * sy1 + rd[None, :] * sy2, mask=mask, other=0.0)
        acc += vx * vy
    tl.store(out_ptr + rn[:, None] * D + rd[None, :], acc, mask=mask)


def _collapse_mid_3d(t: torch.Tensor, h_dims: int) -> tuple[torch.Tensor, int, int, int]:
    """View a contiguous middle-sum tensor ``(N, H..., D)`` as 3D ``(N, H, D)``."""
    N, D = t.shape[0], t.shape[-1]
    if h_dims == 1:
        H = t.shape[1]
        return t, N, H, D
    H = t.shape[1] * t.shape[-2]
    return t.reshape(N, H, D), N, H, D


def fused_mid_sum(x: torch.Tensor, h_dims: int, out_shp: tuple[int, ...]) -> torch.Tensor:
    x3, N, H, D = _collapse_mid_3d(x, h_dims)
    sx0, sx1 = x3.stride(0), x3.stride(1)
    out = torch.empty(out_shp, device=x.device, dtype=torch.float32)
    BD = 64 if D >= 64 else triton.next_power_of_2(D)
    BN = 4 if H >= 32 else 8
    _mid_sum_k[(triton.cdiv(N, BN), triton.cdiv(D, BD))](
        x3, out, N, H=H, D=D, sx0=sx0, sx1=sx1, BN=BN, BD=BD, num_warps=4
    )
    return out


def fused_mul_mid_sum(x: torch.Tensor, y: torch.Tensor, h_dims: int, out_shp: tuple[int, ...]) -> torch.Tensor:
    x3, N, H, D = _collapse_mid_3d(x, h_dims)
    if h_dims == 1:
        y3 = y
    else:
        y3 = y.reshape(y.shape[0], y.shape[1] * y.shape[-2], y.shape[-1])
    sx0, sx1 = x3.stride(0), x3.stride(1)
    sy0 = 0 if y3.shape[0] == 1 else y3.stride(0)
    sy1 = 0 if (y3.ndim < 2 or y3.shape[1] == 1) else y3.stride(1)
    sy2 = 0 if y3.shape[-1] == 1 else y3.stride(-1)
    out = torch.empty(out_shp, device=x.device, dtype=torch.float32)
    BD = 64 if D >= 64 else triton.next_power_of_2(D)
    BN = 4 if H >= 32 else 8
    _mul_mid_sum_k[(triton.cdiv(N, BN), triton.cdiv(D, BD))](
        x3, y3, out, N, H=H, D=D, sx0=sx0, sx1=sx1, sy0=sy0, sy1=sy1, sy2=sy2, BN=BN, BD=BD, num_warps=4
    )
    return out


def _fuse_mid_sum_pass(gm: torch.fx.GraphModule, min_n: int = 256, min_h: int = 4, max_h: int = 64, max_d: int = 384) -> int:
    """Replace middle-dim ``sum.dim_IntList`` on (N, H..., D) float32 tensors with zero-divmod Triton reduction."""
    fused = 0
    for n in list(gm.graph.nodes):
        if _tname(n) != "aten.sum.dim_IntList" or n.kwargs or len(n.args) < 2:
            continue
        a0, dims = n.args[0], n.args[1]
        if not (isinstance(a0, torch.fx.Node) and isinstance(dims, (list, tuple)) and len(dims) in (1, 2)):
            continue
        v, nv = a0.meta.get("val"), n.meta.get("val")
        if not (torch.is_tensor(v) and torch.is_tensor(nv)) or v.dtype != torch.float32 or nv.dtype != torch.float32:
            continue
        norm_dims = sorted(int(d) + v.ndim if int(d) < 0 else int(d) for d in dims)
        if len(norm_dims) == 1:
            if v.ndim not in (3, 4) or (v.ndim == 4 and v.shape[2] != 1) or norm_dims != [1]:
                continue
            H = v.shape[1]
            h_dims = 1
        else:
            if not v.is_contiguous():
                continue
            if v.ndim == 4 and norm_dims == [1, 2]:
                H = v.shape[1] * v.shape[2]
            elif v.ndim == 5 and v.shape[2] == 1 and norm_dims == [1, 3]:
                H = v.shape[1] * v.shape[3]
            else:
                continue
            h_dims = 2
        N, D = v.shape[0], v.shape[-1]
        if N < min_n or H < min_h or H > max_h or D < 16 or D > max_d or v.stride(-1) != 1:
            continue
        out_shp = tuple(nv.shape)
        mul_ok = False
        if (
            _tname(a0) in ("aten.mul.Tensor", "triton_mul")
            and not a0.kwargs
            and len(a0.users) == 1
            and len(a0.args) == 2
            and isinstance(a0.args[0], torch.fx.Node)
            and isinstance(a0.args[1], torch.fx.Node)
        ):
            mx, my = a0.args[0], a0.args[1]
            vx, vy = mx.meta.get("val"), my.meta.get("val")
            def _bcast_ok(vb: torch.Tensor) -> bool:
                if vb.ndim != v.ndim or vb.shape[-1] not in ((1, D) if h_dims == 2 else (D,)):
                    return False
                if not all(vb.shape[k] in (1, v.shape[k]) for k in range(v.ndim)):
                    return False
                if h_dims == 2:
                    return vb.is_contiguous() and (vb.shape[1] == v.shape[1] and vb.shape[-2] == v.shape[-2] or vb.shape[1] == 1 and vb.shape[-2] == 1)
                return vb.stride(-1) == 1
            if torch.is_tensor(vx) and torch.is_tensor(vy) and vx.dtype == torch.float32 and vy.dtype == torch.float32:
                if tuple(vx.shape) == tuple(v.shape) and vx.stride(-1) == 1 and (h_dims == 1 or vx.is_contiguous()) and _bcast_ok(vy):
                    mul_ok = True
                    args_m = (mx, my, h_dims, out_shp)
                elif tuple(vy.shape) == tuple(v.shape) and vy.stride(-1) == 1 and (h_dims == 1 or vy.is_contiguous()) and _bcast_ok(vx):
                    mul_ok = True
                    args_m = (my, mx, h_dims, out_shp)
        with gm.graph.inserting_before(n):
            if mul_ok:
                nn = gm.graph.call_function(fused_mul_mid_sum, args=args_m)
            else:
                nn = gm.graph.call_function(fused_mid_sum, args=(a0, h_dims, out_shp))
            nn.meta["val"] = nv
        n.replace_all_uses_with(nn)
        gm.graph.erase_node(n)
        if mul_ok and len(a0.users) == 0:
            gm.graph.erase_node(a0)
        fused += 1
    return fused


@triton.jit
def _mul_sum_small_k(a_ptr, b_ptr, out_ptr, M, D: tl.constexpr, BLOCK_M: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = offs < M
    base = offs * D
    acc = tl.zeros([BLOCK_M], dtype=tl.float32)
    for d in tl.static_range(D):
        va = tl.load(a_ptr + base + d, mask=mask, other=0.0)
        vb = tl.load(b_ptr + base + d, mask=mask, other=0.0)
        acc += va * vb
    tl.store(out_ptr + offs, acc, mask=mask)


def fused_mul_sum_small_last_dim(a: torch.Tensor, b: torch.Tensor, out_shape: tuple[int, ...]) -> torch.Tensor:
    """Compute ``(a * b).sum(dim=-1)`` for small ``D in (2, 3, 4)`` into ``out_shape``."""
    D = a.shape[-1]
    M = a.numel() // D
    out = torch.empty(out_shape, device=a.device, dtype=a.dtype)
    _mul_sum_small_k[(triton.cdiv(M, 256),)](a.contiguous(), b.contiguous(), out, M, D=D, BLOCK_M=256)
    return out


def _fuse_small_mul_sum_pass(gm: torch.fx.GraphModule, min_m: int = 16384) -> int:
    """Fuse ``mul(a, b) -> sum(dim=-1)`` on contiguous ``(M, D)`` with ``D in (2, 3, 4)``."""
    def _is_contig(node: torch.fx.Node) -> bool:
        v = node.meta.get("val")
        return torch.is_tensor(v) and v.is_contiguous()
    fused = 0
    for n in list(gm.graph.nodes):
        if _tname(n) != "aten.sum.dim_IntList" or n.kwargs:
            continue
        if len(n.args) < 2 or not isinstance(n.args[0], torch.fx.Node):
            continue
        mul_n = n.args[0]
        if _tname(mul_n) not in ("aten.mul.Tensor", "triton_mul") or len(mul_n.users) != 1 or mul_n.kwargs:
            continue
        if len(mul_n.args) != 2:
            continue
        a, b = mul_n.args
        if not (isinstance(a, torch.fx.Node) and isinstance(b, torch.fx.Node)):
            continue
        if _dtype(a) != torch.float32 or _dtype(b) != torch.float32:
            continue
        sa, sb = _shape(a), _shape(b)
        if sa is None or sb is None or sa != sb or len(sa) != 2:
            continue
        if not (_is_contig(a) and _is_contig(b)):
            continue
        M, D = sa
        if M < min_m or D not in (2, 3, 4):
            continue
        dims = n.args[1]
        if not isinstance(dims, (list, tuple)) or len(dims) != 1 or dims[0] not in (-1, 1):
            continue
        out_shp = _shape(n)
        if out_shp is None:
            continue
        with gm.graph.inserting_before(n):
            new_n = gm.graph.call_function(fused_mul_sum_small_last_dim, args=(a, b, out_shp))
            new_n.meta["val"] = n.meta.get("val")
        n.replace_all_uses_with(new_n)
        gm.graph.erase_node(n)
        if len(mul_n.users) == 0:
            gm.graph.erase_node(mul_n)
        fused += 1
    return fused


@triton.jit
def _mul_sum_hd_k(
    a_ptr, b_ptr, out_ptr,
    H, D: tl.constexpr, BK: tl.constexpr, BD: tl.constexpr,
):
    pid_n = tl.program_id(0)
    rd = tl.arange(0, BD)
    md = rd < D
    acc = tl.zeros([BK, BD], dtype=tl.float32)
    base_n = pid_n * H * D
    for h0 in range(0, H, BK):
        rh = h0 + tl.arange(0, BK)
        mh = rh < H
        m = mh[:, None] & md[None, :]
        offs = base_n + rh[:, None] * D + rd[None, :]
        va = tl.load(a_ptr + offs, mask=m, other=0.0)
        vb = tl.load(b_ptr + offs, mask=m, other=0.0)
        acc += va * vb
    tl.store(out_ptr + pid_n, tl.sum(acc))


def fused_mul_sum_hd(a: torch.Tensor, b: torch.Tensor, N: int, H: int, D: int, out_shape: tuple[int, ...]) -> torch.Tensor:
    """Fuse ``(a * b).sum(dim=(1, -1))`` for contiguous ``(N, H, [1...,] D)``."""
    out = torch.empty(out_shape, device=a.device, dtype=a.dtype)
    if N == 0 or H == 0 or D == 0:
        return out.zero_()
    bk = 16 if D <= 96 else 8
    nw = 8 if D <= 96 else 4
    bd = triton.next_power_of_2(D)
    _mul_sum_hd_k[(N,)](a.contiguous(), b.contiguous(), out, H, D=D, BK=bk, BD=bd, num_warps=nw)
    return out


def _fuse_mul_sum_hd_pass(gm: torch.fx.GraphModule, min_n: int = 256, min_h: int = 4, min_d: int = 32, max_d: int = 512) -> int:
    """Rule D: fuse ``mul(a, b) -> sum(dim=(1, -1))`` on ``(N, H, [1...,] D)``."""
    fused = 0
    for n in list(gm.graph.nodes):
        if _tname(n) != "aten.sum.dim_IntList" or n.kwargs or len(n.args) < 2:
            continue
        mul_n = n.args[0]
        if not isinstance(mul_n, torch.fx.Node) or _tname(mul_n) not in ("aten.mul.Tensor", "triton_mul"):
            continue
        if len(mul_n.users) != 1 or mul_n.kwargs or len(mul_n.args) != 2:
            continue
        a, b = mul_n.args
        if not (isinstance(a, torch.fx.Node) and isinstance(b, torch.fx.Node)):
            continue
        if _dtype(a) != torch.float32 or _dtype(b) != torch.float32:
            continue
        sa, sb = _shape(a), _shape(b)
        if sa is None or sb is None or sa != sb or len(sa) < 3:
            continue
        if not all(d == 1 for d in sa[2:-1]):
            continue
        N, H, D = sa[0], sa[1], sa[-1]
        if N < min_n or H < min_h or D < min_d or D > max_d:
            continue
        dims = n.args[1]
        if not isinstance(dims, (list, tuple)) or len(dims) != 2:
            continue
        norm_dims = sorted(int(d) + len(sa) if int(d) < 0 else int(d) for d in dims)
        if norm_dims != [1, len(sa) - 1]:
            continue
        av, bv = a.meta.get("val"), b.meta.get("val")
        if not (torch.is_tensor(av) and torch.is_tensor(bv) and av.is_contiguous() and bv.is_contiguous()):
            continue
        out_shp = _shape(n)
        if out_shp is None:
            continue
        with gm.graph.inserting_before(n):
            new_n = gm.graph.call_function(fused_mul_sum_hd, args=(a, b, N, H, D, out_shp))
            new_n.meta["val"] = n.meta.get("val")
        n.replace_all_uses_with(new_n)
        gm.graph.erase_node(n)
        if len(mul_n.users) == 0:
            gm.graph.erase_node(mul_n)
        fused += 1
    return fused


@triton.jit
def _sel_slice_bwd_add_k(
    other_ptr, src_ptr, out_ptr,
    AB, B: tl.constexpr, C: tl.constexpr,
    so_a, so_b,
    IS_SELECT: tl.constexpr,
    IDX_OR_START: tl.constexpr,
    END: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    pid = tl.program_id(0)
    rab = pid * BR + tl.arange(0, BR)
    rc = tl.arange(0, BC)
    mab = rab < AB
    mc = rc < C
    m = mab[:, None] & mc[None, :]
    i = rab // B
    j = rab % B
    val = tl.load(other_ptr + i[:, None] * so_a + j[:, None] * so_b + rc[None, :], mask=m, other=0.0)
    if IS_SELECT:
        ms = mab & (j == IDX_OR_START)
        sv = tl.load(src_ptr + i[:, None] * C + rc[None, :], mask=ms[:, None] & mc[None, :], other=0.0)
        val += sv
    else:
        ms = mab & (j >= IDX_OR_START) & (j < END)
        len_s = END - IDX_OR_START
        sv = tl.load(
            src_ptr + (i[:, None] * len_s + (j[:, None] - IDX_OR_START)) * C + rc[None, :],
            mask=ms[:, None] & mc[None, :],
            other=0.0,
        )
        val += sv
    tl.store(out_ptr + rab[:, None] * C + rc[None, :], val, mask=m)


def fused_sel_slice_bwd_add(
    other: torch.Tensor,
    src: torch.Tensor,
    A: int,
    B: int,
    C: int,
    is_select: bool,
    idx_or_start: int,
    end: int,
    out_shape: tuple[int, ...],
) -> torch.Tensor:
    """Fuse ``add(other, select_backward/slice_backward(src, ...))`` without zero-allocating the full tensor."""
    out = torch.empty(out_shape, device=other.device, dtype=other.dtype)
    if A == 0 or B == 0 or C == 0:
        return out
    try:
        ov = other.view(A, B, C) if other.stride(-1) == 1 else other.contiguous().view(A, B, C)
    except RuntimeError:
        ov = other.contiguous().view(A, B, C)
    bc = triton.next_power_of_2(C)
    br = 16 if bc <= 32 else 8
    _sel_slice_bwd_add_k[(triton.cdiv(A * B, br),)](
        ov, src.contiguous(), out,
        A * B, B=B, C=C, so_a=ov.stride(0), so_b=ov.stride(1),
        IS_SELECT=is_select, IDX_OR_START=idx_or_start, END=end,
        BR=br, BC=bc, num_warps=4,
    )
    return out


def _fuse_sel_slice_bwd_add_pass(gm: torch.fx.GraphModule, min_numel: int = 65536, max_b: int = 16, min_c: int = 16, max_c: int = 128) -> int:
    """Rule E: fuse single-user ``select_backward`` or ``slice_backward`` (step=1, optional view) + ``add``."""
    fused = 0
    for n in list(gm.graph.nodes):
        if _tname(n) not in ("aten.add.Tensor", "triton_add") or n.kwargs or len(n.args) != 2:
            continue
        a0, a1 = n.args[0], n.args[1]
        if not (isinstance(a0, torch.fx.Node) and isinstance(a1, torch.fx.Node)):
            continue
        nv = n.meta.get("val")
        if not torch.is_tensor(nv) or nv.dtype != torch.float32:
            continue
        add_shp = tuple(int(d) for d in nv.shape)
        if (_numel(add_shp) or 0) < min_numel:
            continue

        matched = None
        for cand, other in ((a0, a1), (a1, a0)):
            if len(cand.users) != 1 or cand.kwargs:
                continue
            ov = other.meta.get("val")
            if not torch.is_tensor(ov) or ov.dtype != torch.float32 or tuple(int(d) for d in ov.shape) != add_shp:
                continue
            if ov.ndim < 1 or ov.stride(-1) != 1:
                continue

            view_n = None
            sb = cand
            if _tname(cand) in _PASS_VIEW_OPS and cand.args and isinstance(cand.args[0], torch.fx.Node):
                sb = cand.args[0]
                if len(sb.users) != 1 or sb.kwargs:
                    continue
                view_n = cand

            st = _tname(sb)
            sbv = sb.meta.get("val")
            if not torch.is_tensor(sbv) or sbv.dtype != torch.float32 or not sbv.is_contiguous():
                continue
            sb_shp = tuple(int(d) for d in sbv.shape)
            if (_numel(sb_shp) or 0) != (_numel(add_shp) or 0):
                continue

            if st == "aten.select_backward.default" and len(sb.args) >= 4:
                src, shp, dim_raw, idx_raw = sb.args[:4]
                if not isinstance(src, torch.fx.Node) or tuple(int(d) for d in shp) != sb_shp:
                    continue
                sv = src.meta.get("val")
                if not torch.is_tensor(sv) or sv.dtype != torch.float32 or not sv.is_contiguous():
                    continue
                dim = int(dim_raw) % len(sb_shp)
                B = sb_shp[dim]
                idx = int(idx_raw) if int(idx_raw) >= 0 else B + int(idx_raw)
                if 0 <= idx < B and B <= max_b:
                    matched = (sb, view_n, other, src, dim, True, idx, idx + 1, sb_shp, sbv, ov)
                    break
            elif st == "aten.slice_backward.default" and len(sb.args) >= 6:
                src, shp, dim_raw, st_raw, end_raw, step_raw = sb.args[:6]
                if not isinstance(src, torch.fx.Node) or tuple(int(d) for d in shp) != sb_shp or int(step_raw) != 1:
                    continue
                sv = src.meta.get("val")
                if not torch.is_tensor(sv) or sv.dtype != torch.float32 or not sv.is_contiguous():
                    continue
                dim = int(dim_raw) % len(sb_shp)
                B = sb_shp[dim]
                s0 = max(0, min(int(st_raw), B)) if int(st_raw) >= 0 else max(0, B + int(st_raw))
                e0 = max(0, min(int(end_raw), B)) if int(end_raw) >= 0 else max(0, B + int(end_raw))
                if s0 < e0 and B <= max_b:
                    matched = (sb, view_n, other, src, dim, False, s0, e0, sb_shp, sbv, ov)
                    break
        if matched is None:
            continue
        sb, view_n, other, src, dim, is_sel, idx_or_start, end, sb_shp, sbv, ov = matched
        A = _numel(sb_shp[:dim]) or 1
        B = sb_shp[dim]
        C = _numel(sb_shp[dim + 1:]) or 1
        if C < min_c or C > max_c:
            continue
        try:
            ov.view(A, B, C)
        except (RuntimeError, ValueError):
            continue
        with gm.graph.inserting_before(n):
            new_n = gm.graph.call_function(
                fused_sel_slice_bwd_add, args=(other, src, A, B, C, is_sel, idx_or_start, end, sb_shp)
            )
            new_n.meta["val"] = sbv
            out_n = new_n
            if sb_shp != add_shp:
                out_n = gm.graph.call_function(torch.ops.aten.view.default, args=(new_n, list(add_shp)))
                out_n.meta["val"] = sbv.view(add_shp)
        n.replace_all_uses_with(out_n)
        gm.graph.erase_node(n)
        if view_n is not None and len(view_n.users) == 0:
            gm.graph.erase_node(view_n)
        if len(sb.users) == 0:
            gm.graph.erase_node(sb)
        fused += 1
    return fused


def apply_triton_2d_fusion(
    gm: torch.fx.GraphModule,
    min_d: int = 32,
    max_sum_d: int = 512,
    min_numel: int = 65536,
    min_bcast_ops: int = 2,
) -> tuple[torch.fx.GraphModule, dict[str, int]]:
    """Apply ``slice_backward->cat``, ``mul->sum(dim=-1)``, ``(E, K, D>=32)`` broadcast, and 1D-4D elemwise fusion."""
    if not _graph_has_only_musa_tensors(gm):
        return gm, {"noop_copy": 0, "noop_sb": 0, "size1_sum": 0, "cse": 0, "dce": 0,
                    "mm_add": 0, "sb_cat": 0, "sel_stack": 0, "sb_add": 0, "mul_sum": 0,
                    "mul_sum_hd": 0, "bcast_2d_kernels": 0, "bcast_2d_ops": 0,
                    "elem_1d_kernels": 0, "elem_1d_ops": 0, "nhd_kernels": 0,
                    "nhd_ops": 0, "pw_cat": 0, "pw_cat_clone": 0, "cat2": 0,
                    "cat2_mid_pw": 0, "outer_sum": 0, "mid_sum": 0, "small_mul_sum": 0}
    n_noop = _eliminate_noop_tocopy(gm)
    n_noop_sb = _eliminate_noop_select_backward(gm)
    n_size1_sum = _eliminate_size1_sum_pass(gm)
    n_cse = _cse_pure_pass(gm)
    n_dce = _dce_pure_pass(gm)
    n_mm_add = _fuse_mm_add_to_addmm(gm)
    n_sb_cat = _fuse_slice_backward_to_cat(gm)
    n_sel_stack = _fuse_select_backward_to_stack(gm)
    n_sb_add = _fuse_sel_slice_bwd_add_pass(gm)
    n_mul_sum = _fuse_mul_sum_pass(gm, min_d=min_d, max_d=max_sum_d, min_numel=min_numel)
    n_mul_sum_hd = _fuse_mul_sum_hd_pass(gm)
    n_bcast_k, n_bcast_ops = _fuse_3d_bcast_pass(gm, min_d=min_d, min_numel=min_numel, min_ops=min_bcast_ops)
    n_1d_k, n_1d_ops = _fuse_1d_elemwise_pass(gm, min_numel=512, min_ops=2, allow_bcast=True)
    n_nhd_k, n_nhd_ops = _fuse_nhd_mixed_pass(gm)
    n_pw_cat = _fuse_pw_cat_pass(gm, min_d=min_d, min_numel=min_numel)
    n_pw_cat_clone = _elide_clone_before_pw_cat(gm)
    n_cat2 = _fuse_cat2_lastdim_pass(gm)
    n_cat2_mid_pw = _fuse_cat2_mid_pw_pass(gm)
    n_outer_sum = _fuse_outer_sum_pass(gm)
    n_mid_sum = _fuse_mid_sum_pass(gm)
    n_small_mul_sum = _fuse_small_mul_sum_pass(gm)
    if n_noop or n_noop_sb or n_size1_sum or n_cse or n_dce or n_mm_add or n_sb_cat or n_sel_stack or n_sb_add or n_mul_sum or n_mul_sum_hd or n_bcast_k or n_1d_k or n_nhd_k or n_pw_cat or n_pw_cat_clone or n_cat2 or n_cat2_mid_pw or n_outer_sum or n_mid_sum or n_small_mul_sum:
        gm.graph.lint()
        gm.recompile()
    return gm, {
        "noop_copy": n_noop,
        "noop_sb": n_noop_sb,
        "size1_sum": n_size1_sum,
        "cse": n_cse,
        "dce": n_dce,
        "mm_add": n_mm_add,
        "sb_cat": n_sb_cat,
        "sel_stack": n_sel_stack,
        "sb_add": n_sb_add,
        "mul_sum": n_mul_sum,
        "mul_sum_hd": n_mul_sum_hd,
        "bcast_2d_kernels": n_bcast_k,
        "bcast_2d_ops": n_bcast_ops,
        "elem_1d_kernels": n_1d_k,
        "elem_1d_ops": n_1d_ops,
        "nhd_kernels": n_nhd_k,
        "nhd_ops": n_nhd_ops,
        "pw_cat": n_pw_cat,
        "cat2_lastdim": n_cat2,
        "cat2_mid_pw": n_cat2_mid_pw,
        "outer_sum": n_outer_sum,
        "mid_sum": n_mid_sum,
        "small_mul_sum": n_small_mul_sum,
    }
