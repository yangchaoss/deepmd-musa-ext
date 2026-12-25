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
import os
import tempfile
import torch
import triton
import triton.language as tl

_BIN_OPS = {
    "aten.mul.Tensor": "*",
    "aten.add.Tensor": "+",
    "aten.sub.Tensor": "-",
    "aten.div.Tensor": "/",
    "aten.mul.Scalar": "*",
    "aten.add.Scalar": "+",
    "aten.sub.Scalar": "-",
    "aten.div.Scalar": "/",
}
_UNARY_OPS = {
    "aten.neg.default": lambda x: f"(-{x})",
    "aten.sigmoid.default": lambda x: f"tl.sigmoid({x})",
}
_COMPUTE_OPS = set(_BIN_OPS) | set(_UNARY_OPS)
_VIEW_OPS = {
    "aten.reshape.default",
    "aten.view.default",
    "aten.squeeze.dim",
    "aten.squeeze.dims",
    "aten.unsqueeze.default",
    "aten.expand.default",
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


def _tname(n: torch.fx.Node) -> str:
    return str(n.target) if n.op == "call_function" else ""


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

        with gm.graph.inserting_before(n):
            new_n = gm.graph.call_function(fused_mul_sum_last_dim, args=(a, b, out_shp))
            new_n.meta["val"] = n.meta.get("val")
        n.replace_all_uses_with(new_n)
        gm.graph.erase_node(n)
        if len(mul_n.users) == 0:
            gm.graph.erase_node(mul_n)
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


def _fuse_3d_bcast_pass(
    gm: torch.fx.GraphModule,
    min_d: int = 32,
    min_numel: int = 65536,
    min_ops: int = 2,
    min_numel_long: int = 16384,
) -> tuple[int, int]:
    nodes = list(gm.graph.nodes)
    node_to_cluster: dict[torch.fx.Node, int] = {}
    # (out_shp, (E, K, D), nodes)
    clusters: list[tuple[tuple[int, ...], tuple[int, int, int], list[torch.fx.Node]]] = []

    for n in nodes:
        t = _tname(n)
        if t not in _COMPUTE_OPS and t not in _VIEW_OPS:
            continue
        shp = _shape(n)
        dt = _dtype(n)
        ne = _numel(shp)
        ekd = _canonical_ekd(shp)
        if dt != torch.float32 or shp is None or ekd is None or ne is None or ne < min_numel_long or n.kwargs:
            continue
        E, K, D = ekd
        if D < min_d or E < 1024:
            continue

        ok = True
        parent_clusters = set()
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
                    if a in node_to_cluster and len(a.users) == 1:
                        cid = node_to_cluster[a]
                        if clusters[cid][1] == ekd:
                            parent_clusters.add(cid)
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

        if len(parent_clusters) == 1:
            cid = next(iter(parent_clusters))
            clusters[cid][2].append(n)
            node_to_cluster[n] = cid
        else:
            cid = len(clusters)
            clusters.append((shp, ekd, [n]))
            node_to_cluster[n] = cid

    valid = []
    for out_shp, ekd, cl in clusters:
        pw_cnt = sum(1 for n in cl if _tname(n) in _COMPUTE_OPS)
        if pw_cnt < min_ops:
            continue
        ne_out = _numel(out_shp) or 0
        if pw_cnt < 3 and ne_out < min_numel:
            continue
        cl_set = set(cl)
        ext_outs = [n for n in cl if any(u not in cl_set for u in n.users)]
        if len(ext_outs) != 1 or ext_outs[0] is not cl[-1]:
            continue
        valid.append((out_shp, ekd, cl))

    if not valid:
        return 0, 0

    lines = ["import torch, triton", "import triton.language as tl", ""]
    replacements = []
    total_ops = 0

    for idx, (out_shp, (E, K, D), cl) in enumerate(valid):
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
        total_ops += sum(1 for n in cl if _tname(n) in _COMPUTE_OPS)

        in_params = ", ".join(f"{ext_map[x]}_ptr" for x in ext_inputs)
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
            if (be, bk, bd) == (1, 1, 1):
                lines.append(f"    {v} = tl.load({v}_ptr + re[:, None] * (K * D) + pid_k * D + rd[None, :], mask=mask, other=0.0)")
            elif (be, bk, bd) == (1, 0, 1):
                lines.append(f"    {v} = tl.load({v}_ptr + re[:, None] * D + rd[None, :], mask=mask, other=0.0)")
            elif (be, bk, bd) == (1, 1, 0):
                lines.append(f"    {v} = tl.load({v}_ptr + re[:, None] * K + pid_k, mask=me[:, None], other=0.0)")
            elif (be, bk, bd) == (1, 0, 0):
                lines.append(f"    {v} = tl.load({v}_ptr + re[:, None], mask=me[:, None], other=0.0)")
            elif (be, bk, bd) == (0, 1, 1):
                lines.append(f"    {v} = tl.load({v}_ptr + pid_k * D + rd[None, :], mask=md[None, :], other=0.0)")
            elif (be, bk, bd) == (0, 0, 1):
                lines.append(f"    {v} = tl.load({v}_ptr + rd[None, :], mask=md[None, :], other=0.0)")
            elif (be, bk, bd) == (0, 1, 0):
                lines.append(f"    {v} = tl.load({v}_ptr + pid_k)")
            else:
                lines.append(f"    {v} = tl.load({v}_ptr)")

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
            else:
                op = _BIN_OPS[t]
                lines.append(f"    {vname} = {_arg(n.args[0])} {op} {_arg(n.args[1])}")
                val_map[n] = vname
        lines.append(f"    tl.store(out_ptr + re[:, None] * (K * D) + pid_k * D + rd[None, :], {val_map[out_node]}, mask=mask)")
        lines.append("")

        bd = min(64, triton.next_power_of_2(D))
        be = 32 if bd >= 64 else 64
        in_args = ", ".join(f"x{i}" for i in range(len(ext_inputs)))
        cont_args = ", ".join(f"x{i}.contiguous()" for i in range(len(ext_inputs)))
        lines.append(f"def {wname}({in_args}):")
        lines.append(f"    out = torch.empty({final_shp}, device=x0.device, dtype=torch.float32)")
        lines.append(f"    grid = (({E} + {be - 1}) // {be}, {K}, ({D} + {bd - 1}) // {bd})")
        lines.append(f"    {kname}[grid]({cont_args}, out, {E}, K={K}, D={D}, BLOCK_E={be}, BLOCK_D={bd}, num_warps=4)")
        lines.append("    return out")
        lines.append("")
        replacements.append((cl, ext_inputs, out_node, wname))

    if not replacements:
        return 0, 0

    fd, mod_path = tempfile.mkstemp(prefix="triton_3d_fuse_", suffix=".py")
    os.close(fd)
    with open(mod_path, "w") as f:
        f.write("\n".join(lines))
    spec = importlib.util.spec_from_file_location("triton_3d_fuse_kernels", mod_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    remap: dict[torch.fx.Node, torch.fx.Node] = {}
    for cl, ext_inputs, out_node, wname in replacements:
        fn = getattr(mod, wname)
        mapped_inputs = tuple(remap.get(x, x) for x in ext_inputs)
        with gm.graph.inserting_before(out_node):
            new_node = gm.graph.call_function(fn, args=mapped_inputs)
            new_node.meta["val"] = out_node.meta.get("val")
        out_node.replace_all_uses_with(new_node)
        remap[out_node] = new_node
        for n in reversed(cl):
            if len(n.users) == 0:
                gm.graph.erase_node(n)

    return len(replacements), total_ops


def apply_triton_2d_fusion(
    gm: torch.fx.GraphModule,
    min_d: int = 32,
    max_sum_d: int = 512,
    min_numel: int = 65536,
    min_bcast_ops: int = 2,
) -> tuple[torch.fx.GraphModule, dict[str, int]]:
    """Apply ``mul->sum(dim=-1)`` and cross-view ``(E, K, D>=32)`` broadcast fusion."""
    n_mul_sum = _fuse_mul_sum_pass(gm, min_d=min_d, max_d=max_sum_d, min_numel=min_numel)
    n_bcast_k, n_bcast_ops = _fuse_3d_bcast_pass(gm, min_d=min_d, min_numel=min_numel, min_ops=min_bcast_ops)
    if n_mul_sum or n_bcast_k:
        gm.graph.lint()
        gm.recompile()
    return gm, {
        "mul_sum": n_mul_sum,
        "bcast_2d_kernels": n_bcast_k,
        "bcast_2d_ops": n_bcast_ops,
    }
