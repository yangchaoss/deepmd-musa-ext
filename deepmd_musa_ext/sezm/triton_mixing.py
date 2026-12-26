"""Triton Tensor Core callbacks for ``libsezm_mixing.so``.

Registers ``sezm_mixing_set_bmm_cb`` and ``sezm_mixing_set_wgrad_cb`` on
``libsezm_mixing.so`` to accelerate ``lt_block_bmm_f32`` and ``lt_weight_grad_f32``
for ``N, K >= 64`` (e.g. ``m0=128, m1=192`` or ``C=128`` ``512, 768``) using
pipelined Triton ``tl.dot`` in ``tf32`` or ``bf16`` mode, while returning ``-999``
to fall back to ``.mu`` FP32 SIMT kernels for ``gw`` and smaller shapes.
"""

from __future__ import annotations

import ctypes
import torch
import triton
import triton.language as tl

_C_VP = ctypes.c_void_p
_C_SZ = ctypes.c_size_t
_C_I = ctypes.c_int
_C_L = ctypes.c_long

_BMM_CB_TYPE = ctypes.CFUNCTYPE(
    _C_I,
    _C_VP, _C_VP, _C_VP, _C_VP,
    _C_I, _C_L, _C_L, _C_L,
    _C_L, _C_L, _C_L, _C_L,
    _C_L, _C_L, _C_L, _C_L,
    _C_I, _C_I, _C_VP, _C_SZ, _C_VP,
)

_WGRAD_CB_TYPE = ctypes.CFUNCTYPE(
    _C_I,
    _C_VP, _C_VP, _C_VP,
    _C_I, _C_L, _C_L, _C_L,
    _C_L, _C_L, _C_L,
    _C_L, _C_L, _C_L,
    _C_I, _C_VP, _C_SZ, _C_VP,
)

# Keep strong references to active ctypes callbacks so GC cannot collect them.
_ACTIVE_CBS: dict[int, tuple[object, object]] = {}
_ACTIVE_BF16_WG_CBS: dict[int, tuple[object, object]] = {}
_ACTIVE_BF16_BMM_CBS: dict[int, tuple[object, object]] = {}


class _PtrWrap:
    def __init__(self, ptr: int, dtype: torch.dtype = torch.float32) -> None:
        self._ptr = ptr
        self._dtype = dtype

    def data_ptr(self) -> int:
        return self._ptr

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype


@triton.jit
def _triton_bmm_k(
    A_ptr, B_ptr, C_ptr, D_ptr,
    M, N: tl.constexpr, K: tl.constexpr,
    lda, ldb, ldc, ldd, sa, sb, sc, sd,
    ADD: tl.constexpr, TRANS_B: tl.constexpr, USE_BF16: tl.constexpr, ALLOW_TF32: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)
    Ab = A_ptr + pid_b * sa
    Bb = B_ptr + pid_b * sb
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        mk = offs_k < K
        a = tl.load(Ab + offs_m[:, None] * lda + offs_k[None, :], mask=mask_m[:, None] & mk[None, :], other=0.0)
        if TRANS_B:
            b = tl.load(Bb + offs_n[None, :] * ldb + offs_k[:, None], mask=mask_n[None, :] & mk[:, None], other=0.0)
        else:
            b = tl.load(Bb + offs_k[:, None] * ldb + offs_n[None, :], mask=mk[:, None] & mask_n[None, :], other=0.0)
        if USE_BF16:
            acc += tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16))
        else:
            acc += tl.dot(a, b, allow_tf32=ALLOW_TF32)
    if ADD:
        Cb = C_ptr + pid_b * sc
        c = tl.load(Cb + offs_m[:, None] * ldc + offs_n[None, :], mask=mask_m[:, None] & mask_n[None, :], other=0.0)
        acc = acc + c
    Db = D_ptr + pid_b * sd
    tl.store(Db + offs_m[:, None] * ldd + offs_n[None, :], acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _triton_wg_s1_k(
    A_ptr, B_ptr, P_ptr,
    M: tl.constexpr, N: tl.constexpr, K,
    lda, ldb, sa, sb, SK: tl.constexpr,
    USE_BF16: tl.constexpr, ALLOW_TF32: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    pid_bsk = tl.program_id(1)
    pid_b = pid_bsk // SK
    pid_sk = pid_bsk % SK
    tiles_n = tl.cdiv(N, BN)
    pid_m = pid_mn // tiles_n
    pid_n = pid_mn % tiles_n
    k_per = tl.cdiv(K, SK)
    k0 = pid_sk * k_per
    k1 = tl.minimum(k0 + k_per, K)
    Ab = A_ptr + pid_b * sa
    Bb = B_ptr + pid_b * sb
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mm = offs_m < M
    mn = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kb in range(k0, k1, BK):
        offs_k = kb + tl.arange(0, BK)
        mk = offs_k < k1
        a = tl.load(Ab + offs_k[None, :] * lda + offs_m[:, None], mask=mk[None, :] & mm[:, None], other=0.0)
        b = tl.load(Bb + offs_k[:, None] * ldb + offs_n[None, :], mask=mk[:, None] & mn[None, :], other=0.0)
        if USE_BF16:
            acc += tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16))
        else:
            acc += tl.dot(a, b, allow_tf32=ALLOW_TF32)
    tl.store(P_ptr + pid_bsk * M * N + offs_m[:, None] * N + offs_n[None, :], acc, mask=mm[:, None] & mn[None, :])


@triton.jit
def _triton_wg_s2_k(P_ptr, C_ptr, batch, M: tl.constexpr, N: tl.constexpr, ldc, sc, SK: tl.constexpr, ACC: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * 256 + tl.arange(0, 256)
    mn = M * N
    mask = offs < batch * mn
    b = offs // mn
    rem = offs % mn
    r = rem // N
    c = rem % N
    acc = tl.zeros((256,), dtype=tl.float32)
    for sk in range(0, SK):
        acc += tl.load(P_ptr + (b * SK + sk) * mn + rem, mask=mask, other=0.0)
    c_off = b * sc + r * ldc + c
    if ACC:
        acc += tl.load(C_ptr + c_off, mask=mask, other=0.0)
    tl.store(C_ptr + c_off, acc, mask=mask)


def _pick_sk(max_sk: int) -> int:
    for cand in (168, 112, 56, 28, 14, 8, 4, 2, 1):
        if max_sk >= cand:
            return cand
    return 0


def register_triton_mixing(lib: ctypes.CDLL, mode: str | None = "tf32") -> None:
    """Register (or clear when ``mode`` is ``None``/``'off'``) Triton mixing callbacks."""
    lib.sezm_mixing_set_bmm_cb.argtypes = [_BMM_CB_TYPE]
    lib.sezm_mixing_set_wgrad_cb.argtypes = [_WGRAD_CB_TYPE]

    if mode is None or mode == "off":
        lib.sezm_mixing_set_bmm_cb(_BMM_CB_TYPE(0))
        lib.sezm_mixing_set_wgrad_cb(_WGRAD_CB_TYPE(0))
        _ACTIVE_CBS.pop(id(lib), None)
        return

    if mode not in ("tf32", "bf16"):
        raise ValueError(f"Unsupported triton_mixing mode={mode!r}; expected 'tf32', 'bf16', or 'off'")

    use_bf16 = mode == "bf16"
    allow_tf32 = mode == "tf32"
    wg_nw, wg_ns = (4, 2) if use_bf16 else (8, 3)

    def bmm_cb(A, B, C, D, batch, M, N, K, lda, ldb, ldc, ldd, sa, sb, sc, sd, trans_b, add, ws, ws_bytes, stream):
        if M < 1024 or N < 64 or K < 64 or (N % 64) != 0 or (K % 32) != 0:
            return -999
        grid = (triton.cdiv(M, 128), triton.cdiv(N, 64), batch)
        _triton_bmm_k[grid](
            _PtrWrap(A), _PtrWrap(B), _PtrWrap(C if C else A), _PtrWrap(D),
            M, N, K, lda, ldb, ldc, ldd, sa, sb, sc, sd,
            bool(add), bool(trans_b), use_bf16, allow_tf32,
            128, 64, 32, num_warps=8, num_stages=3,
        )
        return 0

    def wg_cb(A, B, C, batch, m, n, K, lda, ldb, ldc, sa, sb, sc, acc, ws, ws_bytes, stream):
        if K < 4096 or m < 64 or n < 64 or (m % 64) != 0 or (n % 64) != 0 or ws == 0:
            return -999
        max_sk = int(ws_bytes // (batch * m * n * 4))
        sk = _pick_sk(max_sk)
        if sk < 1:
            return -999
        grid1 = (triton.cdiv(m, 64) * triton.cdiv(n, 64), batch * sk)
        _triton_wg_s1_k[grid1](
            _PtrWrap(A), _PtrWrap(B), _PtrWrap(ws),
            m, n, K, lda, ldb, sa, sb, sk, use_bf16, allow_tf32,
            64, 64, 32, num_warps=wg_nw, num_stages=wg_ns,
        )
        _triton_wg_s2_k[(triton.cdiv(batch * m * n, 256),)](
            _PtrWrap(ws), _PtrWrap(C), batch, m, n, ldc, sc, sk, bool(acc), num_warps=4,
        )
        return 0

    c_bmm = _BMM_CB_TYPE(bmm_cb)
    c_wg = _WGRAD_CB_TYPE(wg_cb)
    _ACTIVE_CBS[id(lib)] = (c_bmm, c_wg)
    lib.sezm_mixing_set_bmm_cb(c_bmm)
    lib.sezm_mixing_set_wgrad_cb(c_wg)


@triton.jit
def _triton_bf16_wg_s1_k(
    A_ptr, B_ptr, WS_ptr,
    M: tl.constexpr, N: tl.constexpr, K,
    lda, ldb,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(N, BN)
    mn = pid % (num_m * num_n)
    sk_id = pid // (num_m * num_n)
    pid_m = mn // num_n
    pid_n = mn % num_n
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    k_per = tl.cdiv(K, SPLIT_K)
    k0 = sk_id * k_per
    k1 = tl.minimum(k0 + k_per, K)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(k0, k1, BK):
        rk = k + tl.arange(0, BK)
        mask_k = rk < k1
        a = tl.load(A_ptr + rk[None, :] * lda + rm[:, None], mask=mask_k[None, :] & (rm[:, None] < M), other=0.0)
        b = tl.load(B_ptr + rk[:, None] * ldb + rn[None, :], mask=mask_k[:, None] & (rn[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)
    ws_off = sk_id * M * N + rm[:, None] * N + rn[None, :]
    tl.store(WS_ptr + ws_off, acc, mask=(rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def _triton_bf16_wg_s2_k(
    WS_ptr, C_ptr,
    MN: tl.constexpr, SPLIT_K: tl.constexpr, ACC: tl.constexpr, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < MN
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(0, SPLIT_K):
        acc += tl.load(WS_ptr + s * MN + offs, mask=m, other=0.0)
    if ACC:
        acc += tl.load(C_ptr + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(C_ptr + offs, acc.to(tl.bfloat16), mask=m)


def register_triton_bf16_wgrad(lib, fallback_ptr: int) -> None:
    """Register Triton split-K BF16 wgrad callback for native_bf16 mixing."""
    fallback = _WGRAD_CB_TYPE(fallback_ptr)

    def wg_bf16_cb(A, B, C, batch, m, n, K, lda, ldb, ldc, sa, sb, sc, acc, ws, ws_bytes, stream):
        if batch == 1 and K >= 1024 and ldc == n and ws:
            if m == 384 and n == 384:
                sk, BM, BN, BK, nw, ns = (28, 64, 64, 64, 8, 2) if ws_bytes >= 28 * 384 * 384 * 4 else (14, 64, 64, 32, 4, 3)
            elif m == 256 and n == 256:
                sk, BM, BN, BK, nw, ns = (42, 64, 64, 64, 8, 2) if ws_bytes >= 42 * 256 * 256 * 4 else (28, 64, 64, 32, 4, 3)
            elif m == 192 and n == 192:
                sk, BM, BN, BK, nw, ns = (112, 64, 64, 64, 8, 2) if ws_bytes >= 112 * 192 * 192 * 4 else (56, 64, 64, 32, 4, 3)
            elif m == 128 and n == 128:
                sk, BM, BN, BK, nw, ns = 84, 64, 64, 64, 8, 2
            elif m == 96 and n == 96:
                sk, BM, BN, BK, nw, ns = 84, 32, 32, 64, 4, 2
            elif m == 64 and n == 128:
                sk, BM, BN, BK, nw, ns = (168, 64, 64, 64, 8, 2) if ws_bytes >= 168 * 64 * 128 * 4 else (112, 64, 64, 64, 8, 2)
            elif m == 64 and n == 192:
                sk, BM, BN, BK, nw, ns = (112, 64, 64, 64, 8, 2) if ws_bytes >= 112 * 64 * 192 * 4 else (56, 64, 64, 32, 4, 3)
            elif m == 32 and n == 96:
                sk, BM, BN, BK, nw, ns = (168, 32, 32, 64, 4, 2) if ws_bytes >= 168 * 32 * 96 * 4 else (112, 32, 32, 64, 4, 2)
            else:
                return fallback(A, B, C, batch, m, n, K, lda, ldb, ldc, sa, sb, sc, acc, ws, ws_bytes, stream)
            if ws_bytes < sk * m * n * 4:
                return fallback(A, B, C, batch, m, n, K, lda, ldb, ldc, sa, sb, sc, acc, ws, ws_bytes, stream)
            pA = _PtrWrap(A, torch.bfloat16)
            pB = _PtrWrap(B, torch.bfloat16)
            pC = _PtrWrap(C, torch.bfloat16)
            pW = _PtrWrap(ws, torch.float32)
            g1 = (triton.cdiv(m, BM) * triton.cdiv(n, BN) * sk,)
            _triton_bf16_wg_s1_k[g1](pA, pB, pW, m, n, K, lda, ldb, BM, BN, BK, sk, num_warps=nw, num_stages=ns)
            g2 = (triton.cdiv(m * n, 256),)
            _triton_bf16_wg_s2_k[g2](pW, pC, m * n, sk, 1 if acc else 0, 256, num_warps=4)
            return 0
        return fallback(A, B, C, batch, m, n, K, lda, ldb, ldc, sa, sb, sc, acc, ws, ws_bytes, stream)

    c_wg = _WGRAD_CB_TYPE(wg_bf16_cb)
    _ACTIVE_BF16_WG_CBS[id(lib)] = (c_wg, fallback)
    lib.sezm_mixing_set_wgrad_bf16_cb(c_wg)


@triton.jit
def _triton_bf16_bmm_k(
    A_ptr, B_ptr, C_ptr, D_ptr,
    M, N: tl.constexpr, K: tl.constexpr,
    lda, ldb, ldc, ldd,
    TRANS_B: tl.constexpr, ADD: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mm = rm < M
    mn = rn < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        rk = k + tl.arange(0, BK)
        mk = rk < K
        a = tl.load(A_ptr + rm[:, None] * lda + rk[None, :], mask=mm[:, None] & mk[None, :], other=0.0)
        if TRANS_B:
            b = tl.load(B_ptr + rn[None, :] * ldb + rk[:, None], mask=mk[:, None] & mn[None, :], other=0.0)
        else:
            b = tl.load(B_ptr + rk[:, None] * ldb + rn[None, :], mask=mk[:, None] & mn[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
    if ADD:
        c = tl.load(C_ptr + rm[:, None] * ldc + rn[None, :], mask=mm[:, None] & mn[None, :], other=0.0).to(tl.float32)
        acc += c
    tl.store(D_ptr + rm[:, None] * ldd + rn[None, :], acc.to(tl.bfloat16), mask=mm[:, None] & mn[None, :])


def register_triton_bf16_bmm(lib, fallback_ptr: int) -> None:
    """Register Triton BF16 BMM callback for native_bf16 mixing."""
    fallback = _BMM_CB_TYPE(fallback_ptr)

    def bmm_bf16_cb(
        A, B, C, D, batch, M, N, K,
        lda, ldb, ldc, ldd, sa, sb, sc, sd,
        trans_b, add, ws, ws_bytes, stream,
    ):
        if batch == 1 and M >= 1024:
            if N == 384 and K == 384 and (not (trans_b and add)):
                BM, BN, BK, nw, ns = 64, 128, 32, 8, 3
            elif (N in (128, 192, 256, 384) and K == N) or (N in (128, 192) and K == 64) or (N == 64 and K == 192):
                BM, BN, BK, nw, ns = 128, 64, 32, 8, 3
            elif N == 96 and K == 32:
                BM, BN, BK, nw, ns = 64, 64, 32, 4, 3
            elif (N == 32 and K == 96) or (N == 64 and K == 128):
                BM, BN, BK, nw, ns = 128, 32, 32, 8, 3
            else:
                return fallback(
                    A, B, C, D, batch, M, N, K,
                    lda, ldb, ldc, ldd, sa, sb, sc, sd,
                    trans_b, add, ws, ws_bytes, stream,
                )
            pA = _PtrWrap(A, torch.bfloat16)
            pB = _PtrWrap(B, torch.bfloat16)
            pC = _PtrWrap(C if (add and C) else D, torch.bfloat16)
            pD = _PtrWrap(D, torch.bfloat16)
            grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
            _triton_bf16_bmm_k[grid](
                pA, pB, pC, pD, M, N, K, lda, ldb, ldc, ldd,
                1 if trans_b else 0, 1 if add else 0,
                BM, BN, BK, num_warps=nw, num_stages=ns,
            )
            return 0
        return fallback(
            A, B, C, D, batch, M, N, K,
            lda, ldb, ldc, ldd, sa, sb, sc, sd,
            trans_b, add, ws, ws_bytes, stream,
        )

    c_bmm = _BMM_CB_TYPE(bmm_bf16_cb)
    _ACTIVE_BF16_BMM_CBS[id(lib)] = (c_bmm, fallback)
    lib.sezm_mixing_set_bmm_bf16_cb(c_bmm)
