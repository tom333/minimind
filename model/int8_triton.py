"""
Noyaux Triton de l'entraînement en entiers (model/int8.py) : moins de passages en mémoire que le calcul composé
d'opérations PyTorch, qui reperdait tout le gain des cœurs tensoriels int8 (fiche 31).

    quant_rows(x)     x [R, C] → q [R, C] int8, s [R]      une échelle par ligne, en une seule lecture de x
    quant_cols_t(x)   x [R, C] → qᵀ [C, R] int8, s [C]     une échelle par colonne (le long des lignes, c.-à-d. des
                                                            tokens) ; la transposée est écrite directement
    scaled_mm(a, b)   a [M, K], b [N, K] int8 → (a · bᵀ) × sa × sb    remise à l'échelle dans le produit lui-même :
                                                            aucun résultat entier sur 32 bits n'est écrit en mémoire

Le produit reprend le noyau _scaled_int8_mm_kernel de torchao (Meta, licence BSD 3-Clause,
torchao/prototype/quantized_training/int8_mm.py), avec des configurations adaptées à la mémoire partagée d'Ampere
grand public (sm_86, 99 Ko par bloc). Chaque noyau est un opérateur PyTorch (torch.library) : torch.compile les
appelle sans chercher à les tracer.
"""

import torch
import triton
import triton.language as tl
from torch import Tensor

# (BLOCK_M, BLOCK_N, BLOCK_K, étages, warps) ; int8 : 1 octet par valeur, tuiles de 16 à 24 Ko par étage
_MM_CONFIGS = [
    triton.Config(dict(BLOCK_M=m, BLOCK_N=n, BLOCK_K=k), num_stages=s, num_warps=w)
    for m, n, k, s, w in [
        (128, 128, 64, 4, 4),
        (128, 128, 64, 4, 8),
        (128, 256, 64, 3, 8),
        (256, 128, 64, 3, 8),
        (64, 128, 64, 4, 4),
        (128, 64, 64, 4, 4),
        (128, 128, 128, 3, 8),
        (64, 64, 64, 4, 4),
    ]
]


@triton.autotune(configs=_MM_CONFIGS, key=["M", "N", "K"])
@triton.jit
def _scaled_mm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    sa_ptr,
    sb_ptr,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr = 8,
):
    pid = tl.program_id(0)
    grid_m, grid_n = tl.cdiv(M, BLOCK_M), tl.cdiv(N, BLOCK_N)
    width = (
        GROUP_M * grid_n
    )  # ordre des blocs regroupé : meilleure réutilisation du cache L2
    group = pid // width
    size = min(grid_m - group * GROUP_M, GROUP_M)
    pid_m = group * GROUP_M + (pid % size)
    pid_n = (pid % width) // size
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ram = tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M)
    rbn = tl.max_contiguous(tl.multiple_of(rn % N, BLOCK_N), BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    a = a_ptr + ram[:, None] * K + rk[None, :]  # a [M, K] rangée par lignes
    b = (
        b_ptr + rbn[None, :] * K + rk[:, None]
    )  # b [N, K] rangée par lignes = bᵀ [K, N] rangée par colonnes
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for k in range(0, K, BLOCK_K):
        mask_k = (k + rk) < K
        acc += tl.dot(
            tl.load(a, mask=mask_k[None, :], other=0),
            tl.load(b, mask=mask_k[:, None], other=0),
        )
        a += BLOCK_K
        b += BLOCK_K
    sa = tl.load(sa_ptr + rm, mask=rm < M, other=0.0)
    sb = tl.load(sb_ptr + rn, mask=rn < N, other=0.0)
    out = acc.to(tl.float32) * sa[:, None] * sb[None, :]
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    tl.store(
        c_ptr + rm[:, None] * N + rn[None, :], out.to(c_ptr.dtype.element_ty), mask=mask
    )


# Arrondis : réglages (lignes par programme, tuiles, fils) choisis par Triton à la première exécution, par forme.
@triton.autotune(configs=[triton.Config({}, num_warps=w) for w in (4, 8, 16)], key=["C", "ROWS"])
@triton.jit
def _quant_rows_kernel(x_ptr, q_ptr, s_ptr, seed_ptr, R, C, stride, QMAX: tl.constexpr, STOCHASTIC: tl.constexpr,
                       BLOCK_C: tl.constexpr, ROWS: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK_C)
    mask = (rows[:, None] < R) & (cols[None, :] < C)
    x = tl.load(x_ptr + rows[:, None] * stride + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    s = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-12) / QMAX
    y = x / s[:, None]
    if STOCHASTIC:  # arrondi au hasard, sans biais : vers le haut avec une probabilité égale à la partie décimale
        y = tl.floor(y + tl.rand(tl.load(seed_ptr), rows[:, None] * C + cols[None, :]))
    else:
        y = tl.floor(y + 0.5)
    y = tl.minimum(tl.maximum(y, -QMAX), QMAX)
    tl.store(q_ptr + rows[:, None] * C + cols[None, :], y.to(tl.int8), mask=mask)
    tl.store(s_ptr + rows, s, mask=rows < R)


@triton.autotune(configs=[triton.Config(dict(BLOCK_R=r, BLOCK_C=c), num_warps=w)
                          for r in (16, 32) for c in (64, 128) for w in (4, 8)], key=["R", "C"])
@triton.jit
def _col_absmax_kernel(x_ptr, amax_ptr, R, C, stride, ROWS_PER_PROG: tl.constexpr, BLOCK_R: tl.constexpr,
                       BLOCK_C: tl.constexpr):
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    m = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for r0 in range(tl.program_id(0) * ROWS_PER_PROG, (tl.program_id(0) + 1) * ROWS_PER_PROG, BLOCK_R):
        rows = r0 + tl.arange(0, BLOCK_R)
        mask = (rows[:, None] < R) & (cols[None, :] < C)
        x = tl.load(x_ptr + rows[:, None] * stride + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        m = tl.maximum(m, tl.max(tl.abs(x), axis=0))
    tl.atomic_max(amax_ptr + cols, m, mask=cols < C)  # maximum : répéter le noyau (réglage) ne change rien


@triton.autotune(configs=[triton.Config(dict(BLOCK_R=r, BLOCK_C=c), num_warps=w)
                          for r in (64, 128) for c in (32, 64) for w in (4, 8)], key=["R", "C"])
@triton.jit
def _quant_cols_t_kernel(x_ptr, amax_ptr, q_ptr, seed_ptr, R, C, stride, QMAX: tl.constexpr,
                         STOCHASTIC: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = (rows[:, None] < R) & (cols[None, :] < C)
    x = tl.load(x_ptr + rows[:, None] * stride + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    s = tl.maximum(tl.load(amax_ptr + cols, mask=cols < C, other=1.0), 1e-12) / QMAX
    y = x / s[None, :]
    if STOCHASTIC:
        y = tl.floor(y + tl.rand(tl.load(seed_ptr), rows[:, None] * C + cols[None, :]))
    else:
        y = tl.floor(y + 0.5)
    y = tl.minimum(tl.maximum(y, -QMAX), QMAX).to(tl.int8)
    mask_t = (cols[:, None] < C) & (rows[None, :] < R)
    tl.store(q_ptr + cols[:, None] * R + rows[None, :], tl.trans(y), mask=mask_t)  # qᵀ [C, R]


def _seed(device):
    return torch.randint(0, 2**31 - 1, (1,), device=device, dtype=torch.int32)


@torch.library.custom_op("minimind::quant_rows", mutates_args=())
def quant_rows(x: Tensor, qmax: int, stochastic: bool) -> tuple[Tensor, Tensor]:
    assert x.dim() == 2 and x.stride(1) == 1
    R, C = x.shape
    q = torch.empty(R, C, device=x.device, dtype=torch.int8)
    s = torch.empty(R, device=x.device, dtype=torch.float32)
    block_c = triton.next_power_of_2(C)
    rows = max(2, min(8, 8192 // block_c))  # lignes par programme : ~8 000 valeurs par programme
    _quant_rows_kernel[(triton.cdiv(R, rows),)](x, q, s, _seed(x.device), R, C, x.stride(0), QMAX=qmax,
                                                 STOCHASTIC=stochastic, BLOCK_C=block_c, ROWS=rows)
    return q, s


@quant_rows.register_fake
def _(x, qmax, stochastic):
    return x.new_empty(x.shape, dtype=torch.int8), x.new_empty(
        x.shape[0], dtype=torch.float32
    )


@torch.library.custom_op("minimind::quant_cols_t", mutates_args=())
def quant_cols_t(x: Tensor, qmax: int, stochastic: bool) -> tuple[Tensor, Tensor]:
    assert x.dim() == 2 and x.stride(1) == 1
    R, C = x.shape
    amax = torch.zeros(C, device=x.device, dtype=torch.float32)
    rows_per_prog = 1024
    _col_absmax_kernel[lambda m: (triton.cdiv(R, rows_per_prog), triton.cdiv(C, m["BLOCK_C"]))](
        x, amax, R, C, x.stride(0), ROWS_PER_PROG=rows_per_prog)
    q = torch.empty(C, R, device=x.device, dtype=torch.int8)
    _quant_cols_t_kernel[lambda m: (triton.cdiv(R, m["BLOCK_R"]), triton.cdiv(C, m["BLOCK_C"]))](
        x, amax, q, _seed(x.device), R, C, x.stride(0), QMAX=qmax, STOCHASTIC=stochastic)
    return q, amax.clamp(min=1e-12) / qmax


@quant_cols_t.register_fake
def _(x, qmax, stochastic):
    return x.new_empty((x.shape[1], x.shape[0]), dtype=torch.int8), x.new_empty(
        x.shape[1], dtype=torch.float32
    )


@torch.library.custom_op("minimind::scaled_mm", mutates_args=())
def scaled_mm(
    a: Tensor, b: Tensor, sa: Tensor, sb: Tensor, out_dtype: torch.dtype
) -> Tensor:
    """(a · bᵀ) × sa[:, None] × sb[None, :], a [M, K] et b [N, K] int8 rangées par lignes."""
    assert a.is_contiguous() and b.is_contiguous() and a.shape[1] == b.shape[1]
    M, K = a.shape
    N = b.shape[0]
    c = torch.empty(M, N, device=a.device, dtype=out_dtype)
    grid = lambda meta: (
        triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),
    )
    _scaled_mm_kernel[grid](a, b, c, sa.contiguous(), sb.contiguous(), M, N, K)
    return c


@scaled_mm.register_fake
def _(a, b, sa, sb, out_dtype):
    return a.new_empty((a.shape[0], b.shape[0]), dtype=out_dtype)
