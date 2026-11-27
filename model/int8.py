"""
Couches linéaires calculées en entiers 8 bits (ou 4) sur les cœurs tensoriels (torch._int_mm).

Pourquoi. Sur la RTX 3060, un produit de matrices int8 (accumulation int32) peut aller jusqu'à 4 fois plus vite
qu'en bf16 avec accumulation fp32, notre chemin actuel. Une couche linéaire fait trois produits par pas :
    sortie             y  = x · Wᵀ     somme sur les entrées
    gradient d'entrée  dx = dy · W     somme sur les sorties
    gradient du poids  dW = dyᵀ · x    somme sur les tokens
Chacun peut passer en entiers : ses deux facteurs sont arrondis avec une échelle par ligne, prise le long de la
dimension sommée ; le produit entier se remet alors exactement à l'échelle (échelle de ligne × de colonne).
Les poids gardent leur valeur précise (fp32) pour l'optimiseur : seules leurs copies de calcul sont arrondies.
Les gradients sont arrondis au hasard (arrondi stochastique : sans biais en moyenne).

Modes : fwd (sortie seule), fwd_dx (sortie et gradient d'entrée, comme SwitchBack, Wortsman et al. 2023),
all (les trois produits).

4 bits (bits=4) : valeurs entières de −7 à 7, rangées dans des int8. Le produit int8 de telles valeurs donne
exactement le résultat d'un produit en 4 bits : la QUALITÉ d'un entraînement en 4 bits se mesure ainsi, pas sa vitesse
(PyTorch n'expose pas les cœurs tensoriels 4 bits). Option hadamard : rotation de Walsh-Hadamard par blocs le long de
la dimension sommée, appliquée aux deux facteurs ((a·H)(bᵀ·H)ᵀ = a·b) ; elle étale les valeurs extrêmes avant
l'arrondi, comme dans les entraînements en 4 bits publiés (Quartet, NVFP4).

Poids ternaires (TernaryIntLinear) : −1, 0, +1 tiennent exactement sur 4 bits. Dans le gradient d'entrée, l'échelle
de chaque ligne de poids passe du côté du gradient (dy · diag(s) · T) : le facteur ternaire T reste exact.
"""

import torch
from torch import nn

from .ternary import TernaryLinear

MODES = ("fwd", "fwd_dx", "all")


def quantize(x, stochastic=False, qmax=127):
    """x [lignes, n] ≈ q · s : q entier de −qmax à qmax, s [lignes, 1] = max|ligne| / qmax."""
    x = x.float().contiguous()
    s = x.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / qmax
    y = x / s
    y = torch.floor(y + torch.rand_like(y)) if stochastic else y.round()
    return y.clamp(-qmax, qmax).to(torch.int8), s


def hadamard_rows(t):
    """Rotation de Walsh-Hadamard (normalisée, donc orthogonale) par blocs de b le long des lignes de t [lignes, n],
    b = plus grande puissance de 2 qui divise n, au plus 256."""
    n = t.size(1)
    b = min(n & -n, 256)
    i = torch.arange(b, device=t.device)
    bits = i[:, None] & i[None, :]
    parity = torch.zeros_like(bits)
    for p in range(b.bit_length()):  # H[i, j] = (−1)^(nombre de bits communs à i et j)
        parity ^= (bits >> p) & 1
    h = (1 - 2 * parity).to(torch.bfloat16) / b**0.5
    return (t.to(torch.bfloat16).reshape(-1, n // b, b) @ h).reshape(t.shape)


def _operand(t, along_rows, stochastic, qmax, rotate):
    """Arrondit t le long de la dimension sommée : ses lignes (along_rows) ou ses colonnes. Rend (q, s) avec q [n, k]
    int8 rangé par lignes (k = dimension sommée ; transposé si l'arrondi se fait par colonne) et s [n]. Sur la carte,
    noyaux Triton (model/int8_triton.py) : une passe mémoire, transposée écrite directement."""
    if rotate:  # rotation de Hadamard le long de la dimension sommée (appliquée aux deux facteurs du produit)
        t = hadamard_rows(t if along_rows else t.t().contiguous())
        along_rows = True
    if t.is_cuda:
        from .int8_triton import quant_cols_t, quant_rows

        return (quant_rows if along_rows else quant_cols_t)(t.contiguous(), qmax, stochastic)
    q, s = quantize(t if along_rows else t.t(), stochastic, qmax)
    return q, s.view(-1)


def _qmm(a, b, out_dtype):
    """(qa · qbᵀ) × sa × sb pour a = (qa [M, K], sa [M]) et b = (qb [N, K], sb [N])."""
    (qa, sa), (qb, sb) = a, b
    if qa.is_cuda and qa.size(0) > 16:  # sinon (génération token par token, processeur) : calcul en flottants
        from .int8_triton import scaled_mm

        return scaled_mm(qa, qb, sa, sb, out_dtype)
    return ((qa.float() * sa[:, None]) @ (qb.float() * sb[:, None]).t()).to(out_dtype)


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, mode, qmax, rotate, row_scale):
        x2 = x.reshape(-1, x.size(-1)).to(torch.bfloat16)
        ctx.save_for_backward(x2, weight, row_scale)
        ctx.mode, ctx.qmax, ctx.rotate, ctx.shape, ctx.dtype = mode, qmax, rotate, x.shape, x.dtype
        y = _qmm(_operand(x2, True, False, qmax, rotate), _operand(weight, True, False, qmax, rotate), torch.bfloat16)
        # _unsafe_view : même forme qu'une vue, mais tenseur neuf pour l'autograd (le bloc l'additionne sur place)
        return torch.ops.aten._unsafe_view(y, (*x.shape[:-1], y.size(-1)))

    @staticmethod
    def backward(ctx, dy):
        x2, weight, row_scale = ctx.saved_tensors
        dy2 = dy.reshape(-1, dy.size(-1)).to(torch.bfloat16)
        q, rot = ctx.qmax, ctx.rotate
        if ctx.mode == "fwd":
            dx = dy2 @ weight.to(torch.bfloat16)
        else:
            # poids ternaires s·T : l'échelle s de chaque ligne passe du côté de dy, le facteur T reste exact
            g, w = (dy2 * row_scale.t(), weight / row_scale) if row_scale is not None else (dy2, weight)
            dx = _qmm(_operand(g, True, True, q, rot), _operand(w, False, False, q, rot), torch.bfloat16)
        if ctx.mode == "all":  # somme sur les tokens : les deux facteurs s'arrondissent par colonne
            dw = _qmm(_operand(dy2, False, True, q, rot), _operand(x2, False, False, q, rot), torch.float32)
        else:
            dw = dy2.t() @ x2
        return dx.to(ctx.dtype).view(ctx.shape), dw.to(weight.dtype), None, None, None, None


class Int8Linear(nn.Linear):
    """nn.Linear sans biais dont les produits de matrices passent (selon int_mode) par les cœurs tensoriels entiers."""

    int_mode, int_qmax, int_rotate = "all", 127, False

    def forward(self, x):
        return _Linear.apply(
            x, self.weight, self.int_mode, self.int_qmax, self.int_rotate, None
        )


class TernaryIntLinear(TernaryLinear):
    """Poids ternaires (latents précis, gradient par STE) dont les produits passent par les cœurs tensoriels entiers."""

    int_mode, int_qmax, int_rotate = "all", 7, False

    def forward(self, x):
        if self.hadamard:  # rotation de l'entrée propre au ternaire : les poids s'apprennent dans la base tournée
            x = self.rotate(x)
        t, scale, w = self.trits()
        weight = (w + self.lam * (t * scale - w).detach()).view_as(self.weight)
        return _Linear.apply(
            x, weight, self.int_mode, self.int_qmax, self.int_rotate, scale.detach()
        )


def fused_projections(x, layers):
    """Projections d'une même entrée (q, k, v de l'attention ; porte et montée du FFN). En entiers : un seul produit
    sur les poids mis bout à bout, donc une seule mise sur 8 bits de l'entrée et un produit plus large ; même sortie que
    couche par couche (échelles par ligne). Sinon : couche par couche, calcul d'origine."""
    if not all(type(m) is Int8Linear for m in layers):
        return tuple(m(x) for m in layers)
    first = layers[0]
    w = torch.cat([m.weight for m in layers])
    y = _Linear.apply(x, w, first.int_mode, first.int_qmax, first.int_rotate, None)
    return y.split([m.out_features for m in layers], dim=-1)


def convert_to_int8(
    module: nn.Module, mode: str, bits: int = 8, hadamard: bool = False
):
    """Transforme sur place les couches linéaires de `module` (sans biais, dimensions multiples de 8, comme l'exige le
    produit int8) : nn.Linear → Int8Linear, TernaryLinear (échelle par ligne) → TernaryIntLinear. Les noms de
    paramètres ne changent pas : les poids se chargent et s'évaluent tels quels."""
    assert mode in MODES and bits in (4, 8), (mode, bits)
    for m in module.modules():
        if not (
            type(m) in (nn.Linear, TernaryLinear)
            and m.bias is None
            and m.in_features % 8 == 0
            and m.out_features % 8 == 0
        ):
            continue
        if type(m) is TernaryLinear:
            assert m.scale_mode == "row" and not hadamard, (
                "ternaire en entiers : échelle par ligne, sans rotation des produits"
            )
            m.__class__ = TernaryIntLinear
        else:
            m.__class__ = Int8Linear
        m.int_mode, m.int_qmax, m.int_rotate = mode, 2 ** (bits - 1) - 1, hadamard
    return module
