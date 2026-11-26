"""
Couches linéaires calculées en entiers 8 bits sur les cœurs tensoriels (torch._int_mm).

Pourquoi. Sur la RTX 3060, un produit de matrices int8 (accumulation int32) peut aller jusqu'à 4 fois plus vite
qu'en bf16 avec accumulation fp32, notre chemin actuel. Une couche linéaire fait trois produits par pas :
    sortie             y  = x · Wᵀ     somme sur les entrées
    gradient d'entrée  dx = dy · W     somme sur les sorties
    gradient du poids  dW = dyᵀ · x    somme sur les tokens
Chacun peut passer en int8 : ses deux facteurs sont arrondis sur 8 bits avec une échelle par ligne, prise le long
de la dimension sommée ; le produit entier se remet alors exactement à l'échelle (échelle de ligne × de colonne).
Les poids gardent leur valeur précise (fp32) pour l'optimiseur : seules leurs copies de calcul sont arrondies.
Les gradients sont arrondis au hasard (arrondi stochastique : sans biais en moyenne).

Modes : fwd (sortie seule), fwd_dx (sortie et gradient d'entrée, comme SwitchBack, Wortsman et al. 2023),
all (les trois produits).
"""

import torch
from torch import nn

MODES = ("fwd", "fwd_dx", "all")


def quantize(x, stochastic=False):
    """x [lignes, n] ≈ q · s : q entier sur 8 bits, s [lignes, 1] = max|ligne| / 127."""
    x = x.float().contiguous()
    s = x.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 127
    y = x / s
    y = torch.floor(y + torch.rand_like(y)) if stochastic else y.round()
    return y.clamp(-127, 127).to(torch.int8), s


def mm(a, b, stochastic=False):
    """a [M, K] @ b [K, N] en int8 : a arrondi par ligne, b par colonne (toutes deux le long de K, la somme)."""
    qa, sa = quantize(a, stochastic)
    qb, sb = quantize(b.t())  # [N, K] : une échelle par colonne de b
    if (
        qa.size(0) <= 16
    ):  # torch._int_mm demande plus de 16 lignes (génération token par token)
        return (qa.float() * sa) @ (qb.float() * sb).t()
    return torch._int_mm(qa, qb.t()).float() * sa * sb.t()


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, mode):
        x2 = x.reshape(-1, x.size(-1)).to(torch.bfloat16)
        ctx.save_for_backward(x2, weight)
        ctx.mode, ctx.shape, ctx.dtype = mode, x.shape, x.dtype
        # .to() après .view() : la sortie est un tenseur neuf, pas une vue (le bloc l'additionne ensuite sur place)
        return mm(x2, weight.t()).view(*x.shape[:-1], -1).to(torch.bfloat16)

    @staticmethod
    def backward(ctx, dy):
        x2, weight = ctx.saved_tensors
        dy2 = dy.reshape(-1, dy.size(-1)).to(torch.bfloat16)
        if ctx.mode == "fwd":
            dx = dy2 @ weight.to(torch.bfloat16)
        else:
            dx = mm(dy2, weight, stochastic=True)
        if ctx.mode == "all":
            dw = mm(dy2.t(), x2, stochastic=True)
        else:
            dw = dy2.t() @ x2
        return dx.to(ctx.dtype).view(ctx.shape), dw.to(weight.dtype), None


class Int8Linear(nn.Linear):
    """nn.Linear sans biais dont les produits de matrices passent (selon `mode`) par les cœurs tensoriels int8."""

    mode = "all"

    def forward(self, x):
        return _Linear.apply(x, self.weight, self.mode)


def convert_to_int8(module: nn.Module, mode: str):
    """Transforme sur place les nn.Linear de `module` (sans biais, dimensions multiples de 8, comme l'exige le produit
    int8). Les noms de paramètres ne changent pas : les poids se chargent et s'évaluent tels quels."""
    assert mode in MODES, mode
    for m in module.modules():
        if (
            type(m) is nn.Linear
            and m.bias is None
            and m.in_features % 8 == 0
            and m.out_features % 8 == 0
        ):
            m.__class__ = Int8Linear
            m.mode = mode
    return module
