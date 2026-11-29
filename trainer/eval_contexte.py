"""
Que coûte la fenêtre de contexte ? Mesures sur la validation, pour un modèle entraîné en fenêtres de SEQ tokens.
Des zones de 3 × SEQ tokens sont lues de trois façons, et la loss de chaque token est comparée d'une lecture à l'autre :
  - en fenêtres de SEQ (comme à l'entraînement) : loss selon le contexte utile, c'est-à-dire le nombre de tokens du
    même document visibles avant le token ;
  - en fenêtres de SEQ décalées d'une demi-fenêtre : les mêmes tokens avec SEQ/2 tokens de contexte en plus ou en
    moins, soit l'effet du contexte seul ;
  - en une seule fenêtre de 3 × SEQ : le modèle sait-il lire plus long que ce qu'il a vu ?
Le surcoût de loss dû au manque de contexte est ajusté par A/√contexte sur les paires de lectures, puis appliqué à
toute la validation pour estimer le gain d'une fenêtre plus longue (« prudent » : rien n'est compté au-delà de SEQ).

Usage : cd trainer && python eval_contexte.py poids.pth[@fiche.json] [--zones 80] [--device cuda]
"""

import argparse
import json
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch
import torch.nn.functional as F

from trainer.eval_detail import BOS, SEQ, VAL_DOCS
from trainer.eval_experts import load_weights


@torch.no_grad()
def read(model, blocks, device, batch_tokens=8192):
    """Loss de chaque token de blocs [n, longueur] (nan pour le premier de chaque bloc, qui n'est pas prédit)."""
    out = []
    for b in blocks.split(max(1, batch_tokens // blocks.size(1))):
        b = b.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled="cuda" in device):
            logits = model(b).logits[:, :-1].float()
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), b[:, 1:].reshape(-1), reduction="none")
        out.append(F.pad(loss.view(len(b), -1), (1, 0), value=float("nan")).cpu())
    return torch.cat(out)


def useful_context(doc_pos, window_pos):
    """Tokens du même document visibles avant le token : ni plus que sa place dans le document, ni plus que sa place
    dans la fenêtre."""
    return np.minimum(doc_pos, window_pos)


if __name__ == "__main__":
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="poids.pth ou poids.pth@fiche.json")
    parser.add_argument("--data_path", default="../dataset/fr_en/pretrain_fr65.jsonl")
    parser.add_argument("--zones", default=80, type=int, help="zones de 3 × SEQ tokens, réparties dans toute la validation")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    path, _, fiche = args.model.partition("@")
    weights = load_weights(path)
    config = json.load(open(fiche))["config"] if fiche else {}
    model = MiniMindForCausalLM(MiniMindConfig(vocab_size=weights["lm_head.weight"].size(0), **config))
    model.load_state_dict(weights)
    model.eval().to(args.device)

    val = np.load(f"{args.data_path}.val_rand{VAL_DOCS}.npy").astype(np.int64)
    index = np.arange(len(val))
    doc_pos = index - np.maximum.accumulate(np.where(val == BOS, index, 0))  # place de chaque token dans son document
    half, zone = SEQ // 2, 3 * SEQ
    starts = np.unique(np.linspace(0, len(val) // zone - 1, args.zones).astype(int)) * zone
    zones = torch.from_numpy(np.stack([val[s : s + zone] for s in starts]))
    depth = np.stack([doc_pos[s : s + zone] for s in starts])
    place = np.tile(np.arange(zone), (len(starts), 1))  # place de chaque token dans sa zone

    normal = read(model, zones.view(-1, SEQ), args.device).view(len(starts), zone).numpy()
    shifted = np.full_like(normal, np.nan)
    shifted[:, half : half + 2 * SEQ] = read(model, zones[:, half : half + 2 * SEQ].reshape(-1, SEQ), args.device).view(len(starts), -1).numpy()
    long = read(model, zones, args.device).numpy()
    scored = ~np.isnan(normal) & (zones.numpy() != BOS)
    context = useful_context(depth, place % SEQ)
    cut = depth > place % SEQ
    print(f"{len(starts)} zones de {zone} tokens ; loss en fenêtres de {SEQ} : {normal[scored].mean():.3f} ; passé du document coupé par la fenêtre : {100 * cut[scored].mean():.0f} % des tokens ; contexte utile moyen : {context[scored].mean():.0f} tokens")

    print("\ncontexte utile | part des tokens | loss")
    edges = [1, 4, 16, 32, 64, 128, 256, SEQ]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = scored & (context >= lo) & (context < hi)
        print(f"{lo:4d} à {hi - 1:<4d}    | {100 * m.sum() / scored.sum():5.1f} %         | {normal[m].mean():.3f}")

    # mêmes tokens, deux contextes : la lecture décalée en donne SEQ/2 de plus ou de moins, si le document remonte assez loin
    other = useful_context(depth, (place - half) % SEQ)
    paired = scored & ~np.isnan(shifted) & (np.abs(other - context) == half)
    short, gain = np.minimum(context, other)[paired], (np.where(context < other, normal - shifted, shifted - normal))[paired]
    print(f"\nmêmes tokens relus avec {half} tokens de contexte en plus :\ncontexte court | tokens | gain de loss ± erreur type")
    for lo, hi in ((1, 16), (16, 48), (48, 96), (96, 136), (136, half)):
        m = (short >= lo) & (short < hi)
        print(f"{lo:4d} à {hi - 1:<4d}    | {m.sum():6d} | {gain[m].mean():.3f} ± {gain[m].std() / m.sum() ** 0.5:.3f}")
    x = short**-0.5 - (short + half) ** -0.5
    a = (gain * x)[short >= 32].sum() / (x * x)[short >= 32].sum()
    print(f"surcoût de loss ajusté sur ces paires (contexte court ≥ 32) : {a:.2f} / √contexte")

    print(f"\nmêmes tokens lus en une fenêtre de {zone} :\ntiers de la zone | loss en fenêtres de {SEQ} | loss en fenêtre de {zone}")
    for k in range(3):
        m = scored & (place // SEQ == k)
        print(f"{k + 1}               | {normal[m].mean():.3f}                | {long[m].mean():.3f}")

    keep = val != BOS
    excess = lambda c: a / np.sqrt(np.maximum(c, 1))  # noqa: E731
    now = excess(useful_context(doc_pos, index % SEQ)[keep]).mean()
    print(f"\ngain de loss estimé d'une fenêtre plus longue, sur toute la validation (surcoût actuel : {now:.3f}) :\nfenêtre | prudent (rien au-delà de {SEQ - 1} tokens de contexte) | loi prolongée")
    for w in (512, 680, 1024, 2048, 4096):
        c = useful_context(doc_pos, index % w)[keep]
        print(f"{w:5d}   | {now - excess(np.minimum(c, SEQ - 1)).mean():.3f}   | {now - excess(c).mean():.3f}")
