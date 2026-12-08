"""Étude 63 — lectures après coup, sans verdict (hors choix.txt) : trois questions posées par l'échec du départ à chaud,
sur les mêmes mises à jour, sur processeur (32 bits ; aux âges 1 et plus, le pré-test a mesuré bfloat16 = 32 bits à 0,001 près).

  1. Le spectre : valeurs singulières rapportées à la médiane, part de la masse dans les r directions dominantes, et
     persistance de ce sous-espace dominant d'une mise à jour à une autre.
  2. Un préconditionneur de long cours (moyenne de U Uᵀ sur les mises à jour passées) fait-il mieux que le P d'une
     seule mise à jour ?
  3. Une orthogonalisation fidèle moins chère : normaliser par la plus grande valeur singulière au lieu de la norme de
     Frobenius, retirer d'abord les r directions dominantes, puis k itérations aux coefficients de Muon.

Usage : CUDA_VISIBLE_DEVICES='' python docs/etudes/scripts/63/apres_coup.py SORTIE.json A=DOSSIER B=DOSSIER
"""

import json
import statistics
import sys
from collections import defaultdict

import torch

from pretest import CONV, MUON, cos, one, updates

TIMES = (16, 20, 24)  # mises à jour jugées (facteur exact déjà sur disque)
RANKS, ITERS = (4, 16, 64), (1, 2, 3, 4, 5)


def iterate(x, k):
    """k itérations de Newton-Schulz aux coefficients de Muon, sans normalisation."""
    a, b, c = MUON
    for _ in range(k):
        g = x @ x.T
        x = torch.addmm(x, torch.addmm(g, g, g, beta=b, alpha=c), x, beta=a)
    return x


def inverse_root(s):
    """S^(−1/2) d'une matrice symétrique définie positive, par décomposition en 64 bits."""
    values, vectors = torch.linalg.eigh(s.double())
    return (
        (vectors / values.clamp(min=values.max() * 1e-12).sqrt()) @ vectors.T
    ).float()


def gram(us):
    """Moyenne des U Uᵀ, chaque U ramenée à une norme de 1."""
    return sum((u / u.norm()) @ (u / u.norm()).T for u in us) / len(us)


def read(folder):
    cells, spectrum = defaultdict(list), defaultdict(list)
    for n, us in updates(folder)[0].items():
        q = torch.load(f"{folder}/exact_{n}.pt")["q"]
        stale = inverse_root(gram(us[:8]))  # P de long cours arrêté à la mise à jour 7
        tops = {}
        for t in (*TIMES, 17):
            w, s, vh = torch.linalg.svd(us[t], full_matrices=False)
            tops[t] = w
            if t not in TIMES:
                continue
            for k in (1, 4, 16, 64, 256):
                spectrum[f"sigma{k}_sur_mediane"].append(float(s[k - 1] / s.median()))
            for r in RANKS:
                spectrum[f"masse_top{r}"].append(
                    float(s[:r].pow(2).sum() / s.pow(2).sum())
                )
            # 3. fidèle et moins chère : normalisation spectrale, puis r directions dominantes retirées
            for k in ITERS:
                cells[f"spectrale_k{k}"].append(cos(iterate(us[t] / s[0], k), q[t]))
            for r in RANKS:
                rest = us[t] - (w[:, :r] * s[:r]) @ vh[:r]
                for k in ITERS[:3]:
                    x = w[:, :r] @ vh[:r] + iterate(rest / s[r], k)
                    cells[f"retrait{r}_k{k}"].append(cos(x, q[t]))
            # 2. P de long cours : moyenne des 16 ou des 8 mises à jour précédentes (frais), ou des 8 premières
            # (périmé). U est ramenée à une norme de 1 comme dans la moyenne : X0 a ses valeurs singulières autour de 1.
            for tag, p in (
                ("", inverse_root(gram(us[t - 16 : t]))),
                ("_8", inverse_root(gram(us[t - 8 : t]))),
                (f"_perime{t - 7}", stale),
            ):
                x0 = p @ (us[t] / us[t].norm())
                if not tag:
                    spectrum["long_sigma_max"].append(
                        float(torch.linalg.matrix_norm(x0, 2))
                    )
                cells[f"long0{tag}"].append(cos(x0, q[t]))
                cells[f"long1{tag}"].append(cos(one(x0, CONV), q[t]))
                cells[f"long1_muon{tag}"].append(cos(one(x0, MUON), q[t]))
        for r in RANKS:  # part du sous-espace dominant (côté court) retrouvée 1, 4 et 8 mises à jour plus tard
            for t, age in ((17, 1), (20, 4), (24, 8)):
                spectrum[f"persistance_top{r}_age{age}"].append(
                    float((tops[16][:, :r].T @ tops[t][:, :r]).pow(2).sum() / r)
                )
        print(n, "fait", flush=True)
    quality = {
        m: {"mediane": statistics.median(v), "p10": sorted(v)[len(v) // 10]}
        for m, v in cells.items()
    }
    return {
        "qualite": quality,
        "spectre": {k: statistics.median(v) for k, v in spectrum.items()},
    }


if __name__ == "__main__":
    with torch.no_grad():
        result = {
            regime: read(folder)
            for regime, folder in (a.split("=") for a in sys.argv[2:])
        }
    with open(sys.argv[1], "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    for regime, r in result.items():
        print(f"==== régime {regime}")
        print({k: round(v, 3) for k, v in r["spectre"].items()})
        for m, v in r["qualite"].items():
            print(f"{m:22} {v['mediane']:.3f} / {v['p10']:.3f}")
