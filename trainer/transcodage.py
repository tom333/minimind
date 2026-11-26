"""
Transcodage ternaire : réécrire les matrices d'un modèle DÉJÀ entraîné comme une somme de quelques matrices ternaires,
sans aucun entraînement.

    W ≈ a1·T1 + a2·T2 + …        T à valeurs −1, 0, +1 ; une échelle « a » par ligne et par plan

Chaque plan ternarise ce que les précédents n'ont pas expliqué (le résidu). Un plan = le ternaire ordinaire
(1,58 bit par poids) ; deux plans = 3,2 bits ; trois plans = 4,75 bits. Un modèle de N poids devient ainsi un modèle
de (plans × N) paramètres ternaires, en quelques secondes : l'information est recopiée, pas réapprise.
Les matrices des blocs sont transcodées ; l'embedding aussi avec --embedding.

Usage : python transcodage.py poids.pth@fiche.json --plans 2 --nom r300-t2
        (puis eval_cross.py / eval_bench.py avec  nom=<sortie>/<nom>_<largeur>.pth@<sortie>/<nom>.json)
"""

import argparse
import json
import os

import torch

MATRICES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def ternary_planes(w, planes):
    approx = torch.zeros_like(w)
    for _ in range(planes):
        rest = w - approx
        scale = rest.abs().mean(dim=1, keepdim=True).clamp(min=1e-8)
        t = (rest / scale).round().clamp(-1, 1)
        alpha = (rest * t).sum(1, keepdim=True) / (t * t).sum(1, keepdim=True).clamp(min=1.0)  # meilleure échelle par ligne
        approx = approx + alpha * t
    return approx


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("modele", help="poids.pth@fiche.json")
    parser.add_argument("--plans", type=int, required=True)
    parser.add_argument("--embedding", action="store_true", help="transcode aussi l'embedding (partagé avec la sortie)")
    parser.add_argument("--sortie", default="../out/heritage")
    parser.add_argument("--nom", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    path, _, fiche_path = args.modele.partition("@")
    fiche = json.load(open(fiche_path))
    state = torch.load(path, map_location="cpu")
    done, kept, err_num, err_den = 0, 0, 0.0, 0.0
    for name in list(state):
        w = state[name]
        block_matrix = ".layers." in name and name.split(".")[-2] in MATRICES
        embedding = args.embedding and name == "model.embed_tokens.weight"
        if block_matrix or embedding:
            full = w.float().to(args.device)
            approx = ternary_planes(full, args.plans)
            err_num, err_den = err_num + (full - approx).pow(2).sum().item(), err_den + full.pow(2).sum().item()
            state[name] = approx.half().cpu()
            done += w.numel()
        elif name != "lm_head.weight":
            kept += w.numel()
    if args.embedding and "lm_head.weight" in state:
        state["lm_head.weight"] = state["model.embed_tokens.weight"]
    width = fiche["config"]["hidden_size"]
    os.makedirs(args.sortie, exist_ok=True)
    out = os.path.join(args.sortie, f"{args.nom}_{width}.pth")
    torch.save(state, out)
    json.dump({**fiche, "plans_ternaires": args.plans}, open(os.path.join(args.sortie, f"{args.nom}.json"), "w"), indent=1)
    megabytes = (done * args.plans * 1.585 + kept * 16) / 8 / 1e6
    print(f"{args.nom} : {done / 1e6:.0f}M poids → {done * args.plans / 1e6:.0f}M paramètres ternaires ({args.plans} plan(s)) ; "
          f"{kept / 1e6:.0f}M poids laissés en 16 bits ; erreur relative {(err_num / err_den) ** 0.5:.3f} ; taille ~{megabytes:.0f} Mo")
