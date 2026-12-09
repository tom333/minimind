"""Étude 66, lecture sans verdict sur les poids sauvés du creux de P2b (ajout de 21:36 de choix.txt), processeur seul.

    CUDA_VISIBLE_DEVICES='' python experts_poids.py SORTIE.json

Pour chaque bloc, les experts partis de la même moitié du FFN de la Fusion (gate/up clonés à 1 % de bruit près, down
nul) :
- différenciation : similarité cosinus moyenne de leurs gate/up entre eux (≈ 1 au départ) ;
- déplacement relatif de gate/up depuis leur moitié d'origine (le bruit de départ, non sauvé, en fait le plancher :
  ~0,01) ;
- voix : norme du down de chaque expert rapportée à celle de la moitié correspondante du down du FFN partagé, en fin de
  run (0 au départ) ;
- pas par poids : moyenne quadratique de l'écart de gate/up et du down de chaque expert, à comparer au pas que donne
  AdamW sur un gradient de pur bruit (lr efficace × racine du nombre de mises à jour : ~0,015 pour P2b) ;
- directions : cosinus moyen entre les down de deux experts, et entre le down d'un expert et la moitié correspondante du
  down partagé (0 pour des directions indépendantes).
"""

import json
import os
import statistics
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")
EXPERTS = f"{ROOT}/out/etude66/p2b/p2b-creux_1024_experts.pt"
CORE = f"{ROOT}/out/etude66/p2b/p2b-creux_1024.pth"
START = f"{ROOT}/out/evolution/fusion_s1_meilleur_1024.pth"  # départ de P2b (--from_weight de lancer_p2b.sh)
KEYS = ("cosinus_entre_experts", "deplacement", "voix", "pas_gate_up", "pas_down", "cos_down_entre_experts",
        "cos_down_partage")


def main():
    torch.set_num_threads(3)  # la première lecture tournait à côté du dense de P2b : lui laisser des cœurs
    experts = torch.load(EXPERTS, map_location="cpu", mmap=True)
    core, start = (torch.load(p, map_location="cpu") for p in (CORE, START))
    rows = []
    for i, (gu, down) in enumerate(experts):
        p = f"model.layers.{i}.mlp."
        n_experts, d, h = core[f"model.layers.{i}.memory.mem_router"].size(0), gu.size(1), down.size(1)
        gu, down = gu.view(n_experts, 2 * h, d), down.view(n_experts, d, h)
        gate, up = start[p + "gate_proj.weight"].float(), start[p + "up_proj.weight"].float()
        halves = [torch.cat([gate[k * h : (k + 1) * h], up[k * h : (k + 1) * h]]) for k in (0, 1)]
        shared_down = core[p + "down_proj.weight"].float()
        row = {"bloc": i, **{key: [] for key in KEYS}}
        downs = F.normalize(down.flatten(1), dim=1)
        row["cos_down_entre_experts"].append((((downs @ downs.t()).sum() - n_experts) / (n_experts * (n_experts - 1))).item())
        for k in (0, 1):  # même répartition que model/creux.py : la première moitié, puis la seconde
            group = [e for e in range(n_experts) if 2 * e // n_experts == k]
            flat = F.normalize(gu[group].flatten(1), dim=1)
            n = len(group)
            row["cosinus_entre_experts"].append((((flat @ flat.t()).sum() - n) / (n * (n - 1))).item())
            ref = shared_down[:, k * h : (k + 1) * h]
            for e in group:
                row["deplacement"].append(((gu[e] - halves[k]).norm() / halves[k].norm()).item())
                row["voix"].append((down[e].norm() / ref.norm()).item())
                row["pas_gate_up"].append((gu[e] - halves[k]).pow(2).mean().sqrt().item())
                row["pas_down"].append(down[e].pow(2).mean().sqrt().item())
                row["cos_down_partage"].append(F.cosine_similarity(down[e].flatten(), ref.flatten(), dim=0).item())
        rows.append(row)
    summary = {}
    for key in KEYS:
        values = [v for r in rows for v in r[key]]
        summary[key] = {"moyenne": statistics.mean(values), "min": min(values), "max": max(values)}
        print(f"{key:24s} moyenne {summary[key]['moyenne']:.4f} ; min {summary[key]['min']:.4f} ; "
              f"max {summary[key]['max']:.4f}", flush=True)
    for r in rows:
        print(f"bloc {r['bloc']:2d} : cosinus {statistics.mean(r['cosinus_entre_experts']):.4f}, déplacement "
              f"{statistics.mean(r['deplacement']):.4f}, voix {statistics.mean(r['voix']):.4f}", flush=True)
    with open(sys.argv[1], "w") as f:
        json.dump({"resume": summary, "blocs": rows}, f, ensure_ascii=False, indent=1)
    sys.path.append(os.path.join(ROOT, "trainer"))
    from evolution import track, tracker

    mlflow = tracker("minimind-pretrain", "etude66-p2b-experts-poids", {"experts": EXPERTS.rsplit("/", 1)[-1]},
                     {"etude": "66", "verdict": "lecture sans verdict"})
    track(mlflow, "log_metrics", {f"{k}_{s}": v for k, r in summary.items() for s, v in r.items()})
    track(mlflow, "end_run")


if __name__ == "__main__":
    main()
