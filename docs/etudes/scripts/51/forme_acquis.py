"""Où se loge l'acquis d'une lignée (δ = lignée − ancêtre) : par sorte de tableau, taille relative de δ, et
concentration (part de la somme des |δ| et de l'énergie δ² tenue par les 10 % et 30 % d'éléments les plus grands).
Processeur seulement. Usage : python forme_acquis.py <rang de lignée> [...]"""
import json
import os
import re
import sys

ROOT = "/data/projets/perso/minimind"
sys.path.insert(0, ROOT)
import torch
from transformers import AutoTokenizer

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer.eval_experts import load_weights

torch.set_num_threads(4)
meta = json.load(open(os.path.join(ROOT, "out/experts/fiche_250m_code.json")))
tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "dataset", meta["tokenizer"]))
model = MiniMindForCausalLM(MiniMindConfig(vocab_size=len(tok), **meta.get("config", {})))
model.load_state_dict(load_weights(os.path.join(ROOT, "out/experts/expert-code-edu-s1_1024.pth")))
names = [n for n, _ in model.named_parameters()]
ancestor = [p.detach().float() for p in model.parameters()]
pop = torch.load(os.path.join(ROOT, "out/evolution/niches_s1_population.pt"), mmap=True, weights_only=True)
for k in map(int, sys.argv[1:]):
    ind = pop["individuals"][k]
    print(f"lignée {k} ({ind.get('niche')})")
    kinds = {}
    whole = []
    for name, a, w in zip(names, ancestor, ind["weights"], strict=True):
        d = (w.float() - a).flatten()
        kind = re.sub(r"layers\.\d+\.", "", name)
        s = kinds.setdefault(kind, {"n": 0, "d2": 0.0, "a2": 0.0, "l1": 0.0, "top": [0.0, 0.0], "top2": [0.0, 0.0], "zero": 0})
        mag = d.abs()
        srt = mag.sort(descending=True).values
        s["n"] += d.numel(); s["d2"] += float(d.pow(2).sum()); s["a2"] += float(a.pow(2).sum()); s["l1"] += float(mag.sum())
        s["zero"] += int((mag == 0).sum())
        for j, rate in enumerate((0.1, 0.3)):
            head = srt[: round(rate * d.numel())]
            s["top"][j] += float(head.sum()); s["top2"][j] += float(head.pow(2).sum())
        whole.append(mag[torch.randperm(d.numel())[: max(1, d.numel() // 50)]])  # 2 % au hasard, pour la forme d'ensemble
    total2 = sum(s["d2"] for s in kinds.values())
    print(f"  {'tableaux':<42} {'éléments':>10} {'‖δ‖/‖w‖':>9} {'part énergie':>12} {'|δ| 10%':>8} {'|δ| 30%':>8} {'δ² 10%':>7} {'δ² 30%':>7} {'nuls':>6}")
    for kind, s in sorted(kinds.items(), key=lambda kv: -kv[1]["d2"]):
        print(f"  {kind:<42} {s['n']:>10} {100 * (s['d2'] / max(s['a2'], 1e-30)) ** 0.5:>8.3f}% {100 * s['d2'] / total2:>11.1f}% "
              f"{100 * s['top'][0] / s['l1']:>7.1f}% {100 * s['top'][1] / s['l1']:>7.1f}% {100 * s['top2'][0] / s['d2']:>6.1f}% {100 * s['top2'][1] / s['d2']:>6.1f}% {100 * s['zero'] / s['n']:>5.1f}%")
    allmag = torch.cat(whole)
    q = torch.quantile(allmag[torch.randperm(allmag.numel())[:2_000_000]], torch.tensor([0.1, 0.5, 0.9, 0.99]))
    n = sum(s["n"] for s in kinds.values()); a2 = sum(s["a2"] for s in kinds.values())
    print(f"  ensemble : {n} éléments, ‖δ‖/‖w‖ {100 * (total2 / a2) ** 0.5:.3f} % ; |δ| aux quantiles 10/50/90/99 % : " + " / ".join(f"{v:.2e}" for v in q.tolist()))
    # par profondeur : part de l'énergie par bloc
    depth = {}
    for name, a, w in zip(names, ancestor, ind["weights"], strict=True):
        m = re.search(r"layers\.(\d+)\.", name)
        key = int(m.group(1)) if m else -1
        e = depth.setdefault(key, [0.0, 0.0])
        e[0] += float((w.float() - a).pow(2).sum()); e[1] += float(a.pow(2).sum())
    print("  par bloc (−1 = hors blocs), ‖δ‖/‖w‖ en % : " + " ".join(f"{k}:{100 * (e[0] / e[1]) ** 0.5:.2f}" for k, e in sorted(depth.items())))
