"""Quelle part de l'acquis d'une lignée est commune aux lignées de la même tâche ? Cosinus entre les acquis
(δ = lignée − ancêtre) des 8 lignées de niches_s1, sur tout le modèle puis par sorte de tableau. Si δ_k = signal de la
tâche + bruit propre à la lignée, le cosinus de deux lignées de même tâche est la part de l'énergie qui est du signal.
Processeur seulement."""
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
inds = pop["individuals"]
labels = [f"{k}{str(ind.get('niche'))[:4]}" for k, ind in enumerate(inds)]
grams = {}
for i, (name, a) in enumerate(zip(names, ancestor)):
    D = torch.stack([(ind["weights"][i].float() - a).flatten() for ind in inds]).double()
    kind = "plongements" if "embed" in name else "normes" if "norm" in name else "attention" if "attn" in name else "mlp"
    g = D @ D.T
    for key in ("tout", kind):
        grams[key] = grams.get(key, 0) + g
for key, g in grams.items():
    d = g.diag().sqrt()
    c = g / (d[:, None] * d[None, :])
    print(f"{key} — cosinus entre acquis (×100) ; norme de chaque acquis : " + " ".join(f"{v:.3f}" for v in d.tolist()))
    print("        " + " ".join(f"{l:>6}" for l in labels))
    for l, row in zip(labels, c.tolist()):
        print(f"  {l:>6} " + " ".join(f"{100 * v:>6.1f}" for v in row))
torch.save({k: g for k, g in grams.items()}, "/tmp/minimind_outils/gram_acquis.pt")
