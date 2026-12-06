"""Décomposer l'acquis d'une lignée : part commune aux autres tâches (projection, tableau par tableau, sur la moyenne des
acquis des 6 lignées des trois autres tâches) et part propre à sa tâche (le reste) ; plongements seuls, blocs seuls ;
moyenne des deux lignées de la tâche. Chaque variante = ancêtre + morceau, lue en lecture forcée sur processeur (loss
par token, plus bas = mieux) : réponses de référence de sa tâche (problèmes tenus à part), solutions de référence de
HumanEval+, fonctions d'auteur tenues à part. Aucun entraînement.
Usage : python decomposer_acquis.py <rang de lignée> [textes par jeu]"""
import json
import os
import random
import sys
import time

ROOT = "/data/projets/perso/minimind"
sys.path.insert(0, ROOT)
import torch
from transformers import AutoTokenizer

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer.eval_experts import load_weights
from trainer.evolution import load_problems, set_aside

torch.set_num_threads(4)
k, n = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 80
meta = json.load(open(os.path.join(ROOT, "out/experts/fiche_250m_code.json")))
tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "dataset", meta["tokenizer"]))
model = MiniMindForCausalLM(MiniMindConfig(vocab_size=len(tok), **meta.get("config", {})))
model.load_state_dict(load_weights(os.path.join(ROOT, "out/experts/expert-code-edu-s1_1024.pth")))
model.eval()
names = [name for name, _ in model.named_parameters()]
params = list(model.parameters())
ancestor = [p.detach().clone() for p in params]
inds = torch.load(os.path.join(ROOT, "out/evolution/niches_s1_population.pt"), mmap=True, weights_only=True)["individuals"]
task = inds[k]["niche"]
twin = next(j for j, ind in enumerate(inds) if ind["niche"] == task and j != k)
others = [j for j, ind in enumerate(inds) if ind["niche"] != task]
delta = lambda j: [w.float() - a for w, a in zip(inds[j]["weights"], ancestor, strict=True)]
own, pair = delta(k), delta(twin)
common = [torch.zeros_like(a) for a in ancestor]
for j in others:
    for c, d in zip(common, delta(j)):
        c += d / len(others)
shared = [c * (float((d * c).sum()) / max(float((c * c).sum()), 1e-30)) for d, c in zip(own, common)]  # projection par tableau
specific = [d - s for d, s in zip(own, shared)]
embed = [d if "embed" in name else torch.zeros_like(d) for name, d in zip(names, own)]
blocks = [torch.zeros_like(d) if "embed" in name else d for name, d in zip(names, own)]
energy = lambda ts: sum(float(t.pow(2).sum()) for t in ts)
print(f"lignée {k} ({task}), jumelle {twin}, autres tâches {others} ; énergie de l'acquis : part commune {100 * energy(shared) / energy(own):.1f} %, part propre {100 * energy(specific) / energy(own):.1f} % ; plongements {100 * energy(embed) / energy(own):.1f} %, blocs {100 * energy(blocks) / energy(own):.1f} %", flush=True)
scaled = lambda alpha: [alpha * d for d in own]
variants = {
    "ancêtre": None,
    "lignée entière": own,
    "lignée × 0,5": scaled(0.5),
    "lignée × 0,75": scaled(0.75),
    "part commune seule": shared,
    "part propre seule": specific,
    "moyenne des 2 lignées": [(a + b) / 2 for a, b in zip(own, pair)],
    "plongements seuls": embed,
    "blocs seuls": blocks,
    "lignée × 0,25": scaled(0.25),
    "lignée × 1,5": scaled(1.5),
    "blocs, part propre": [torch.zeros_like(d) if "embed" in name else d for name, d in zip(names, specific)],
    "moyenne des autres tâches": common,
}
problems = load_problems(os.path.join(ROOT, "dataset/code/voir/taches.jsonl"), None, 0)
held, _ = set_aside(problems, 1024)
rng = random.Random(0)
texts = {
    "tâche": [(p["prompt"], p["solution"]) for p in rng.sample([p for p in held if p.get("task", "ecrire") == task], n)],
    "HumanEval+": [(p["prompt"].rstrip(), "\n" + p["canonical_solution"].strip("\n") + "\n") for p in map(json.loads, open(os.path.join(ROOT, "dataset/bancs/humanevalplus.jsonl"), encoding="utf-8"))],
    "code": [("", t) for t in rng.sample(sorted({p["body"]: p["head"] + p["body"] for p in held}.values()), n)],
}


@torch.no_grad()
def reading(pairs):
    total = count = 0
    for prompt, body in pairs:
        head = [tok.bos_token_id] + tok(prompt, add_special_tokens=False).input_ids
        body = tok(body, add_special_tokens=False).input_ids
        x, y = torch.tensor([head + body]), torch.tensor([[-100] * len(head) + body])
        total += model(x, labels=y).loss.item() * len(body)
        count += len(body)
    return total / count


start, base = time.time(), None
print(f"  {'variante':<26} " + " ".join(f"{name:>22}" for name in texts), flush=True)
for label, piece in variants.items():
    with torch.no_grad():
        for p, a, d in zip(params, ancestor, piece or [None] * len(params)):
            p.copy_(a if d is None else a + d)
    losses = [reading(pairs) for pairs in texts.values()]
    base = base or losses
    print(f"  {label:<26} " + " ".join(f"{v:>12.4f} ({v - b:+.4f})" for v, b in zip(losses, base)) + f"   {(time.time() - start) / 60:.0f} min", flush=True)
