"""L'acquis d'une lignée est-il là où le gradient de sa tâche est grand ? Processeur seulement, aucun entraînement.
Gradients de l'ancêtre (loss sur la réponse de référence, énoncé lu) sur deux jeux disjoints de problèmes vécus de la
tâche (A : choisir les masques ; B : mesurer) et sur les fonctions d'auteur de A (code ordinaire). Pour chaque masque à
10 % et 30 % par tableau : part de l'énergie de δ gardée, part du gain au premier ordre sur la tâche (−g_B·δ) gardée,
effet au premier ordre sur le code ordinaire (g_code·δ) et terme quadratique de Fisher (½ Σ F_code δ²).
Usage : python gradient_acquis.py <rang de lignée> [exemples par jeu]"""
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

torch.set_num_threads(5)
k, n = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 48
meta = json.load(open(os.path.join(ROOT, "out/experts/fiche_250m_code.json")))
tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "dataset", meta["tokenizer"]))
model = MiniMindForCausalLM(MiniMindConfig(vocab_size=len(tok), **meta.get("config", {})))
model.load_state_dict(load_weights(os.path.join(ROOT, "out/experts/expert-code-edu-s1_1024.pth")))
model.eval()
params = list(model.parameters())
pop = torch.load(os.path.join(ROOT, "out/evolution/niches_s1_population.pt"), mmap=True, weights_only=True)
ind = pop["individuals"][k]
task = ind["niche"]
delta = [w.float() - p.detach() for w, p in zip(ind["weights"], params, strict=True)]
problems = load_problems(os.path.join(ROOT, "dataset/code/voir/taches.jsonl"), None, 0)
held, rest = set_aside(problems, 1024)
_, pool = set_aside(rest, 4096)
lived = random.Random(1).sample([p for p in pool if p.get("task", "ecrire") == task], 2 * n)
sets = {
    "A": [(p["prompt"], p["solution"]) for p in lived[:n]],
    "B": [(p["prompt"], p["solution"]) for p in lived[n:]],
    "code": [("", p["head"] + p["body"]) for p in lived[:n]],
}


def gradients(pairs):
    """Gradient moyen et moyenne des carrés des gradients par exemple (Fisher diagonal), tableau par tableau."""
    g = [torch.zeros_like(p) for p in params]
    f = [torch.zeros_like(p) for p in params]
    total = 0.0
    for prompt, body in pairs:
        head = [tok.bos_token_id] + tok(prompt, add_special_tokens=False).input_ids
        body = tok(body, add_special_tokens=False).input_ids
        x = torch.tensor([head + body])
        y = torch.tensor([[-100] * len(head) + body])
        loss = model(x, labels=y).loss
        model.zero_grad(set_to_none=True)
        loss.backward()
        total += loss.item()
        for gi, fi, p in zip(g, f, params):
            if p.grad is not None:
                gi += p.grad
                fi += p.grad.pow(2)
    for gi, fi in zip(g, f):
        gi /= len(pairs)
        fi /= len(pairs)
    return g, f, total / len(pairs)


start = time.time()
G, F, L = {}, {}, {}
for name, pairs in sets.items():
    G[name], F[name], L[name] = gradients(pairs)
    print(f"gradients {name} : {len(pairs)} textes, loss moyenne {L[name]:.3f} ({(time.time() - start) / 60:.1f} min)", flush=True)
torch.save({"G": G, "F": F}, f"/tmp/minimind_outils/gradients_{k}.pt")
dot = lambda a, b, m=None: sum(float((x * y if mk is None else x * y * mk).sum()) for x, y, mk in zip(a, b, m or [None] * len(a)))
flatcat = lambda ts: torch.cat([t.flatten() for t in ts])
gain_all = -dot(G["B"], delta)  # baisse de loss sur la tâche au premier ordre, tout l'acquis
code_all = dot(G["code"], delta)  # hausse de loss sur le code ordinaire au premier ordre
quad_all = 0.5 * sum(float((fc * d * d).sum()) for fc, d in zip(F["code"], delta)) * n  # Fisher empirique : somme sur les exemples ~ courbure
e_all = sum(float(d.pow(2).sum()) for d in delta)
gB, gA, d = flatcat(G["B"]), flatcat(G["A"]), flatcat(delta)
print(f"lignée {k} ({task}), {d.numel()} éléments")
print(f"  signes : δ opposé au gradient B sur {100 * float(((d * gB) < 0).float().mean()):.1f} % des éléments (hasard 50 %) ; cosinus(δ, −g_B) {-float((d * gB).sum()) / float(d.norm() * gB.norm()):.3f} ; cosinus(g_A, g_B) {float((gA * gB).sum()) / float(gA.norm() * gB.norm()):.3f}")
for label, v in (("g_B²", gB.pow(2)), ("δ²", d.pow(2))):
    s = v.sort(descending=True).values
    c = s.cumsum(0)
    print(f"  concentration de {label} : les 0,1 % / 1 % / 10 % / 30 % d'éléments les plus grands tiennent " + " / ".join(f"{100 * float(c[int(q * s.numel()) - 1] / c[-1]):.1f} %" for q in (0.001, 0.01, 0.1, 0.3)))
print(f"  tout l'acquis : gain tâche au 1er ordre {gain_all:+.4f} nat/token (loss tâche de l'ancêtre {L['B']:.3f}) ; code ordinaire au 1er ordre {code_all:+.4f} (loss {L['code']:.3f})")
gen = torch.Generator().manual_seed(0)
scores = {
    "taille |δ|": lambda i: delta[i].abs(),
    "hasard": lambda i: torch.rand(delta[i].shape, generator=gen),
    "gradient F_A": lambda i: F["A"][i],
    "gain −g_A·δ": lambda i: -G["A"][i] * delta[i],
    "F_A ÷ F_code": lambda i: F["A"][i] / (F["code"][i] + 1e-20),
    "gain ÷ F_code δ²": lambda i: (-G["A"][i] * delta[i]) / (F["code"][i] * delta[i].pow(2) + 1e-20),
}
print(f"  {'masque':<22} {'taux':>5} {'énergie δ gardée':>17} {'gain tâche gardé':>17} {'code 1er ordre':>15} {'Fisher code gardé':>18}")
for rate in (0.01, 0.1, 0.3):
    for label, score in scores.items():
        masks = []
        for i, dl in enumerate(delta):
            s = score(i).flatten()
            m = torch.zeros(dl.numel(), dtype=torch.bool)
            m[s.topk(round(rate * dl.numel())).indices] = True
            masks.append(m.view(dl.shape))
        e = sum(float((dl.pow(2) * m).sum()) for dl, m in zip(delta, masks))
        gain = -dot(G["B"], delta, masks)
        code = dot(G["code"], delta, masks)
        quad = 0.5 * sum(float((fc * dl * dl * m).sum()) for fc, dl, m in zip(F["code"], delta, masks)) * n
        print(f"  {label:<22} {100 * rate:>4.0f}% {100 * e / e_all:>16.1f}% {100 * gain / gain_all:>16.1f}% {code:>+15.4f} {100 * quad / quad_all:>17.1f}%", flush=True)
print(f"fin {(time.time() - start) / 60:.1f} min")
