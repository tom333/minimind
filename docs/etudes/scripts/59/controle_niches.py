"""Étude 59, contrôle fait après coup (sans verdict) : V1 et V2 relus sur le banc maison sans les problèmes dont la
fonction (même corps, 3 lignes au moins) est aussi dans les fonctions d'où viennent les tâches des niches
(dataset/code/voir/fonctions.jsonl) : 24 sur 600. Les lignées et la fusion ont pu les apprendre, pas l'expert.

    python docs/etudes/scripts/59/controle_niches.py     (depuis la racine du dépôt, processeur)
"""

import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "54"))
from comparer_rag import ROOT, first, pairs, rows, sign_test  # noqa: E402

md5 = lambda text: hashlib.md5(text.encode()).hexdigest()  # noqa: E731
norm = lambda body: "\n".join(line.rstrip() for line in body.rstrip("\n").split("\n"))  # noqa: E731

bench = [json.loads(line) for line in open(os.path.join(ROOT, "dataset", "bancs", "corpus.jsonl"), encoding="utf-8")]
niche = {md5(norm("\n".join(f["body"]))) for f in map(json.loads, open(os.path.join(ROOT, "dataset", "code", "voir", "fonctions.jsonl"), encoding="utf-8")) if len(f["body"]) >= 3}
seen = {r["task_id"] for r in bench if md5(norm(r["canonical_solution"])) in niche}
evals = os.path.join(ROOT, "out", "evals")
runs = {"fusion": rows(os.path.join(evals, "verifier_corpus_fusion.jsonl")), "expert": rows(os.path.join(evals, "verifier_corpus_k100.jsonl")), "corriger2": rows(os.path.join(evals, "verifier_corpus_corriger2.jsonl"))}
ids = list(runs["fusion"])
report = {"problèmes vus par les niches": len(seen)}
for scope, keep in (("tous", ids), ("sans les problèmes vus par les niches", [i for i in ids if i not in seen])):
    got = {n: {i: bool(first(pairs(r[i], 11))) for i in keep} for n, r in runs.items()}
    block = {"problèmes": len(keep)} | {f"{n} : premier 11": sum(v.values()) for n, v in got.items()}
    for other in ("corriger2", "expert"):
        w = sum(got["fusion"][i] and not got[other][i] for i in keep)
        lost = sum(got[other][i] and not got["fusion"][i] for i in keep)
        block[f"fusion contre {other}"] = {"gagnés": w, "perdus": lost, "p": sign_test(w, lost)}
    report[scope] = block
path = os.path.join(ROOT, "out", "evals", "fusion_controle_niches.json")
json.dump(report, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(report, ensure_ascii=False, indent=1))

from trainer.evolution import track, tracker  # noqa: E402
from trainer.provenance import git_commit  # noqa: E402

mlflow = tracker("minimind-evolution", "fusion_controle_niches", {"seen": len(seen)}, {"git_commit": git_commit(), "fichiers": os.path.relpath(path, ROOT), "lecture": "apres coup, sans verdict"})
clean = report["sans les problèmes vus par les niches"]
track(mlflow, "log_metrics", {"problemes": clean["problèmes"], "fusion_premier11": clean["fusion : premier 11"], "expert_premier11": clean["expert : premier 11"], "corriger2_premier11": clean["corriger2 : premier 11"],
                              "fusion_vs_expert_p": clean["fusion contre expert"]["p"], "fusion_vs_corriger2_p": clean["fusion contre corriger2"]["p"]})  # fmt: skip
track(mlflow, "end_run")
