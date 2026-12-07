"""Étude 59, suite (étape 1, accord du 7 décembre) : l'écriture par lots passe par scaled_dot_product_attention
(commit 3a07043, les scores d'attention ne sont plus gardés en float32). DS-1000 réécrit par l'expert avec ce chemin
(ds1000.py ecrire expert_sdpa) face à l'écriture d'avant (ds1000_expert) : minutes de carte pour les mêmes 439 réponses
gloutonnes et 4 390 tirages (plus bas = mieux) ; réponses gloutonnes identiques (les calculs changent d'ordre en
bfloat16 : quelques écarts sont possibles là où deux tokens sont presque à égalité) ; notes des deux écritures. Les
tirages ne se comparent pas un à un (aucune graine commune).

    python docs/etudes/scripts/59/sdpa_ds1000.py     (processeur : out/evals/ds1000_sdpa.json, run MLflow ds1000_sdpa)
"""

import json
import os
import re
import sys

ROOT = "/data/projets/perso/minimind"
sys.path.insert(0, ROOT)
EVALS = os.path.join(ROOT, "out", "evals")


def minutes(name):
    """Minutes d'écriture, lues dans le journal de la passe."""
    return float(re.search(r"écriture : ([\d.]+) min", open(os.path.join(EVALS, f"ds1000_{name}.log"), encoding="utf-8").read()).group(1))


def greedy(name):
    return {r["id"]: r["candidates"][0] for r in map(json.loads, open(os.path.join(EVALS, f"ds1000_{name}.jsonl"), encoding="utf-8"))}


old, new = greedy("expert"), greedy("expert_sdpa")
assert set(old) == set(new), "les deux écritures n'ont pas les mêmes problèmes"
report = {
    "problèmes": len(old),
    "minutes d'écriture, scores en float32 (avant)": minutes("expert"),
    "minutes d'écriture, scaled_dot_product_attention": minutes("expert_sdpa"),
    "réponses gloutonnes identiques": sum(old[i] == new[i] for i in old),
}
report["accélération (avant / après)"] = report["minutes d'écriture, scores en float32 (avant)"] / report["minutes d'écriture, scaled_dot_product_attention"]
for name in ("expert", "expert_sdpa"):
    path = os.path.join(EVALS, f"ds1000_{name}.json")
    if os.path.exists(path):
        report[f"notes {name}"] = json.load(open(path, encoding="utf-8"))["rapport"]["tout"]
path = os.path.join(EVALS, "ds1000_sdpa.json")
json.dump(report, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)

from trainer.evolution import track, tracker  # noqa: E402
from trainer.provenance import git_commit  # noqa: E402

mlflow = tracker("minimind-evolution", "ds1000_sdpa", {"problems": len(old)}, {"git_commit": git_commit(), "fichiers": os.path.relpath(path, ROOT)})
track(mlflow, "log_metrics", {
    "minutes_before": report["minutes d'écriture, scores en float32 (avant)"], "minutes_sdpa": report["minutes d'écriture, scaled_dot_product_attention"],
    "speedup": report["accélération (avant / après)"], "greedy_identical": report["réponses gloutonnes identiques"],
})  # fmt: skip
track(mlflow, "end_run")
