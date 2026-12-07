"""Étude 59, lecture après coup (sans verdict) : pourquoi la fusion ne monte-t-elle plus après la troisième génération ?
Dans le journal de fusion_s1 : l'avance de chaque génome de départ sur l'ancêtre à la génération 0 ; et, pour les
élites, si leur classement sur le lot qui les a choisies prédit leur classement sur le lot suivant (corrélation dans
chaque cohorte d'élites choisies ensemble, dont la référence commune s'annule ; test par permutation, 2 000 tirages).
Corrélation nette : la sélection voit de vraies différences ; nulle : elle tire au sort dans le bruit d'un lot.

    python docs/etudes/scripts/59/bruit_selection.py     (depuis la racine du dépôt, processeur)
"""

import json
import os
import random
import statistics
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, ROOT)
NAMES = ("écrire 0", "compléter 1", "corriger 2", "prédire 3", "écrire 4", "compléter 5", "corriger 6", "prédire 7")  # places des acquis (choix.txt)
PERIODS = {"générations 0 à 2": range(0, 3), "générations 3 à 12": range(3, 13)}

gens = [r for r in map(json.loads, open(os.path.join(ROOT, "out", "evolution", "fusion_s1.jsonl"), encoding="utf-8")) if "generation" in r]
first = gens[0]["individuals"]
labels = ["ancêtre", *(f"{n} seule" for n in NAMES), "moyenne des acquis", "somme des acquis"]
ranks = sorted(range(len(first)), key=lambda i: -first[i]["fitness"])
report = {"génération 0 : avance sur l'ancêtre, points (rang sur 64)": {label: f"{100 * first[i]['fitness']:+.1f} ({ranks.index(i) + 1})" for i, label in enumerate(labels)}}
report["meilleur de chaque génération : coefficient moyen par acquis"] = {
    r["generation"]: {n: round(statistics.fmean(row), 2) for n, row in zip(NAMES, r["individuals"][r["best"]]["genome"])} for r in gens
}
pairs = {period: [] for period in PERIODS}
for g, (now, nxt) in enumerate(zip(gens, gens[1:])):
    later = {json.dumps(ind["genome"]): ind["judged"][-1] for ind in nxt["individuals"]}
    cohort = [(ind["judged"][-1], later[json.dumps(ind["genome"])]) for ind in now["individuals"] if json.dumps(ind["genome"]) in later]
    a, b = statistics.fmean(x for x, _ in cohort), statistics.fmean(y for _, y in cohort)
    period = next(p for p, span in PERIODS.items() if g in span)
    pairs[period] += [(x - a, y - b) for x, y in cohort]
rng = random.Random(0)
report["élites : classement au choix contre classement au lot suivant"] = {}
for period, p in pairs.items():
    xs, ys = [x for x, _ in p], [y for _, y in p]
    r = statistics.correlation(xs, ys)
    p_value = sum(abs(statistics.correlation(xs, rng.sample(ys, len(ys)))) >= abs(r) for _ in range(2000)) / 2000
    report["élites : classement au choix contre classement au lot suivant"][period] = {"élites": len(p), "corrélation": round(r, 3), "p (permutation)": p_value}
path = os.path.join(ROOT, "out", "analyses", "59", "bruit_selection.json")
json.dump(report, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(report, ensure_ascii=False, indent=1))

from trainer.evolution import track, tracker  # noqa: E402
from trainer.provenance import git_commit  # noqa: E402

mlflow = tracker("minimind-evolution", "fusion_bruit_selection", {"periods": " ; ".join(f"{k} {v.start}-{v.stop - 1}" for k, v in PERIODS.items())}, {"git_commit": git_commit(), "fichiers": os.path.relpath(path, ROOT), "lecture": "apres coup, sans verdict"})
metrics = {}
for key, period in (("early", "générations 0 à 2"), ("late", "générations 3 à 12")):
    got = report["élites : classement au choix contre classement au lot suivant"][period]
    metrics |= {f"corr_{key}": got["corrélation"], f"p_{key}": got["p (permutation)"], f"elites_{key}": got["élites"]}
metrics |= {f"gen0_gain_seed{i}": 100 * first[i]["fitness"] for i in range(len(labels))}
track(mlflow, "log_metrics", metrics)
track(mlflow, "end_run")
