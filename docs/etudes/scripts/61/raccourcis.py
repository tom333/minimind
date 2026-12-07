"""Étude 61, lecture après coup (sans verdict) du diagnostic : décisions justes par paire de jetons (correction ← bogue).

Le premier jeton qui diffère entre la réponse juste et la réponse boguée nomme la paire (blancs de tête ôtés : « 0 » et
« Ġ0 » vont ensemble) ; « == » s'écrit « Ġ= » puis « = », « != » « Ġ! » puis « = » : la paire = ← ! est donc
« == » écrit à la place du bogue « != ». Une lignée qui ne lit pas le contexte mais préfère un jeton fréquent réussit
une direction d'une paire et rate l'autre.

Entrée : out/evolution/diagnostic_bogues.json (trainer/fusion_bogues.py) ; un run MLflow raccourcis_61.
Usage : python docs/etudes/scripts/61/raccourcis.py
"""

import json
import os
import sys
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, ROOT)
from trainer.evolution import track, tracker  # noqa: E402
from trainer.fusion_bogues import right  # noqa: E402

SOURCE = os.path.join(ROOT, "out", "evolution", "diagnostic_bogues.json")
MODELS = ("ancetre", "lignee2", "lignee6", "moyenne", "fusion")
MIN = 15  # tâches au moins par direction affichée

with open(SOURCE, encoding="utf-8") as f:
    report = json.load(f)
rows = defaultdict(list)
for i, item in enumerate(report["items"]):
    rows[(item["fix"].strip(), item["bug"].strip())].append(i)
pairs = sorted((p for p in rows if len(rows[p]) >= MIN), key=lambda p: -len(rows[p]))
mlflow = tracker(
    "minimind-evolution",
    "raccourcis_61",
    {"source": SOURCE, "min": MIN},
    {"etude": "61"},
)
print(
    f"décisions toutes justes en % (plus haut = mieux), par paire correction ← bogue, {MIN} tâches au moins"
)
print("paire\ttâches\t" + "\t".join(MODELS))
for k, (fix, bug) in enumerate(pairs):
    idx = rows[(fix, bug)]
    rates = {
        m: 100 * sum(right(report["readings"][m][i]) for i in idx) / len(idx)
        for m in MODELS
    }
    print(
        f"{fix!r} ← {bug!r}\t{len(idx)}\t"
        + "\t".join(f"{rates[m]:.1f}" for m in MODELS)
    )
    track(mlflow, "log_param", f"pair{k}", f"{fix} <- {bug}")
    track(
        mlflow,
        "log_metrics",
        {f"pair{k}_n": len(idx)} | {f"pair{k}_{m}": rates[m] for m in MODELS},
    )
track(mlflow, "end_run")
