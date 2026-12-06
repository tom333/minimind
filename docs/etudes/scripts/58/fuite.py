"""Étude 58, contrôle après coup, sans verdict : le gain des lignées sur le banc maison vient-il de fonctions proches
qu'elles auraient apprises pendant l'évolution ? Les lignées de la fiche 50 ont vécu sur des tâches tirées des 29 909
fonctions de la fiche 48 (fichiers 0 à 79) ; le banc maison vient des fichiers 80 à 239. Pour chaque problème : la
ressemblance à la solution de référence de la plus proche de ces fonctions (les 20 premières par BM25, la référence
pour requête, mesure de l'étude 54), puis « premier » et plafond à 11 candidats, lignées contre expert, par tranche.

    python fuite.py     (processeur, 1 min ; out/evals/lignees_fuite_corpus.json)
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "54"))
from comparer_rag import ROOT, ascii_name, ceiling, first, pairs, references, rows, sign_test  # noqa: E402
from proximite import likeness  # noqa: E402

LINEAGES = ("predire7", "corriger2", "ecrire4")
SLICES = {"< 0,5": (0.0, 0.5), "0,5 à 0,7": (0.5, 0.7), "0,7 et plus": (0.7, 2.0)}


def main():
    from corpus.recherche import Index

    E = os.path.join(ROOT, "out", "evals")
    probs = [json.loads(line) for line in open(os.path.join(ROOT, "dataset", "bancs", "corpus.jsonl"), encoding="utf-8")]
    index = Index([json.loads(line) for line in open(os.path.join(ROOT, "dataset", "code", "voir", "fonctions.jsonl"), encoding="utf-8")])
    refs = references("corpus")
    ranked = index.top([p["prompt"] + p["canonical_solution"] for p in probs], 20)
    close = {p["task_id"]: max(likeness(index.sources[j], refs[p["task_id"]]) for j in rows_) for p, rows_ in zip(probs, ranked)}
    expert = rows(os.path.join(E, "verifier_corpus_k100.jsonl"))
    runs = {name: rows(os.path.join(E, f"verifier_corpus_{name}.jsonl")) for name in LINEAGES}
    report = {}
    for label, (lo, hi) in SLICES.items():
        ids = [i for i, s in close.items() if lo <= s < hi]
        block = {"problèmes": len(ids), "expert : premier 11": sum(bool(first(pairs(expert[i], 11))) for i in ids), "expert : plafond 11": sum(ceiling(pairs(expert[i], 11)) for i in ids)}
        for name, run in runs.items():
            a = {i: bool(first(pairs(run[i], 11))) for i in ids}
            b = {i: bool(first(pairs(expert[i], 11))) for i in ids}
            wins, losses = sum(a[i] and not b[i] for i in ids), sum(b[i] and not a[i] for i in ids)
            block[f"{name} : premier 11"] = sum(a.values())
            block[f"{name} : plafond 11"] = sum(ceiling(pairs(run[i], 11)) for i in ids)
            block[f"{name} contre expert, premier 11"] = {"gagnés": wins, "perdus": losses, "p": sign_test(wins, losses)}
        report[label] = block
    path = os.path.join(E, "lignees_fuite_corpus.json")
    json.dump(report, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))

    from trainer.evolution import track, tracker
    from trainer.provenance import git_commit

    mlflow = tracker("minimind-evolution", "lignees_fuite_corpus", {"index": "fiche 48, 29909 fonctions", "query": "reference"}, {"git_commit": git_commit(), "fichiers": os.path.relpath(path, ROOT)})
    metrics = {ascii_name(f"{label} {k}"): v for label, block in report.items() for k, v in block.items() if not isinstance(v, dict)}
    track(mlflow, "log_metrics", metrics)
    track(mlflow, "end_run")


if __name__ == "__main__":
    main()
