"""Étude 54, prolongement de la courbe de taille, sans carte : l'index contient-il un voisin proche de la solution ?
Pour chaque index (tous tirés des fichiers 0 à 79 du jeu public) et chaque problème du banc maison : les voisins que
verrait spread1 à 10 tirages (les 11 premiers de 150 tokens au plus parmi les 20 mieux classés, fonction de même nom
exclue), quasi-copies de la référence (≥ 0,9) écartées ; ressemblance du plus proche à la référence (celle du contrôle
de fuite). Requête ordinaire (nom + énoncé) et requête référence (la solution cachée : plafond de la recherche).
Résultat : out/evals/couverture_corpus.json et MLflow.

    python couverture.py [tout.jsonl]      (index « tout » : index_tout.py ; absent : non mesuré)
"""

import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comparer_rag import ROOT, ascii_name, references  # noqa: E402
from proximite import likeness  # noqa: E402

LARGE = "/tmp/minimind_outils/index_large.jsonl"


def indexes(everything):
    base = [json.loads(line) for line in open(os.path.join(ROOT, "dataset", "code", "voir", "fonctions.jsonl"), encoding="utf-8")]
    yield "3 000", random.Random(0).sample(base, 3000)
    yield "10 000", random.Random(0).sample(base, 10000)
    yield "29 909 (fiche 48)", base
    if os.path.exists(LARGE):  # fiche 52 : {name, arity, source}
        yield "74 480 (large, fiche 52)", [{"name": r["name"], "head": r["source"].rstrip("\n"), "body": []} for r in map(json.loads, open(LARGE, encoding="utf-8"))]
    if everything and os.path.exists(everything):
        yield "tout", [json.loads(line) for line in open(everything, encoding="utf-8")]


def main(everything):
    from transformers import AutoTokenizer

    from corpus.recherche import Index

    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "dataset", "code", "tokenizer_fr65_16k_code"))
    probs = [json.loads(line) for line in open(os.path.join(ROOT, "dataset", "bancs", "corpus.jsonl"), encoding="utf-8")]
    refs = references("corpus")
    queries = {
        "requête ordinaire": [p["entry_point"] + " " + p["prompt"].rstrip() for p in probs],
        "requête référence": [p["prompt"] + p["canonical_solution"] for p in probs],
    }
    report = {}
    for name, functions in indexes(everything):
        began = time.time()
        index = Index(functions)
        block = {"fonctions": len(functions)}
        for kind, texts in queries.items():
            ranked = index.top(texts, 20, [{p["entry_point"]} for p in probs])
            best, copies = [], 0
            for p, rows in zip(probs, ranked):
                near = [index.sources[j] for j in rows if len(tok(index.sources[j], add_special_tokens=False).input_ids) <= 150][:11]
                scores = [likeness(f.rstrip() + "\n", refs[p["task_id"]]) for f in near]
                copies += any(s >= 0.9 for s in scores)
                best.append(max((s for s in scores if s < 0.9), default=0.0))
            block[kind] = {
                "voisin à 0,5 ou plus": sum(s >= 0.5 for s in best),
                "voisin à 0,7 ou plus": sum(s >= 0.7 for s in best),
                "ressemblance médiane du plus proche": round(sorted(best)[len(best) // 2], 3),
                "problèmes avec une quasi-copie (≥ 0,9) parmi les 11": copies,
            }
        block["secondes (index et recherche)"] = round(time.time() - began)
        report[name] = block
        print(name, json.dumps(block, ensure_ascii=False), flush=True)
    path = os.path.join(ROOT, "out", "evals", "couverture_corpus.json")
    json.dump(report, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    from trainer.evolution import track, tracker
    from trainer.provenance import git_commit

    mlflow = tracker("" if os.environ.get("COUVERTURE_ESSAI") else "minimind-evolution", "couverture_corpus", {"problems": len(probs)}, {"git_commit": git_commit(), "fichiers": os.path.relpath(path, ROOT)})
    metrics = {}
    for n, (name, block) in enumerate(report.items()):
        metrics[f"index{n}_functions"] = block["fonctions"]
        for kind in queries:
            for k, v in block[kind].items():
                metrics[ascii_name(f"index{n} {kind} {k}")] = v
    track(mlflow, "log_metrics", metrics)
    track(mlflow, "end_run")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
