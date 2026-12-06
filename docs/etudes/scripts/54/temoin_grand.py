"""Étude 54, témoin au hasard à 50 tirages : sur un banc, N candidats écrits avec un voisin trouvé (spread1, N premiers
de la passe à 100 tirages), N écrits avec une fonction au hasard (verifier_<banc>_hasard1_k50) et N ordinaires, pour
N = 11, 26, 51 ; hors problèmes à fuite de spread1. Verdict : choix.txt. Résultat : out/evals/temoin_grand_<banc>.json
et MLflow.

    python temoin_grand.py mbpp
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comparer_rag import ROOT, ascii_name, ceiling, first, leaked, pairs, references, rows, sign_test  # noqa: E402


def versus(a, b):
    wins, losses = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))
    return {"gagnés": wins, "perdus": losses, "p": sign_test(wins, losses)}


def main(bench):
    stem = os.path.join(ROOT, "out", "evals", f"verifier_{bench}_")
    runs = {"recherche": rows(f"{stem}spread1_k100.jsonl"), "hasard": rows(f"{stem}hasard1_k50.jsonl"), "ordinaire": rows(f"{stem}k100.jsonl")}
    refs = references(bench)
    leak = {i for i, r in runs["recherche"].items() if any(leaked(c, refs[i]) for c in set(r["contexts"]))}
    ids = [i for i in runs["ordinaire"] if i not in leak]
    report = {"problèmes hors fuite": len(ids), "fuite": sorted(leak)}
    for n in (11, 26, 51):
        per = {}
        for name, run in runs.items():
            per[f"premier {name}"] = [bool(first(pairs(run[i], n))) for i in ids]
            per[f"plafond {name}"] = [ceiling(pairs(run[i], n)) for i in ids]
        block = {name: sum(values) for name, values in per.items()}
        for name, run in runs.items():
            block[f"tirages justes {name}"] = sum(sum(run[i]["passed"][1:n]) for i in ids)
        for kind in ("premier", "plafond"):
            for a, b in (("recherche", "hasard"), ("hasard", "ordinaire"), ("recherche", "ordinaire")):
                block[f"{kind} : {a} contre {b}"] = versus(per[f"{kind} {a}"], per[f"{kind} {b}"])
        report[f"N = {n}"] = block
    last = report["N = 51"]
    search, chance = last["premier : recherche contre hasard"], last["premier : hasard contre ordinaire"]
    report["verdict"] = {
        "la recherche fait mieux que le hasard à 51 candidats": search["gagnés"] > search["perdus"] and search["p"] < 0.05,
        "un contexte au hasard suffit": chance["gagnés"] > chance["perdus"] and chance["p"] < 0.05,
    }
    name = f"temoin_grand_{bench}"
    path = os.path.join(ROOT, "out", "evals", f"{name}.json")
    json.dump(report, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))

    from trainer.evolution import track, tracker
    from trainer.provenance import git_commit

    mlflow = tracker("" if os.environ.get("TEMOIN_ESSAI") else "minimind-evolution", name, {"bench": bench}, {"git_commit": git_commit(), "fichiers": os.path.relpath(path, ROOT)})
    track(mlflow, "log_metrics", {ascii_name(f"{block} {k}"): v for block, values in report.items() if block.startswith("N = ") for k, v in values.items() if not isinstance(v, dict)})
    track(mlflow, "set_tags", {ascii_name(k): str(v) for k, v in report["verdict"].items()})
    track(mlflow, "end_run")


if __name__ == "__main__":
    main(sys.argv[1])
