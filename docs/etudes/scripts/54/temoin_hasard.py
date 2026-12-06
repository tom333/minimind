"""Étude 54, témoin : le même essai avec 2 fonctions de l'index tirées au hasard à la place des 2 plus proches
(verifier.py --retrieve 2 --random_context, runs verifier_<banc>_hasard2). Si l'union avec le hasard gagne autant que
l'union avec la recherche, le gain vient de la diversité des invites, pas de la recherche. Choix.txt fixe le verdict.

    python temoin_hasard.py mbpp humaneval
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comparer_rag import ROOT, ceiling, first, pairs, rows, sign_test  # noqa: E402


def versus(a, b):
    wins, losses = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))
    return {"gagnés": wins, "perdus": losses, "p": sign_test(wins, losses)}


def main(benches):
    from trainer.evolution import track, tracker
    from trainer.provenance import git_commit

    report, total = {}, {}
    for bench in benches:
        stem = os.path.join(ROOT, "out", "evals", f"verifier_{bench}_")
        base, near, chance = rows(f"{stem}k100.jsonl"), rows(f"{stem}rag2.jsonl"), rows(f"{stem}hasard2.jsonl")
        per = {
            "plafond union recherche": [ceiling(pairs(base[i], 11) + pairs(near[i], 11)) for i in base],
            "plafond union hasard": [ceiling(pairs(base[i], 11) + pairs(chance[i], 11)) for i in base],
            "plafond ordinaire 21": [ceiling(pairs(base[i], 21)) for i in base],
            "premier union recherche": [first(pairs(base[i], 11) + pairs(near[i], 11)) for i in base],
            "premier union hasard": [first(pairs(base[i], 11) + pairs(chance[i], 11)) for i in base],
            "premier ordinaire 21": [first(pairs(base[i], 21)) for i in base],
            "plafond recherche 11": [ceiling(pairs(near[i], 11)) for i in base],
            "plafond hasard 11": [ceiling(pairs(chance[i], 11)) for i in base],
            "nouveaux recherche": [ceiling(pairs(near[i], 11)) and not ceiling(pairs(base[i], 101)) for i in base],
            "nouveaux hasard": [ceiling(pairs(chance[i], 11)) and not ceiling(pairs(base[i], 101)) for i in base],
        }
        for name, values in per.items():
            total.setdefault(name, []).extend(values)
        report[bench] = {name: sum(values) for name, values in per.items()}
    report["somme"] = {
        "plafond : union hasard contre ordinaire 21": versus(total["plafond union hasard"], total["plafond ordinaire 21"]),
        "plafond : union recherche contre union hasard": versus(total["plafond union recherche"], total["plafond union hasard"]),
        "premier : union recherche contre union hasard": versus(total["premier union recherche"], total["premier union hasard"]),
    }
    a, b = report["somme"]["plafond : union hasard contre ordinaire 21"], report["somme"]["plafond : union recherche contre union hasard"]
    report["verdict"] = {
        "le hasard complète aussi": a["gagnés"] > a["perdus"] and a["p"] < 0.05,
        "la recherche fait mieux que le hasard": b["gagnés"] > b["perdus"] and b["p"] < 0.05,
    }
    stem = f"temoin_hasard_{'_'.join(benches)}"
    path = os.path.join(ROOT, "out", "evals", f"{stem}.json")
    json.dump(report, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    mlflow = tracker("minimind-evolution", stem, {"benches": " ".join(benches)}, {"git_commit": git_commit(), "fichiers": os.path.relpath(path, ROOT)})
    names = {"plafond union recherche": "ceiling_union_search", "plafond union hasard": "ceiling_union_random", "plafond ordinaire 21": "ceiling_ordinary21", "premier union recherche": "first_union_search", "premier union hasard": "first_union_random", "premier ordinaire 21": "first_ordinary21", "plafond recherche 11": "ceiling_search11", "plafond hasard 11": "ceiling_random11", "nouveaux recherche": "new_search", "nouveaux hasard": "new_random"}
    track(mlflow, "log_metrics", {f"{bench}_{names[k]}": v for bench in benches for k, v in report[bench].items()})
    track(mlflow, "set_tags", {"hasard_complete_aussi": str(report["verdict"]["le hasard complète aussi"]), "recherche_mieux_que_hasard": str(report["verdict"]["la recherche fait mieux que le hasard"])})
    track(mlflow, "end_run")


if __name__ == "__main__":
    main(sys.argv[1:])
