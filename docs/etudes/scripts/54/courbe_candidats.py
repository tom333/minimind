"""Étude 54, lecture ajoutée après les mesures à 100 tirages (aucun verdict) : la réussite selon le nombre de
candidats, N écrits avec contexte (N premiers de la passe spread1 à 100 tirages) contre N ordinaires, pour les juges
« premier » et « coder » (notes de systeme_union.py noter : out/evals/coder_<banc>.json). Résultat :
out/evals/courbe_candidats_<bancs>.json et MLflow.

    python courbe_candidats.py mbpp humaneval
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comparer_rag import ROOT, rows, sign_test  # noqa: E402

SIZES = (6, 11, 26, 51, 101)


def pick(row, scores, n, rule):
    cands = list(zip(row["candidates"][:n], row["examples_ok"][:n], row["passed"][:n]))
    passing = [c for c in cands if c[1]]
    if not passing:
        return bool(cands[0][2])
    if rule == "premier":
        return bool(passing[0][2])
    return bool(max(passing, key=lambda c: scores[c[0]])[2])  # max garde le premier en cas d'égalité


def main(benches):
    report, total = {}, {}
    for bench in benches:
        stem = os.path.join(ROOT, "out", "evals", f"verifier_{bench}_")
        base, rag = rows(f"{stem}k100.jsonl"), rows(f"{stem}spread1_k100.jsonl")
        scores = json.load(open(os.path.join(ROOT, "out", "evals", f"coder_{bench}.json"), encoding="utf-8"))
        out = {}
        for n in SIZES:
            for rule in ("premier", "coder"):
                a = [pick(rag[i], scores.get(str(i), {}), n, rule) for i in base]
                b = [pick(base[i], scores.get(str(i), {}), n, rule) for i in base]
                wins, losses = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))
                out[f"N = {n}, {rule}"] = {"avec contexte": sum(a), "ordinaires": sum(b), "gagnés": wins, "perdus": losses, "p": sign_test(wins, losses)}
                t = total.setdefault(f"N = {n}, {rule}", [0, 0])
                t[0] += wins
                t[1] += losses
        report[bench] = out
    report["somme"] = {k: {"gagnés": w, "perdus": l, "p": sign_test(w, l)} for k, (w, l) in total.items()}
    name = f"courbe_candidats_{'_'.join(benches)}"
    path = os.path.join(ROOT, "out", "evals", f"{name}.json")
    json.dump(report, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))

    from trainer.evolution import track, tracker
    from trainer.provenance import git_commit

    mlflow = tracker("" if os.environ.get("COURBE_ESSAI") else "minimind-evolution", name, {"benches": " ".join(benches)}, {"git_commit": git_commit(), "fichiers": os.path.relpath(path, ROOT)})
    names = {"premier": "first", "coder": "coder"}
    metrics = {}
    for bench in benches:
        for key, v in report[bench].items():
            n, rule = key.replace("N = ", "").split(", ")
            metrics[f"{bench}_n{n}_{names[rule]}_context"] = v["avec contexte"]
            metrics[f"{bench}_n{n}_{names[rule]}_ordinary"] = v["ordinaires"]
    track(mlflow, "log_metrics", metrics)
    track(mlflow, "end_run")


if __name__ == "__main__":
    main(sys.argv[1:])
