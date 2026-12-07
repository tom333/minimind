"""Étude 59 : banc « une fonction dans un vrai module » (corpus/modules.py, fichiers 80 à 239, jamais lus), première
lecture : l'expert et le meilleur génome de la fusion écrivent leur réponse gloutonne et 10 tirages sur les
MODULES_LIMIT premiers problèmes (trainer/verifier.py modules --limit). Comparaison à 11 candidats, sans verdict
(choix.txt) : c'est l'étalonnage de la marche. Relu aussi sans les problèmes dont la fonction est déjà dans les
fichiers d'entraînement (deja_vus.py : out/analyses/59/deja_vus.json).

    python modules_bilan.py    (processeur : out/evals/modules_bilan.json, run MLflow modules_bilan)
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "54"))
from comparer_rag import ROOT, ascii_name, ceiling, first, pairs, rows, sign_test  # noqa: E402

EVALS = os.environ.get("MODULES_EVALS", os.path.join(ROOT, "out", "evals"))  # essais à blanc : un autre dossier, sans MLflow
TRIAL = "MODULES_EVALS" in os.environ
NAMES = ("expert", "fusion")


def versus(a, b):
    wins, losses = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))
    return {"gagnés": wins, "perdus": losses, "p": sign_test(wins, losses)}


def block(runs, ids):
    """Problèmes justes à 11 candidats (glouton, premier qui passe les exemples, plafond), et fusion contre expert."""
    got = {}
    for name, run in runs.items():
        cands = {i: pairs(run[i], 11) for i in ids}
        got[f"{name} : glouton"] = [bool(cands[i][0][1]) for i in ids]
        got[f"{name} : premier 11"] = [bool(first(cands[i])) for i in ids]
        got[f"{name} : plafond 11"] = [ceiling(cands[i]) for i in ids]
        got[f"{name} : passe les exemples (un candidat au moins)"] = [any(run[i]["examples_ok"]) for i in ids]
    report = {"problèmes": len(ids)} | {k: sum(v) for k, v in got.items()}
    if "fusion" in runs:
        report["face à face"] = {f"fusion contre expert, {m}": versus(got[f"fusion : {m}"], got[f"expert : {m}"]) for m in ("glouton", "premier 11", "plafond 11")}
    return report


def main():
    runs = {n: rows(p) for n in NAMES if os.path.exists(p := os.path.join(EVALS, f"verifier_modules_{n}.jsonl"))}
    ids = list(runs["expert"])
    seen = set(json.load(open(os.path.join(ROOT, "out", "analyses", "59", "deja_vus.json"), encoding="utf-8"))["identifiants déjà vus"])
    report = block(runs, ids)
    report["sans les problèmes déjà vus à l'entraînement"] = block(runs, [i for i in ids if i not in seen])
    path = os.path.join(EVALS, "modules_bilan.json")
    json.dump(report, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)

    from trainer.evolution import track, tracker
    from trainer.provenance import git_commit

    mlflow = tracker("" if TRIAL else "minimind-evolution", "modules_bilan", {"problems": len(ids), "models": " ".join(runs)}, {"git_commit": git_commit(), "fichiers": os.path.relpath(path, ROOT)})
    metrics = {}
    for prefix, part in (("", report), ("unseen ", report["sans les problèmes déjà vus à l'entraînement"])):
        metrics |= {ascii_name(prefix + k): v for k, v in part.items() if not isinstance(v, dict)}
        for duel, r in part.get("face à face", {}).items():
            metrics |= {ascii_name(f"{prefix}{duel} {kk}"): vv for kk, vv in r.items()}
    track(mlflow, "log_metrics", metrics)
    track(mlflow, "end_run")


if __name__ == "__main__":
    main()
