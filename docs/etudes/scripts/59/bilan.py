"""Étude 59 : le meilleur génome de la fusion évolutive (fusion_s1) écrit sa réponse gloutonne et 10 tirages sur le banc
maison, MBPP+ et HumanEval+ (protocole de l'étude 58, trainer/verifier.py --weights) ; il est comparé à 11 candidats à
l'expert (11 premiers candidats de ses passes à 100) et aux lignées de l'étude 58. Verdicts fixés d'avance : choix.txt.

    python bilan.py        (processeur : out/evals/fusion_bilan.json, run MLflow fusion_bilan)
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "54"))
from comparer_rag import ROOT, ascii_name, ceiling, first, pairs, rows, sign_test  # noqa: E402

EVALS = os.environ.get("FUSION_EVALS", os.path.join(ROOT, "out", "evals"))  # essais à blanc : un autre dossier, sans MLflow
TRIAL = "FUSION_EVALS" in os.environ
SERIES = os.environ.get("FUSION_SERIES", os.path.join(ROOT, "out", "evolution", "fusion_s1.jsonl"))
OTHERS = ("corriger2", "predire7", "ecrire4")  # lignées de l'étude 58 ; corriger2, la meilleure au banc maison
MEASURES = ("glouton", "premier 11", "plafond 11")


def versus(a, b):
    wins, losses = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))
    return {"gagnés": wins, "perdus": losses, "p": sign_test(wins, losses)}


def won(duel):
    return duel["gagnés"] > duel["perdus"] and duel["p"] < 0.05


def main():
    report, per = {}, {}
    final = [json.loads(line) for line in open(SERIES, encoding="utf-8") if '"final"' in line]
    if final:
        report["note finale de fusion.py (tenus à part)"] = {
            "générations": final[-1]["generations"],
            "acquis": final[-1]["acquis"],
            "génome du meilleur": final[-1]["genome"],
            "entièrement justes, %": {k: 100 * v["right"] for k, v in final[-1]["final"].items()},
        }
    for bench in ("corpus", "mbpp", "humaneval"):
        path = os.path.join(EVALS, f"verifier_{bench}_fusion.jsonl")
        if not os.path.exists(path):
            report[bench] = "passe absente"
            continue
        fused = rows(path)
        ids = list(fused)
        expert = rows(os.path.join(EVALS, f"verifier_{bench}_k100.jsonl"))
        runs = {"fusion": fused, "expert": expert}
        runs |= {n: rows(os.path.join(EVALS, f"verifier_{bench}_{n}.jsonl")) for n in OTHERS}
        assert all(set(ids) <= set(r) for r in runs.values()), bench
        got = {}
        for name, run in runs.items():
            cands = {i: pairs(run[i], 11) for i in ids}
            got[f"{name} : glouton"] = [bool(cands[i][0][1]) for i in ids]
            got[f"{name} : premier 11"] = [bool(first(cands[i])) for i in ids]
            got[f"{name} : plafond 11"] = [ceiling(cands[i]) for i in ids]
        out = {"problèmes": len(ids)} | {k: sum(v) for k, v in got.items()}
        out["face à face"] = {
            f"fusion contre {n}, {m}": versus(got[f"fusion : {m}"], got[f"{n} : {m}"]) for n in ("expert", *OTHERS) for m in MEASURES
        }
        report[bench] = out
        per[bench] = got
    verdict = {}
    if "corpus" in per:
        verdict["V1 la fusion depasse la meilleure lignee"] = won(report["corpus"]["face à face"]["fusion contre corriger2, premier 11"])
        verdict["V2 la fusion depasse l expert"] = won(report["corpus"]["face à face"]["fusion contre expert, premier 11"])
    public = [b for b in ("mbpp", "humaneval") if b in per]
    if public:
        guard = versus(*([v for b in public for v in per[b][f"{n} : premier 11"]] for n in ("fusion", "expert")))
        report["garde, bancs publics réunis : fusion contre expert, premier 11"] = guard | {"bancs": public}
        verdict["recul significatif sur les bancs publics"] = guard["perdus"] > guard["gagnés"] and guard["p"] < 0.05
    report["verdict"] = verdict
    path = os.path.join(EVALS, "fusion_bilan.json")
    json.dump(report, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)

    from trainer.evolution import track, tracker
    from trainer.provenance import git_commit

    mlflow = tracker("" if TRIAL else "minimind-evolution", "fusion_bilan", {"series": os.path.relpath(SERIES, ROOT)}, {"git_commit": git_commit(), "fichiers": os.path.relpath(path, ROOT)})
    metrics = {}
    for bench in per:
        for k, v in report[bench].items():
            if k == "face à face":
                for duel, r in v.items():
                    metrics |= {ascii_name(f"{bench} {duel} {kk}"): vv for kk, vv in r.items()}
            else:
                metrics[ascii_name(f"{bench} {k}")] = v
    if final:
        metrics |= {ascii_name(f"held right {k}"): v for k, v in report["note finale de fusion.py (tenus à part)"]["entièrement justes, %"].items()}
    track(mlflow, "log_metrics", metrics)
    track(mlflow, "set_tags", {ascii_name(k): str(v) for k, v in verdict.items()})
    track(mlflow, "end_run")


if __name__ == "__main__":
    main()
