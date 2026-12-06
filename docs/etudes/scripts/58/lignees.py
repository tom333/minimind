"""Étude 58 : des lignées qui ont évolué à part (fiche 50) écrivent des candidats aux côtés de l'expert, sans rien
fondre ni entraîner. Chaque lignée écrit sa réponse gloutonne et 10 tirages (trainer/verifier.py --weights) ; ses 11
candidats sont réunis à ceux de l'expert (passes à 100 tirages des fiches 52 et 53) dans l'ordre fixé d'avance :
11 de l'expert, puis prédire 7, corriger 2, écrire 4. Mesures et verdicts : choix.txt.

    python lignees.py mbpp humaneval     (processeur : out/evals/lignees_mbpp_humaneval.json, verdicts)
    python lignees.py corpus             (banc maison : lecture sans verdict)
"""

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "54"))
from comparer_rag import ROOT, ascii_name, ceiling, first, pairs, rows, sign_test  # noqa: E402

EVALS = os.environ.get("LIGNEES_EVALS", os.path.join(ROOT, "out", "evals"))  # essais à blanc : un autre dossier, sans MLflow
TRIAL = "LIGNEES_EVALS" in os.environ
LINEAGES = ("predire7", "corriger2", "ecrire4")  # ordre de l'union (choix.txt)


def seconds(bench, name):
    """Secondes de carte par réponse écrite, lues dans le journal de la passe."""
    line = next(line for line in open(os.path.join(EVALS, f"verifier_{bench}_{name}.log"), encoding="utf-8") if line.startswith("écriture :"))
    m = re.match(r"écriture : ([\d.]+) min pour (\d+) réponses gloutonnes et (\d+) tirages", line)
    return 60 * float(m.group(1)) / (int(m.group(2)) + int(m.group(3)))


def versus(a, b):
    wins, losses = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))
    return {"gagnés": wins, "perdus": losses, "p": sign_test(wins, losses)}


def main(benches):
    report, per = {"lignées, dans l'ordre de l'union": list(LINEAGES)}, {}
    for bench in benches:
        expert = rows(os.path.join(EVALS, f"verifier_{bench}_k100.jsonl"))
        runs = {name: rows(os.path.join(EVALS, f"verifier_{bench}_{name}.jsonl")) for name in LINEAGES}
        ids = list(runs[LINEAGES[0]])
        assert all(list(r) == ids for r in runs.values()) and set(ids) <= set(expert), bench
        ex = {i: pairs(expert[i], 101) for i in ids}
        lin = {name: {i: pairs(r[i], 11) for i in ids} for name, r in runs.items()}
        got = {"expert : glouton": [bool(ex[i][0][1]) for i in ids]}
        for n in (11, 21, 44, 101):
            got[f"expert : premier {n}"] = [bool(first(ex[i][:n])) for i in ids]
            got[f"expert : plafond {n}"] = [ceiling(ex[i][:n]) for i in ids]
        for name in LINEAGES:
            got[f"{name} : glouton"] = [bool(lin[name][i][0][1]) for i in ids]
            got[f"{name} : premier 11"] = [bool(first(lin[name][i])) for i in ids]
            got[f"{name} : plafond 11"] = [ceiling(lin[name][i]) for i in ids]
            got[f"{name} : premier union 22"] = [bool(first(ex[i][:11] + lin[name][i])) for i in ids]
            got[f"{name} : plafond union 22"] = [ceiling(ex[i][:11] + lin[name][i]) for i in ids]
            got[f"{name} : nouveaux (aucun juste parmi les 101 de l'expert)"] = [ceiling(lin[name][i]) and not ceiling(ex[i]) for i in ids]
        union = {i: ex[i][:11] + [c for name in LINEAGES for c in lin[name][i]] for i in ids}
        got["union 44 : premier"] = [bool(first(union[i])) for i in ids]
        got["union 44 : plafond"] = [ceiling(union[i]) for i in ids]
        got["union 44 : nouveaux (aucun juste parmi les 101 de l'expert)"] = [any(ceiling(lin[n][i]) for n in LINEAGES) and not ceiling(ex[i]) for i in ids]
        out = {"problèmes": len(ids)} | {k: sum(v) for k, v in got.items()}
        out["tirages justes parmi les 10 premiers"] = {"expert": sum(sum(expert[i]["passed"][1:11]) for i in ids)} | {
            name: sum(sum(r[i]["passed"][1:11]) for i in ids) for name, r in runs.items()
        }
        out["secondes de carte par réponse"] = {name: seconds(bench, name) for name in LINEAGES}
        report[bench] = out
        for k, v in got.items():
            per.setdefault(k, []).extend(v)
    duels = [(f"{n} : {m}", f"expert : {m}") for n in LINEAGES for m in ("glouton", "premier 11", "plafond 11")]
    duels += [(f"{n} : {m} union 22", f"expert : {m} 21") for n in LINEAGES for m in ("premier", "plafond")]
    duels += [("union 44 : premier", "expert : premier 44"), ("union 44 : plafond", "expert : plafond 44")]
    report["face à face, bancs réunis"] = {f"{a} contre {b}": versus(per[a], per[b]) for a, b in duels}
    if set(benches) == {"mbpp", "humaneval"}:  # verdicts fixés d'avance : somme des deux bancs publics
        ceil, sys_ = (report["face à face, bancs réunis"][f"union 44 : {m} contre expert : {m} 44"] for m in ("plafond", "premier"))
        report["verdict"] = {
            "les lignées complètent l'expert": ceil["gagnés"] > ceil["perdus"] and ceil["p"] < 0.05,
            "le système gagne": sys_["gagnés"] > sys_["perdus"] and sys_["p"] < 0.05,
        }
    else:
        report["verdict"] = "lecture sans verdict (choix.txt)"
    name = f"lignees_{'_'.join(benches)}"
    path = os.path.join(EVALS, f"{name}.json")
    json.dump(report, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)

    from trainer.evolution import track, tracker
    from trainer.provenance import git_commit

    mlflow = tracker("" if TRIAL else "minimind-evolution", name, {"benches": " ".join(benches), "lineages": " ".join(LINEAGES)}, {"git_commit": git_commit(), "fichiers": os.path.relpath(path, ROOT)})
    metrics = {}
    for bench in benches:
        for k, v in report[bench].items():
            if isinstance(v, dict):
                metrics |= {ascii_name(f"{bench} {k} {kk}"): vv for kk, vv in v.items()}
            else:
                metrics[ascii_name(f"{bench} {k}")] = v
    track(mlflow, "log_metrics", metrics)
    if isinstance(report["verdict"], dict):
        track(mlflow, "set_tags", {ascii_name(k): str(v) for k, v in report["verdict"].items()})
    track(mlflow, "end_run")


if __name__ == "__main__":
    main(sys.argv[1:])
