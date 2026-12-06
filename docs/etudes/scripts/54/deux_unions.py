"""Étude 54 : deux façons d'écrire avec contexte comparées par leur union avec les 11 candidats ordinaires
(plafond et « premier » à 22 candidats), sur les mêmes problèmes. Choix.txt fixe le verdict.

    python deux_unions.py spread1_78k spread1 mbpp humaneval     (runs verifier_<banc>_<suffixe>)
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comparer_rag import ROOT, ascii_name, ceiling, first, leaked, pairs, references, rows, sign_test  # noqa: E402


def versus(a, b):
    wins, losses = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))
    return {"gagnés": wins, "perdus": losses, "p": sign_test(wins, losses)}


def main(one, two, benches):
    from trainer.evolution import track, tracker
    from trainer.provenance import git_commit

    report, total = {}, {}
    for bench in benches:
        stem = os.path.join(ROOT, "out", "evals", f"verifier_{bench}_")
        base, runs = rows(f"{stem}k100.jsonl"), {one: rows(f"{stem}{one}.jsonl"), two: rows(f"{stem}{two}.jsonl")}
        refs = references(bench)
        leak = {i for run in runs.values() for i, r in run.items() if any(leaked(c, refs[i]) for c in set(r["contexts"]))}
        ids = [i for i in base if i not in leak]
        per = {}
        for name, run in runs.items():
            per[f"plafond union {name}"] = [ceiling(pairs(base[i], 11) + pairs(run[i], 11)) for i in ids]
            per[f"premier union {name}"] = [first(pairs(base[i], 11) + pairs(run[i], 11)) for i in ids]
            per[f"plafond {name} 11"] = [ceiling(pairs(run[i], 11)) for i in ids]
            per[f"premier {name} 11"] = [first(pairs(run[i], 11)) for i in ids]
            per[f"nouveaux {name}"] = [ceiling(pairs(run[i], 11)) and not ceiling(pairs(base[i], 101)) for i in ids]
        per["plafond ordinaire 21"] = [ceiling(pairs(base[i], 21)) for i in ids]
        per["premier ordinaire 21"] = [first(pairs(base[i], 21)) for i in ids]
        for name, values in per.items():
            total.setdefault(name, []).extend(values)
        report[bench] = {"problèmes hors fuite": len(ids), "fuite": len(leak)} | {name: sum(values) for name, values in per.items()}
    report["somme"] = {
        f"plafond : union {one} contre union {two}": versus(total[f"plafond union {one}"], total[f"plafond union {two}"]),
        f"premier : union {one} contre union {two}": versus(total[f"premier union {one}"], total[f"premier union {two}"]),
        f"plafond : {one} contre {two}, 11 candidats": versus(total[f"plafond {one} 11"], total[f"plafond {two} 11"]),
        f"premier : {one} contre {two}, 11 candidats": versus(total[f"premier {one} 11"], total[f"premier {two} 11"]),
    }
    key = report["somme"][f"plafond : union {one} contre union {two}"]
    report["verdict"] = {f"{one} fait mieux que {two}": key["gagnés"] > key["perdus"] and key["p"] < 0.05}
    stem = f"unions_{one}_contre_{two}_{'_'.join(benches)}"
    path = os.path.join(ROOT, "out", "evals", f"{stem}.json")
    json.dump(report, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    mlflow = tracker("minimind-evolution", stem, {"one": one, "two": two, "benches": " ".join(benches)}, {"git_commit": git_commit(), "fichiers": os.path.relpath(path, ROOT)})
    track(mlflow, "log_metrics", {ascii_name(f"{bench} {k}"): v for bench in benches for k, v in report[bench].items()})
    track(mlflow, "set_tags", {ascii_name(k): str(v) for k, v in report["verdict"].items()})
    track(mlflow, "end_run")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
