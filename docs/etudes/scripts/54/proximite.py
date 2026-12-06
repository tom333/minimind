"""Étude 54, explication (aucun verdict) : la réussite avec contexte selon la ressemblance entre la solution de
référence et le voisin montré. Par problème : le voisin le plus proche parmi ceux des 11 candidats ; par candidat :
son propre voisin. Ressemblance : difflib sur les textes aux espaces réduits (celle du contrôle de fuite). Repère :
les 11 candidats ordinaires des mêmes problèmes. Résultat : out/evals/proximite_<banc>.json et MLflow.

    python proximite.py corpus spread1 spread1_oracle spread1_brouillon     (runs verifier_<banc>_<suffixe>)
"""

import difflib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comparer_rag import ROOT, ascii_name, ceiling, first, functions, pairs, references, rows  # noqa: E402

EDGES = (0.3, 0.5, 0.7, 0.9)
NAMES = ["< 0,3", "0,3 à 0,5", "0,5 à 0,7", "0,7 à 0,9", "≥ 0,9"]


def bucket(s):
    return NAMES[sum(s >= e for e in EDGES)]


def likeness(context, refs, seen={}):
    key = (context, tuple(refs))
    if key not in seen:
        try:
            shown = functions(context)
        except SyntaxError:  # fonction d'index que ast ne relit pas seule : texte entier
            shown = [" ".join(context.split())]
        seen[key] = max((difflib.SequenceMatcher(None, f, g, autojunk=False).ratio() for f in shown for g in refs), default=0.0)
    return seen[key]


def main(bench, suffixes):
    stem = os.path.join(ROOT, "out", "evals", f"verifier_{bench}_")
    base, refs = rows(f"{stem}k100.jsonl"), references(bench)
    report = {}
    for suffix in suffixes:
        run = rows(f"{stem}{suffix}.jsonl")
        by_problem = {name: {"problèmes": 0, "premier B 11": 0, "premier ordinaire 11": 0, "plafond B 11": 0, "plafond ordinaire 11": 0, "glouton B": 0, "glouton ordinaire": 0} for name in NAMES}
        by_candidate = {name: {"candidats": 0, "justes B": 0, "justes ordinaires attendus": 0.0} for name in NAMES}
        for i, r in run.items():
            near = [likeness(c, refs[i]) for c in r["contexts"][:11]]
            b, o = pairs(r, 11), pairs(base[i], 11)
            block = by_problem[bucket(max(near))]
            block["problèmes"] += 1
            block["premier B 11"] += bool(first(b))
            block["premier ordinaire 11"] += bool(first(o))
            block["plafond B 11"] += ceiling(b)
            block["plafond ordinaire 11"] += ceiling(o)
            block["glouton B"] += bool(b[0][1])
            block["glouton ordinaire"] += bool(o[0][1])
            usual = sum(right for _, right in o) / len(o)
            for s, (_, right) in zip(near, b):
                block = by_candidate[bucket(s)]
                block["candidats"] += 1
                block["justes B"] += bool(right)
                block["justes ordinaires attendus"] += usual
        for block in by_candidate.values():
            block["justes ordinaires attendus"] = round(block["justes ordinaires attendus"], 1)
        report[suffix] = {"par problème (voisin le plus proche des 11)": by_problem, "par candidat (son voisin)": by_candidate}
    name = f"proximite_{bench}"
    path = os.path.join(ROOT, "out", "evals", f"{name}.json")
    json.dump(report, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))

    from trainer.evolution import track, tracker
    from trainer.provenance import git_commit

    mlflow = tracker("" if os.environ.get("PROXIMITE_ESSAI") else "minimind-evolution", name, {"bench": bench, "runs": " ".join(suffixes)}, {"git_commit": git_commit(), "fichiers": os.path.relpath(path, ROOT)})
    metrics = {}
    for suffix, blocks in report.items():
        for level, tag in (("par problème (voisin le plus proche des 11)", "pb"), ("par candidat (son voisin)", "cand")):
            for n, name_ in enumerate(NAMES):
                for k, v in blocks[level][name_].items():
                    metrics[ascii_name(f"{suffix} {tag} b{n} {k}")] = v
    track(mlflow, "log_metrics", metrics)
    track(mlflow, "end_run")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
