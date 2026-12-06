"""Étude 54, explication (aucun verdict) : ce que les candidats justes font du contexte. Pour chaque passe : tirages
justes (10 par problème) et tirages qui passent les exemples, face aux 10 premiers tirages ordinaires ; parmi les
candidats justes (glouton compris), ceux qui appellent une fonction du contexte et ceux dont le corps ressemble à
celui d'une fonction du contexte (difflib ≥ 0,8 sur les corps sans docstring, réécrits par ast).

    python usage_du_contexte.py corpus rag2 spread1 hasard2     (runs verifier_<banc>_<suffixe>)
"""

import ast
import difflib
import json
import os
import re
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comparer_rag import ROOT, rows  # noqa: E402

warnings.filterwarnings("ignore", category=SyntaxWarning)


def bodies(code, only=None):
    """Corps sans docstring des fonctions de premier niveau (de la seule fonction `only` si donnée)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    out = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and only in (None, node.name):
            body = node.body[1:] if isinstance(node.body[0], ast.Expr) and isinstance(getattr(node.body[0], "value", None), ast.Constant) else node.body
            out.append("\n".join(ast.unparse(s) for s in body))
    return out


def main(bench, suffixes):
    stem = os.path.join(ROOT, "out", "evals", f"verifier_{bench}_")
    base = rows(f"{stem}k100.jsonl")
    prompts = {}
    if bench == "mbpp":
        from trainer.reecriture import practice

        for half in "AB":
            for it in practice(half):
                prompts[it["task_id"]] = it["prompt"].rstrip()
    else:
        name = "humanevalplus.jsonl" if bench == "humaneval" else "corpus.jsonl"
        for r in map(json.loads, open(os.path.join(ROOT, "dataset", "bancs", name), encoding="utf-8")):
            prompts[r["task_id"]] = r["prompt"].rstrip()
    report = {"ordinaire": {"tirages": 10 * len(base), "tirages justes": sum(sum(r["passed"][1:11]) for r in base.values()), "tirages qui passent les exemples": sum(sum(r["examples_ok"][1:11]) for r in base.values())}}
    for suffix in suffixes:
        run = rows(f"{stem}{suffix}.jsonl")
        out = {"tirages": 10 * len(run), "tirages justes": sum(sum(r["passed"][1:11]) for r in run.values()), "tirages qui passent les exemples": sum(sum(r["examples_ok"][1:11]) for r in run.values()), "candidats justes (11)": 0, "appellent une fonction du contexte": 0, "corps proche d'une fonction du contexte": 0}
        for i, r in run.items():
            entry = re.findall(r"^def (\w+)\(", prompts[i], re.M)[-1]
            for cand, ctx, right in zip(r["candidates"][:11], r["contexts"][:11], r["passed"][:11]):
                if not right:
                    continue
                out["candidats justes (11)"] += 1
                shown = re.findall(r"^def (\w+)\(", ctx, re.M)
                out["appellent une fonction du contexte"] += any(re.search(rf"\b{re.escape(n)}\(", cand) for n in shown if n != entry)
                mine = bodies(prompts[i].lstrip("\n") + cand, entry)
                out["corps proche d'une fonction du contexte"] += any(difflib.SequenceMatcher(None, m, b, autojunk=False).ratio() >= 0.8 for m in mine for b in bodies(ctx))
        report[suffix] = out
    path = os.path.join(ROOT, "out", "evals", f"usage_du_contexte_{bench}.json")
    json.dump(report, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))

    from trainer.evolution import track, tracker
    from trainer.provenance import git_commit

    mlflow = tracker("" if os.environ.get("USAGE_ESSAI") else "minimind-evolution", f"usage_du_contexte_{bench}", {"bench": bench, "runs": " ".join(suffixes)}, {"git_commit": git_commit(), "fichiers": os.path.relpath(path, ROOT)})
    names = {"tirages": "draws", "tirages justes": "right_draws", "tirages qui passent les exemples": "passing_draws", "candidats justes (11)": "right_candidates", "appellent une fonction du contexte": "calling_context", "corps proche d'une fonction du contexte": "near_context_body"}
    track(mlflow, "log_metrics", {f"{re.sub(r'[^0-9A-Za-z]+', '_', s)}_{names[k]}": v for s, block in report.items() if s != "ordinaire" for k, v in block.items()} | {f"ordinary_{names[k]}": v for k, v in report["ordinaire"].items()})
    track(mlflow, "end_run")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
