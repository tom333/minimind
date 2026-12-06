"""
Plafond de la réparation à un token, sans modèle, sur les candidats de la fiche 45 (out/evals/verifier_<banc>.jsonl :
réponse gloutonne et 10 tirages de l'expert code par problème). Pour chaque problème dont aucun candidat ne passe les
exemples de l'énoncé, tous les mutants à un token de chaque candidat (corpus/taches.py:changes, les bogues de la tâche
« corriger » : opérateur échangé, and/or, True/False, min/max, entier ±1) sont exécutés sur ces exemples (2 s) ; ceux
qui les passent sont notés sur les tests cachés. Système : le premier mutant qui passe les exemples remplace la réponse
gloutonne. Les tests cachés ne servent qu'à noter.

Usage : python reparer_un_token.py humaneval|mbpp
"""
import json
import os
import sys
import time
import tokenize
from concurrent.futures import ThreadPoolExecutor

ROOT = "/data/projets/perso/minimind"
sys.path.insert(0, ROOT)

from corpus.taches import changes, inject
from trainer import evolution
from trainer.bac_a_sable import run_programs
from trainer.provenance import git_commit
from trainer.reecriture import practice
from trainer.verifier import EQ


def run_all(programs, timeout, size=100, workers=4):
    chunks = [programs[i : i + size] for i in range(0, len(programs), size)]
    with ThreadPoolExecutor(workers) as pool:
        return [ok for part in pool.map(lambda chunk: run_programs(chunk, timeout), chunks) for ok in part]


def mutants(candidate):
    lines = candidate.split("\n")
    try:
        return ["\n".join(inject(lines, change)) for change in changes(lines)]
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return []  # candidat que Python ne sait pas découper : rien à muter


bench, start = sys.argv[1], time.time()
if bench == "humaneval":
    rows = [json.loads(line) for line in open(os.path.join(ROOT, "dataset", "bancs", "humanevalplus.jsonl"))]
    problems = {r["task_id"]: ("", r["prompt"].rstrip(), r["test"] + f"\ncheck({r['entry_point']})\n") for r in rows}
else:
    problems = {it["task_id"]: (it["head"], it["prompt"].rstrip(), it["test"]) for half in "AB" for it in practice(half)}
records = [json.loads(line) for line in open(os.path.join(ROOT, "out", "evals", f"verifier_{bench}.jsonl"))]
before = sum(r["passed"][r["choice"]] for r in records)
eligible = [r for r in records if r["checks"] and not any(r["examples_ok"])]
jobs = []  # (problème, mutant), sans doublon, dans l'ordre des candidats puis des tokens
for r in eligible:
    seen = set(r["candidates"])
    for candidate in dict.fromkeys(r["candidates"]):
        for m in mutants(candidate):
            if m not in seen:
                seen.add(m)
                jobs.append((r, m))
print(f"{bench} : {len(records)} problèmes, système de la fiche 45 {before} justes ; {len(eligible)} sans candidat qui passe ses exemples ; {len(jobs)} mutants à un token", flush=True)
shown = run_all([problems[r["id"]][0] + problems[r["id"]][1] + m + "\n" + EQ + "\n".join(r["checks"]) + "\n" for r, m in jobs], 2)
passing = [(r, m) for (r, m), ok in zip(jobs, shown) if ok]
print(f"  {len(passing)} mutants passent les exemples ({(time.time() - start) / 60:.0f} min)", flush=True)
hidden = run_all([problems[r["id"]][0] + problems[r["id"]][1] + m + "\n\n" + problems[r["id"]][2] for r, m in passing], 20)
first, any_right = {}, set()
for (r, m), ok in zip(passing, hidden):
    first.setdefault(r["id"], ok)
    if ok:
        any_right.add(r["id"])
lost = sum(r["passed"][r["choice"]] for r in eligible if r["id"] in first)  # réponses gloutonnes justes remplacées
after = before - lost + sum(first.values())
result = {
    "problems": len(records), "system_before": before, "eligible": len(eligible), "mutants": len(jobs), "mutants_passing_examples": len(passing),
    "problems_repaired_on_examples": len(first), "first_repair_right": sum(first.values()), "any_repair_right": len(any_right), "system_after": after,
    "repairs": [{"id": r["id"], "mutant": m, "right": ok} for (r, m), ok in zip(passing, hidden)],
}
with open(os.path.join(ROOT, "out", "evals", f"reparer_un_token_{bench}.json"), "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False)
n = len(records)
print(
    f"  problèmes réparés sur leurs exemples : {len(first)} ; le premier mutant retenu est juste aux tests cachés : {sum(first.values())} ; "
    f"un mutant juste existe : {len(any_right)}\n"
    f"  système (plus haut = mieux) : {100 * before / n:.1f} % ({before}/{n}) → {100 * after / n:.1f} % ({after}/{n}) ; {(time.time() - start) / 60:.0f} min",
    flush=True,
)
tags = {"git_commit": git_commit(), "fichiers": f"out/evals/verifier_{bench}.jsonl, out/evals/reparer_un_token_{bench}.json", "fiche": "45 (candidats)"}
mlflow = evolution.tracker("minimind-evolution", f"reparer_un_token_{bench}", {"bench": bench, "timeout_examples": 2, "mutations": "corpus/taches.py:changes"}, tags)
evolution.track(mlflow, "log_metrics", {k: v for k, v in result.items() if k != "repairs"})
evolution.track(mlflow, "end_run")
