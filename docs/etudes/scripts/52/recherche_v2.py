"""Chercher au lieu de savoir, sans oracle ni entraînement, sur un index donné de fonctions d'auteur.
Pour chaque problème de HumanEval+ et MBPP+ : les K fonctions de l'index les plus proches de l'énoncé (BM25 sur nom,
docstring et corps) parmi celles qui ont le nombre de paramètres demandé (les autres ne peuvent pas être appelées
telles quelles), rebaptisées. Mesures :
  plafond    une des 1, 3, 5, K plus proches passe les tests cachés
  systèmes   juge = exemples de l'énoncé (Python) ; candidats de l'expert = les 11 de la fiche 45
             (out/evals/verifier_<banc>.jsonl) ; les tests cachés ne servent qu'à noter le candidat retenu
               fiche 45         premier candidat de l'expert qui passe ses exemples, sinon sa réponse gloutonne
               recherche seule  première fonction de l'index qui passe les exemples, sinon la plus proche
               expert d'abord   candidat de l'expert qui passe, sinon fonction de l'index qui passe, sinon gloutonne
               corpus d'abord   fonction de l'index qui passe, sinon candidat de l'expert qui passe, sinon gloutonne
Règles fixées avant la mesure. Usage : python recherche_v2.py index.jsonl nom [K]"""
import ast
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = "/data/projets/perso/minimind"
sys.path.insert(0, ROOT)
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

from trainer import evolution
from trainer.bac_a_sable import run_programs
from trainer.provenance import git_commit
from trainer.reecriture import practice
from trainer.verifier import EQ

path, label = sys.argv[1], sys.argv[2]
K = int(sys.argv[3]) if len(sys.argv) > 3 else 10


def words(text):
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return [w for w in re.split(r"[^a-z0-9]+", text.lower()) if w]


def run_all(programs, timeout, size=100, workers=4):
    chunks = [programs[i : i + size] for i in range(0, len(programs), size)]
    with ThreadPoolExecutor(workers) as pool:
        return [ok for part in pool.map(lambda chunk: run_programs(chunk, timeout), chunks) for ok in part]


def arity_of(source, name):
    """Nombre de paramètres de la dernière fonction `name` de `source` (None si elle n'y est pas)."""
    found = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name]
    return len(found[-1].args.args) if found else None


start = time.time()
names, sources, arities = [], [], []
for f in map(json.loads, open(path, encoding="utf-8")):
    source = f.get("source") or f["head"] + "\n" + "\n".join(f["body"]) + "\n"
    names.append(f["name"]), sources.append(source), arities.append(f["arity"] if "arity" in f else arity_of(source, f["name"]))
arities = np.array([-1 if a is None else a for a in arities])
vec = CountVectorizer(analyzer=words)
X = vec.fit_transform(" ".join([name] * 3) + " " + src for name, src in zip(names, sources)).astype(np.float32).tocsr()
n, lengths = X.shape[0], np.asarray(X.sum(1)).ravel()
df = np.asarray((X > 0).sum(0)).ravel()
idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
k1, b = 1.5, 0.75
coo = X.tocoo()
WT = sparse.csr_matrix((idf[coo.col] * coo.data * (k1 + 1) / (coo.data + k1 * (1 - b + b * lengths[coo.row] / lengths.mean())), (coo.row, coo.col)), shape=X.shape).T.tocsr()
del X, coo
print(f"index {label} : {n} fonctions, {WT.shape[0]} mots ; {(time.time() - start) / 60:.1f} min", flush=True)
benches = {
    "humaneval": [
        (r["task_id"], r["entry_point"], r["prompt"].rstrip(), r["test"] + f"\ncheck({r['entry_point']})\n")
        for r in map(json.loads, open(os.path.join(ROOT, "dataset/bancs/humanevalplus.jsonl"), encoding="utf-8"))
    ],
    "mbpp": [
        (str(it["task_id"]), re.findall(r"def (\w+)\(", it["prompt"])[-1], it["head"] + it["prompt"].rstrip(), it["test"])
        for half in "AB"
        for it in practice(half)
    ],
}
for bench, problems in benches.items():
    records = {str(r["id"]): r for r in map(json.loads, open(os.path.join(ROOT, "out", "evals", f"verifier_{bench}.jsonl"), encoding="utf-8"))}
    wanted = [arity_of(prompt + "\n    pass\n", entry) for _, entry, prompt, _ in problems]
    Q = (vec.transform([entry + " " + prompt for _, entry, prompt, _ in problems]) > 0).astype(np.float32).tocsr()
    top = []
    for lo in range(0, len(problems), 32):
        scores = (Q[lo : lo + 32] @ WT).toarray()
        for row, a in zip(scores, wanted[lo : lo + 32]):
            row[arities != a] = -np.inf
            best = np.argpartition(-row, K)[:K]
            top.append([int(j) for j in best[np.argsort(-row[best])] if np.isfinite(row[j])])
    wrap = lambda i, j: problems[i][2] + "\n    pass\n\n" + sources[j] + f"\n{problems[i][1]} = {names[j]}\n"
    pairs = [(i, rank) for i in range(len(problems)) for rank in range(len(top[i]))]
    hidden = dict(zip(pairs, run_all([wrap(i, top[i][rank]) + "\n\n" + problems[i][3] for i, rank in pairs], 20)))
    jobs = [(i, rank) for i, rank in pairs if records[problems[i][0]]["checks"]]
    shown = run_all([wrap(i, top[i][rank]) + EQ + "\n".join(records[problems[i][0]]["checks"]) + "\n" for i, rank in jobs], 2)
    passing = {}  # problème → rangs des fonctions de l'index qui passent les exemples
    for (i, rank), ok in zip(jobs, shown):
        if ok:
            passing.setdefault(i, []).append(rank)
    solved = lambda r: sum(any(hidden[i, rank] for rank in range(min(r, len(top[i])))) for i in range(len(problems)))
    scores = {"fiche 45": 0, "recherche seule": 0, "expert d'abord": 0, "corpus d'abord": 0}
    false_positive = gained = lost = 0
    for i, (pid, *_) in enumerate(problems):
        r = records[pid]
        expert_ok, greedy, fiche45 = any(r["examples_ok"]), r["passed"][0], r["passed"][r["choice"]]
        found = passing.get(i, [])
        corpus = hidden[i, found[0]] if found else None
        false_positive += bool(found) and not corpus
        scores["fiche 45"] += fiche45
        scores["recherche seule"] += corpus if found else hidden.get((i, 0), False)
        first = fiche45 if expert_ok else corpus if found else greedy
        scores["expert d'abord"] += first
        scores["corpus d'abord"] += corpus if found else fiche45
        gained, lost = gained + (first and not fiche45), lost + (fiche45 and not first)
    count = len(problems)
    expert_any = [any(records[pid]["passed"]) for pid, *_ in problems]
    ceiling = sum(e or any(hidden[i, rank] for rank in passing.get(i, [])) for i, e in enumerate(expert_any))
    union = sum(e or any(hidden[i, rank] for rank in range(len(top[i]))) for i, e in enumerate(expert_any))
    print(
        f"{bench} ({label}, {n} fonctions) : {count} problèmes. Plafond de la recherche (une des plus proches passe les tests cachés, plus haut = mieux) : "
        + " ; ".join(f"{r} → {solved(r)} ({100 * solved(r) / count:.1f} %)" for r in (1, 3, 5, K))
        + f" ; réuni aux 11 candidats de l'expert {union}/{count}.\n  Systèmes sans oracle (plus haut = mieux) : "
        + " ; ".join(f"{name} {100 * v / count:.1f} % ({v}/{count})" for name, v in scores.items())
        + f" ; expert d'abord face à la fiche 45 : {gained} gagnés, {lost} perdus ; une fonction passe les exemples pour {len(passing)} problèmes, la première est fausse pour {false_positive} ; "
        f"plafond avec ce juge {ceiling}/{count} ; {(time.time() - start) / 60:.0f} min",
        flush=True,
    )
    result = {"problems": count, "k": K, "index_functions": n, **{f"solved_top{r}": solved(r) for r in (1, 3, 5, K)}, "union_with_expert": union, "passing_examples": len(passing), "false_positives": false_positive,
              "ceiling_with_judge": ceiling, "gained": gained, "lost": lost, **{name.replace(" ", "_").replace("'", "_"): v for name, v in scores.items()}}  # fmt: skip
    with open(os.path.join(ROOT, "out", "evals", f"recherche_{label}_{bench}.json"), "w", encoding="utf-8") as f:
        json.dump({**result, "top": {problems[i][0]: [{"function": names[j], "right": hidden[i, rank], "examples": rank in passing.get(i, [])} for rank, j in enumerate(top[i])] for i in range(count)}}, f, ensure_ascii=False)
    tags = {"git_commit": git_commit(), "fichiers": f"out/evals/recherche_{label}_{bench}.json, out/evals/verifier_{bench}.jsonl", "index": path, "methode": "BM25 nom+docstring+corps, même nombre de paramètres ; juge = exemples de l'énoncé"}
    mlflow = evolution.tracker("minimind-evolution", f"recherche_{label}_{bench}", {"bench": bench, "k": K, "k1": k1, "b": b, "index": label}, tags)
    evolution.track(mlflow, "log_metrics", result)
    evolution.track(mlflow, "end_run")
