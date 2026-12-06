"""Système sans oracle, sans entraînement : candidats = les 11 réponses de l'expert (fiche 45, out/evals/verifier_<banc>.jsonl)
et les K fonctions du corpus les plus proches de l'énoncé (BM25, dataset/code/voir/fonctions.jsonl), rebaptisées ; juge =
les exemples de l'énoncé (Python). Les tests cachés ne servent qu'à noter le candidat retenu.
  fiche 45          premier candidat de l'expert qui passe ses exemples, sinon sa réponse gloutonne
  recherche seule   première fonction du corpus qui passe les exemples, sinon la plus proche
  expert d'abord    candidat de l'expert qui passe, sinon fonction du corpus qui passe, sinon réponse gloutonne
  corpus d'abord    fonction du corpus qui passe, sinon candidat de l'expert qui passe, sinon réponse gloutonne
Usage : python systeme_recherche.py [K]"""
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

K = int(sys.argv[1]) if len(sys.argv) > 1 else 10


def words(text):
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return [w for w in re.split(r"[^a-z0-9]+", text.lower()) if w]


def run_all(programs, timeout, size=100, workers=2):
    chunks = [programs[i : i + size] for i in range(0, len(programs), size)]
    with ThreadPoolExecutor(workers) as pool:
        return [ok for part in pool.map(lambda chunk: run_programs(chunk, timeout), chunks) for ok in part]


start = time.time()
functions = [json.loads(line) for line in open(os.path.join(ROOT, "dataset/code/voir/fonctions.jsonl"), encoding="utf-8")]
sources = [f["head"] + "\n" + "\n".join(f["body"]) + "\n" for f in functions]
vec = CountVectorizer(analyzer=words)
X = vec.fit_transform([" ".join([f["name"]] * 3) + " " + src for f, src in zip(functions, sources)]).astype(np.float32).tocsr()
n, lengths = X.shape[0], np.asarray(X.sum(1)).ravel()
df = np.asarray((X > 0).sum(0)).ravel()
idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
k1, b = 1.5, 0.75
coo = X.tocoo()
W = sparse.csr_matrix((idf[coo.col] * coo.data * (k1 + 1) / (coo.data + k1 * (1 - b + b * lengths[coo.row] / lengths.mean())), (coo.row, coo.col)), shape=X.shape)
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
    Q = (vec.transform([entry + " " + prompt for _, entry, prompt, _ in problems]) > 0).astype(np.float32)
    top = np.argsort(-(Q @ W.T).toarray(), axis=1)[:, :K]
    wrap = lambda i, j: problems[i][2] + "\n    pass\n\n" + sources[j] + f"\n{problems[i][1]} = {functions[j]['name']}\n"
    # 1. les fonctions du corpus sur les exemples de l'énoncé
    jobs = [(i, rank) for i, (pid, *_) in enumerate(problems) if records[pid]["checks"] for rank in range(K)]
    shown = run_all([wrap(i, top[i][rank]) + EQ + "\n".join(records[problems[i][0]]["checks"]) + "\n" for i, rank in jobs], 2)
    passing = {}  # problème → rangs des fonctions du corpus qui passent les exemples
    for (i, rank), ok in zip(jobs, shown):
        if ok:
            passing.setdefault(i, []).append(rank)
    # 2. tests cachés : la plus proche de chaque problème, et toutes celles qui passent les exemples
    need = sorted({(i, 0) for i in range(len(problems))} | {(i, rank) for i, ranks in passing.items() for rank in ranks})
    hidden = dict(zip(need, run_all([wrap(i, top[i][rank]) + "\n\n" + problems[i][3] for i, rank in need], 20)))
    scores = {"fiche 45": 0, "recherche seule": 0, "expert d'abord": 0, "corpus d'abord": 0}
    false_positive = from_corpus = 0
    for i, (pid, *_) in enumerate(problems):
        r = records[pid]
        expert_ok, greedy = any(r["examples_ok"]), r["passed"][0]
        fiche45 = r["passed"][r["choice"]]
        found = passing.get(i, [])
        corpus = hidden[i, found[0]] if found else None
        false_positive += bool(found) and not corpus
        scores["fiche 45"] += fiche45
        scores["recherche seule"] += corpus if found else hidden[i, 0]
        scores["expert d'abord"] += fiche45 if expert_ok else corpus if found else greedy
        scores["corpus d'abord"] += corpus if found else fiche45
        from_corpus += bool(found)
    count = len(problems)
    ceiling = sum(any(records[pid]["passed"]) or any(hidden[i, rank] for rank in passing.get(i, [])) for i, (pid, *_) in enumerate(problems))
    print(
        f"{bench} : {count} problèmes, {sum(bool(r['checks']) for r in records.values())} avec exemples ; une fonction du corpus passe les exemples pour {from_corpus} problèmes "
        f"(dont {false_positive} où la première échoue aux tests cachés). Réussite aux tests cachés (plus haut = mieux) : "
        + " ; ".join(f"{name} {100 * v / count:.1f} % ({v}/{count})" for name, v in scores.items())
        + f" ; plafond (un candidat juste parmi ceux de l'expert et les fonctions qui passent les exemples) {ceiling}/{count} ; {(time.time() - start) / 60:.0f} min",
        flush=True,
    )
    result = {"problems": count, "k": K, "corpus_functions": n, "corpus_passing_examples": from_corpus, "corpus_false_positives": false_positive, "ceiling": ceiling, **{name.replace(" ", "_").replace("'", "_"): v for name, v in scores.items()}}
    with open(os.path.join(ROOT, "out", "evals", f"systeme_recherche_{bench}.json"), "w", encoding="utf-8") as f:
        json.dump({**result, "passing": {problems[i][0]: [{"rank": rank + 1, "function": functions[top[i][rank]]["name"], "right": hidden[i, rank]} for rank in ranks] for i, ranks in passing.items()}}, f, ensure_ascii=False)
    tags = {"git_commit": git_commit(), "fichiers": f"out/evals/systeme_recherche_{bench}.json, out/evals/verifier_{bench}.jsonl, dataset/code/voir/fonctions.jsonl", "methode": "candidats expert (fiche 45) + BM25 corpus, juge = exemples de l'énoncé"}
    mlflow = evolution.tracker("minimind-evolution", f"systeme_recherche_{bench}", {"bench": bench, "k": K, "k1": k1, "b": b}, tags)
    evolution.track(mlflow, "log_metrics", result)
    evolution.track(mlflow, "end_run")
