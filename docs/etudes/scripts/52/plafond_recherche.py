"""Plafond de la recherche dans le corpus, sans modèle ni carte : pour chaque problème de HumanEval+ et de MBPP+, les
K fonctions d'auteur du corpus (dataset/code/voir/fonctions.jsonl) les plus proches de l'énoncé (BM25 sur nom,
docstring et corps), rebaptisées au nom demandé, passent-elles telles quelles les tests cachés ? Les tests cachés ne
servent qu'à noter. Usage : python plafond_recherche.py [K]"""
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
docs = [" ".join([f["name"]] * 3) + " " + src for f, src in zip(functions, sources)]
vec = CountVectorizer(analyzer=words)
X = vec.fit_transform(docs).astype(np.float32).tocsr()
n, lengths = X.shape[0], np.asarray(X.sum(1)).ravel()
df = np.asarray((X > 0).sum(0)).ravel()
idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
k1, b = 1.5, 0.75
coo = X.tocoo()
weights = idf[coo.col] * coo.data * (k1 + 1) / (coo.data + k1 * (1 - b + b * lengths[coo.row] / lengths.mean()))
W = sparse.csr_matrix((weights, (coo.row, coo.col)), shape=X.shape)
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
print(f"corpus : {n} fonctions d'auteur, {X.shape[1]} mots ; index {time.time() - start:.0f} s", flush=True)
for bench, problems in benches.items():
    Q = (vec.transform([entry + " " + prompt for _, entry, prompt, _ in problems]) > 0).astype(np.float32)
    scores = (Q @ W.T).toarray()
    top = np.argsort(-scores, axis=1)[:, :K]
    programs = [
        prompt + "\n    pass\n\n" + sources[j] + f"\n{entry} = {functions[j]['name']}\n\n" + tests
        for (_, entry, prompt, tests), row in zip(problems, top)
        for j in row
    ]
    oks = run_all(programs, 20)
    hits = []  # (problème, rang, fonction)
    for i, (pid, entry, _, _) in enumerate(problems):
        for rank, j in enumerate(top[i]):
            if oks[i * K + rank]:
                hits.append({"id": pid, "entry": entry, "rank": rank + 1, "function": functions[j]["name"], "same_name": functions[j]["name"] == entry, "source": sources[j]})
    solved = lambda r: len({h["id"] for h in hits if h["rank"] <= r})
    same = sum(functions[top[i][0]]["name"] == entry for i, (_, entry, _, _) in enumerate(problems))
    result = {"problems": len(problems), "corpus_functions": n, "k": K, **{f"solved_top{r}": solved(r) for r in (1, 3, 5, K)}, "top1_same_name": same}
    print(
        f"{bench} : {len(problems)} problèmes ; une fonction du corpus passe telle quelle les tests cachés (plus haut = mieux) : "
        + " ; ".join(f"parmi les {r} plus proches {solved(r)} ({100 * solved(r) / len(problems):.1f} %)" for r in (1, 3, 5, K))
        + f" ; la plus proche porte le nom demandé pour {same} problèmes ; {(time.time() - start) / 60:.0f} min",
        flush=True,
    )
    for h in hits[:6]:
        print(f"  {h['id']} ({h['entry']}) ← rang {h['rank']} : {h['function']}\n" + "\n".join("      " + line for line in h["source"].split("\n")[:14]), flush=True)
    with open(os.path.join(ROOT, "out", "evals", f"plafond_recherche_{bench}.json"), "w", encoding="utf-8") as f:
        json.dump({**result, "hits": hits}, f, ensure_ascii=False)
    tags = {"git_commit": git_commit(), "fichiers": f"out/evals/plafond_recherche_{bench}.json, dataset/code/voir/fonctions.jsonl", "methode": "BM25 nom+docstring+corps, fonction rebaptisée, tests cachés"}
    mlflow = evolution.tracker("minimind-evolution", f"plafond_recherche_{bench}", {"bench": bench, "k": K, "k1": k1, "b": b}, tags)
    evolution.track(mlflow, "log_metrics", result)
    evolution.track(mlflow, "end_run")
