"""Juge par accord, sans tests cachés ni entraînement. Candidats d'un problème : les 11 réponses de l'expert (fiche 45)
puis les K fonctions de l'index les plus proches (mêmes règles que recherche_v2.py, dont il relit les mesures). Règle,
fixée avant la mesure :
  1. on garde les candidats qui passent les exemples de l'énoncé (aucun : réponse gloutonne de l'expert) ;
  2. on les lance sur des entrées de sonde, tirées des exemples de l'énoncé par des transformations fixes de leurs
     arguments (20 au plus par problème) ; le comportement d'un candidat est la suite de ses sorties ;
  3. on retient le comportement partagé par le plus grand nombre de candidats distincts (textes identiques comptés une
     fois) ; à égalité, celui du candidat le plus tôt dans l'ordre (expert, puis index) ; dans ce groupe, le premier.
Les tests cachés ne servent qu'à noter le candidat retenu. Usage : python juge_accord.py index.jsonl nom [K]"""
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
from trainer.bac_a_sable import run_outputs
from trainer.provenance import git_commit
from trainer.reecriture import practice

path, label = sys.argv[1], sys.argv[2]
K = int(sys.argv[3]) if len(sys.argv) > 3 else 10
PROBE = r'''
import copy as _copy, json as _json, signal as _signal
def _norm(x):
    if isinstance(x, float):
        return repr(round(x, 6))
    if isinstance(x, (list, tuple)):
        return [type(x).__name__] + [_norm(y) for y in x]
    if isinstance(x, dict):
        return ["dict"] + sorted(([_norm(k), _norm(v)] for k, v in x.items()), key=repr)
    if isinstance(x, (set, frozenset)):
        return ["set"] + sorted((_norm(y) for y in x), key=repr)
    return repr(x)
def _alarm(*_):
    raise TimeoutError
_signal.signal(_signal.SIGALRM, _alarm)
_out = []
for _args in PROBES:
    try:
        _signal.setitimer(_signal.ITIMER_REAL, 0.5)
        _out.append(_norm(ENTRY(*_copy.deepcopy(_args))))
    except BaseException as _e:
        _out.append("ERR:" + type(_e).__name__)
    finally:
        _signal.setitimer(_signal.ITIMER_REAL, 0)
print()
print(_json.dumps(_out))
'''


def words(text):
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return [w for w in re.split(r"[^a-z0-9]+", text.lower()) if w]


def arity_of(source, name):
    found = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name]
    return len(found[-1].args.args) if found else None


def variants(v):
    """Transformations fixes d'une valeur d'exemple."""
    if isinstance(v, bool):
        return [not v]
    if isinstance(v, int):
        return [v + 1, v - 1, v * 2, 0, -v]
    if isinstance(v, float):
        return [v + 1.0, v / 2, 0.0, -v]
    if isinstance(v, str):
        return [v[::-1], v + v, v[1:], v[:-1], "", v.upper(), v.lower()]
    if isinstance(v, (list, tuple)):
        kind = type(v)
        out = [kind(reversed(v)), v[1:], v[:-1], v + v, kind()]
        if v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
            out += [kind(x + 1 for x in v), kind(sorted(v))]
        if v:
            out += [kind([w, *v[1:]]) for w in variants(v[0])[:2]]
        return out
    if isinstance(v, dict):
        return [{}, dict(list(v.items())[:-1])]
    return []


def probes(checks, entry, cap=20):
    """Entrées de sonde tirées des appels des exemples de l'énoncé, sans les exemples eux-mêmes."""
    calls = []
    for check in checks:
        try:  # le premier appel de la fonction dans l'exemple, quelle que soit la forme de l'assert
            found = [n for n in ast.walk(ast.parse(check)) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == entry and not n.keywords]
            if found:
                calls.append([ast.literal_eval(ast.unparse(a)) for a in found[0].args])
        except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
            continue
    seen, out = {repr(c) for c in calls}, []
    for args in calls:
        for i, value in enumerate(args):
            for w in variants(value):
                probe = [*args[:i], w, *args[i + 1 :]]
                if repr(probe) not in seen:
                    seen.add(repr(probe))
                    out.append(probe)
    return out[:cap]


def run_all(programs, size=100, workers=4):
    chunks = [programs[i : i + size] for i in range(0, len(programs), size)]
    with ThreadPoolExecutor(workers) as pool:
        return [o for part in pool.map(lambda chunk: run_outputs(chunk, timeout=20, limit=20000), chunks) for o in part]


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
benches = {
    "humaneval": [
        (r["task_id"], r["entry_point"], "", r["prompt"].rstrip())
        for r in map(json.loads, open(os.path.join(ROOT, "dataset/bancs/humanevalplus.jsonl"), encoding="utf-8"))
    ],
    "mbpp": [(str(it["task_id"]), re.findall(r"def (\w+)\(", it["prompt"])[-1], it["head"], it["prompt"].rstrip()) for half in "AB" for it in practice(half)],
}
for bench, problems in benches.items():
    records = {str(r["id"]): r for r in map(json.loads, open(os.path.join(ROOT, "out", "evals", f"verifier_{bench}.jsonl"), encoding="utf-8"))}
    measured = json.load(open(os.path.join(ROOT, "out", "evals", f"recherche_{label}_{bench}.json"), encoding="utf-8"))["top"]
    wanted = [arity_of(head + prompt + "\n    pass\n", entry) for _, entry, head, prompt in problems]
    Q = (vec.transform([entry + " " + head + prompt for _, entry, head, prompt in problems]) > 0).astype(np.float32).tocsr()
    top = []
    for lo in range(0, len(problems), 32):
        scores = (Q[lo : lo + 32] @ WT).toarray()
        for row, a in zip(scores, wanted[lo : lo + 32]):
            row[arities != a] = -np.inf
            best = np.argpartition(-row, K)[:K]
            top.append([int(j) for j in best[np.argsort(-row[best])] if np.isfinite(row[j])])
    # candidats qui passent les exemples : (texte du programme sans les sondes, juste aux tests cachés ?)
    jobs, pool = [], {}  # pool : problème → [(programme, juste)] dans l'ordre expert puis index
    for i, (pid, entry, head, prompt) in enumerate(problems):
        r, found = records[pid], measured[pid]
        assert [names[j] for j in top[i]] == [m["function"] for m in found], f"index relu différemment pour {pid}"
        mine = [(head + prompt + body + "\n", ok) for body, shown, ok in zip(r["candidates"], r["examples_ok"], r["passed"]) if shown]
        mine += [(head + prompt + "\n    pass\n\n" + sources[j] + f"\n{entry} = {names[j]}\n", m["right"]) for j, m in zip(top[i], found) if m["examples"]]
        mine = list(dict(mine).items())  # textes identiques comptés une fois, dans l'ordre
        inputs = probes(r["checks"], entry)
        pool[i] = (mine, inputs)
        if len(mine) > 1 and inputs:
            jobs += [(i, c, program + f"\nPROBES = {inputs!r}\nENTRY = {entry}\n" + PROBE) for c, (program, _) in enumerate(mine)]
    outs = dict(zip([(i, c) for i, c, _ in jobs], run_all([program for _, _, program in jobs])))
    scores = {"fiche 45": 0, "expert d'abord": 0, "accord": 0}
    voted = changed = gained = lost = 0
    for i, (pid, *_) in enumerate(problems):
        r = records[pid]
        mine, inputs = pool[i]
        fiche45 = r["passed"][r["choice"]]
        first = mine[0][1] if mine else r["passed"][0]
        choice = first
        if len(mine) > 1 and inputs:
            groups = {}
            for c in range(len(mine)):
                groups.setdefault(outs.get((i, c)) or f"échec {c}", []).append(c)
            best = max(groups.values(), key=lambda g: (len(g), -g[0]))
            choice, voted = mine[best[0]][1], voted + 1
            changed += best[0] != 0
        scores["fiche 45"] += fiche45
        scores["expert d'abord"] += first
        scores["accord"] += choice
        gained, lost = gained + (choice and not first), lost + (first and not choice)
    count = len(problems)
    ceiling = sum(any(ok for _, ok in pool[i][0]) or (not pool[i][0] and records[pid]["passed"][0]) for i, (pid, *_) in enumerate(problems))
    print(
        f"{bench} ({label}) : {count} problèmes ; vote possible (2 candidats distincts au moins passent les exemples, sondes disponibles) pour {voted}, choix changé pour {changed}. "
        f"Réussite aux tests cachés (plus haut = mieux) : " + " ; ".join(f"{name} {100 * v / count:.1f} % ({v}/{count})" for name, v in scores.items())
        + f" ; accord face à expert d'abord : {gained} gagnés, {lost} perdus ; plafond avec les exemples pour seul filtre {ceiling}/{count} ; {(time.time() - start) / 60:.0f} min",
        flush=True,
    )
    result = {"problems": count, "k": K, "voted": voted, "changed": changed, "gained": gained, "lost": lost, "ceiling": ceiling, **{name.replace(" ", "_").replace("'", "_"): v for name, v in scores.items()}}
    with open(os.path.join(ROOT, "out", "evals", f"juge_accord_{label}_{bench}.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
    tags = {"git_commit": git_commit(), "fichiers": f"out/evals/juge_accord_{label}_{bench}.json, out/evals/recherche_{label}_{bench}.json, out/evals/verifier_{bench}.jsonl", "methode": "vote par comportement sur des sondes tirées des exemples de l'énoncé"}
    mlflow = evolution.tracker("minimind-evolution", f"juge_accord_{label}_{bench}", {"bench": bench, "k": K, "index": label, "probes": 20}, tags)
    evolution.track(mlflow, "log_metrics", result)
    evolution.track(mlflow, "end_run")
