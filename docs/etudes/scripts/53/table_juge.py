"""Table du juge pour un banc : pour chaque problème, les candidats qui passent les exemples de l'énoncé (tirages de
l'expert, textes identiques réunis, puis fonctions de l'index parmi les K plus proches, même nombre de paramètres),
leur note aux tests cachés, et leurs sorties sur des entrées de sonde tirées des exemples. Tout ce qu'un juge peut
regarder y est, sauf la colonne « right », qui ne sert qu'à noter : les règles de choix se comparent ensuite sans
relancer le bac à sable (juges.py).

Sondes : les 20 premières sont celles du juge de la fiche 52 (un argument d'un exemple transformé) ; les 20 suivantes
transforment une seconde fois (un argument d'une sonde) ; leur nombre est noté « old ». Puis, avec --riches, 60 au
plus tirées des constantes écrites dans le code des candidats (les 12 plus fréquentes, un entier c donnant aussi c - 1
et c + 1) : un argument d'un exemple remplacé par la constante, ou la constante insérée dans une chaîne ou ajoutée à
une liste. Les candidats qui traitent un cas particulier y écrivent sa valeur : ces sondes les départagent.

Avec --fuzz (qui implique --riches ; leur fin est notée « rich »), 100 sondes au plus de plus, test différentiel :
chaque argument d'un exemple remplacé par des valeurs types de son genre (entiers, flottants, chaînes, listes de
nombres ou de chaînes, booléens), constantes du code comprises.

Usage : python -I table_juge.py corpus|humaneval|mbpp index.jsonl [K] [--riches] [--fuzz]
        → out/evals/table_juge_<banc>.json (_riches avec --riches, _fuzz avec --fuzz)"""
import ast
import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

ROOT = "/data/projets/perso/minimind"
sys.path.insert(0, ROOT)
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

from trainer.bac_a_sable import run_outputs, run_programs
from trainer.reecriture import practice
from trainer.verifier import EQ

FUZZ = "--fuzz" in sys.argv
RICH = "--riches" in sys.argv or FUZZ
argv = [a for a in sys.argv if a not in ("--riches", "--fuzz")]
bench, path = argv[1], argv[2]
K = int(argv[3]) if len(argv) > 3 else 10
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
        _out.append(_json.dumps(_norm(ENTRY(*_copy.deepcopy(_args)))))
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
    """Transformations fixes d'une valeur d'exemple (celles du juge de la fiche 52)."""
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


def probes(checks, entry, cap=20, deep=20):
    """Entrées de sonde tirées des appels des exemples de l'énoncé, sans les exemples eux-mêmes : `cap` au plus à une
    transformation (les sondes de la fiche 52, dans le même ordre), puis `deep` au plus à deux transformations."""
    calls = []
    for check in checks:
        try:
            found = [n for n in ast.walk(ast.parse(check)) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == entry and not n.keywords]
            if found:
                calls.append([ast.literal_eval(ast.unparse(a)) for a in found[0].args])
        except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
            continue
    seen = {repr(c) for c in calls}

    def around(base):
        out = []
        for args in base:
            for i, value in enumerate(args):
                for w in variants(value):
                    probe = [*args[:i], w, *args[i + 1 :]]
                    if repr(probe) not in seen:
                        seen.add(repr(probe))
                        out.append(probe)
        return out

    first = around(calls)[:cap]
    return first + around(first)[:deep], calls, seen


def constants(programs, top=12):
    """Les constantes écrites dans le code des candidats (ni docstring, ni texte trop long), les plus fréquentes
    d'abord (nombre de candidats qui l'écrivent, puis ordre d'écriture) ; un entier c donne aussi c - 1 et c + 1."""
    count = {}
    for program in programs:
        try:
            tree = ast.parse(program)
        except SyntaxError:
            continue
        docs = {id(f.body[0].value) for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.body and isinstance(f.body[0], ast.Expr) and isinstance(f.body[0].value, ast.Constant)}
        mine = {}
        for node in ast.walk(tree):
            v = getattr(node, "value", None) if isinstance(node, ast.Constant) else None
            if id(node) in docs or isinstance(v, bool) or not isinstance(v, (int, float, str)):
                continue
            if isinstance(v, str) and len(v) > 20 or not isinstance(v, str) and abs(v) > 10**6:
                continue
            mine.setdefault(repr(v), v)
        for key, v in mine.items():
            count.setdefault(key, [0, len(count), v])[0] += 1
    out = []
    for _, _, v in sorted(count.values(), key=lambda c: (-c[0], c[1]))[:top]:
        out += [v - 1, v, v + 1] if isinstance(v, int) else [v]
    return list({repr(v): v for v in out}.values())


def with_constant(v, k):
    """Valeurs tirées d'une valeur d'exemple v et d'une constante k du même genre."""
    number = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)  # noqa: E731
    if number(v) and number(k):
        return [k]
    if isinstance(v, str) and isinstance(k, str):
        half = len(v) // 2
        return [k, k + v, v + k, v[:half] + k + v[half:]]
    if isinstance(v, (list, tuple)) and (not v or type(k) is type(v[0])):
        return [type(v)([*v, k]), type(v)([k, *v[1:]])]
    return []


def rich(calls, seen, consts, cap=60):
    """Sondes tirées des constantes : un argument d'un exemple remplacé ou complété par chaque constante."""
    out = []
    for k in consts:
        for args in calls:
            for i, value in enumerate(args):
                for w in with_constant(value, k):
                    probe = [*args[:i], w, *args[i + 1 :]]
                    if repr(probe) not in seen:
                        seen.add(repr(probe))
                        out.append(probe)
    return out[:cap]


TYPICAL = {
    int: [-3, -1, 0, 1, 2, 3, 5, 7, 10, 12, 100, 1000],
    float: [0.0, 0.5, 1.0, -1.5, 2.5, 3.14, 100.0],
    str: ["", " ", "a", "A", "aa", "ab", "ba", "a b", "abc def", "Hello World", "1", "123", "a1", "-", ",", ".", "!", "x" * 30],
    bool: [True, False],
}
NUMBERS = [[], [0], [1], [1, 2], [2, 1], [1, 1], [3, 1, 2], [-1, 0, 1], [5, 4, 3, 2, 1], [0, 0, 0], [10, 20, 30]]
TEXTS = [[], [""], ["a"], ["a", "b"], ["b", "a"], ["a", "a"], ["abc", "de"], ["x", "y", "z"]]


def typical(v, consts):
    """Valeurs types du genre de v, constantes du code des candidats comprises."""
    kind = type(v)
    if kind in (int, float):
        return TYPICAL[kind] + [k for k in consts if type(k) is kind]
    if kind in (str, bool):
        return TYPICAL[kind] + [k for k in consts if type(k) is kind]
    if kind in (list, tuple):
        if v and all(isinstance(x, str) for x in v):
            return [kind(x) for x in TEXTS]
        if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
            return [kind(x) for x in NUMBERS]
    return []


def fuzz(calls, seen, consts, cap=100):
    """Test différentiel : chaque argument d'un exemple remplacé par les valeurs types de son genre."""
    per = [[[*args[:i], w, *args[i + 1 :]] for w in typical(value, consts)] for args in calls for i, value in enumerate(args)]
    out = []
    for n in range(max(map(len, per), default=0)):  # tour à tour, pour que chaque argument ait sa part
        for probes_of in per:
            if n < len(probes_of) and repr(probes_of[n]) not in seen:
                seen.add(repr(probes_of[n]))
                out.append(probes_of[n])
    return out[:cap]


def run_all(runner, programs, size=100, workers=4, **kw):
    chunks = [programs[i : i + size] for i in range(0, len(programs), size)]
    with ThreadPoolExecutor(workers) as pool:
        return [o for part in pool.map(lambda chunk: runner(chunk, **kw), chunks) for o in part]


start = time.time()
load = lambda name: {str(r["id"]): r for r in map(json.loads, open(os.path.join(ROOT, "out", "evals", name), encoding="utf-8"))}  # noqa: E731
records = load(f"verifier_{bench}_k100.jsonl")
if bench == "humaneval":
    problems = [(r["task_id"], r["entry_point"], r["prompt"].rstrip(), r["test"] + f"\ncheck({r['entry_point']})\n") for r in map(json.loads, open(os.path.join(ROOT, "dataset/bancs/humanevalplus.jsonl"), encoding="utf-8"))]
elif bench == "mbpp":
    problems = [(str(it["task_id"]), re.findall(r"def (\w+)\(", it["prompt"])[-1], it["head"] + it["prompt"].rstrip(), it["test"]) for half in "AB" for it in practice(half)]
else:
    problems = [(r["task_id"], r["entry_point"], r["prompt"].rstrip(), r["test"]) for r in map(json.loads, open(os.path.join(ROOT, "dataset/bancs/corpus.jsonl"), encoding="utf-8"))]
# réponse gloutonne : notée sans condition à la fiche 45 pour les bancs publics ; pour le banc maison, tout problème a des
# exemples, repris dans ses tests cachés : une réponse gloutonne qui les rate est fausse
greedy = {pid: r["passed"][0] for pid, r in (load(f"verifier_{bench}.jsonl") if bench != "corpus" else records).items()}
names, sources, arities, bodies = [], [], [], {}
for f in map(json.loads, open(path, encoding="utf-8")):
    source = f.get("source") or f["head"] + "\n" + "\n".join(f["body"]) + "\n"
    names.append(f["name"]), sources.append(source), arities.append(f["arity"] if "arity" in f else arity_of(source, f["name"]))
    bodies.setdefault("\n".join(f.get("body", [])) + "\n", []).append(len(names) - 1)
# banc maison : une fonction de l'index au corps identique à la solution de référence n'est jamais proposée
canon = {r["task_id"]: r["canonical_solution"] for r in map(json.loads, open(os.path.join(ROOT, "dataset/bancs/corpus.jsonl"), encoding="utf-8"))} if bench == "corpus" else {}
arities, named = np.array([-1 if a is None else a for a in arities]), np.array(names)
vec = CountVectorizer(analyzer=words)
X = vec.fit_transform(" ".join([name] * 3) + " " + src for name, src in zip(names, sources)).astype(np.float32).tocsr()
n, lengths = X.shape[0], np.asarray(X.sum(1)).ravel()
df = np.asarray((X > 0).sum(0)).ravel()
idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
k1, b = 1.5, 0.75
coo = X.tocoo()
WT = sparse.csr_matrix((idf[coo.col] * coo.data * (k1 + 1) / (coo.data + k1 * (1 - b + b * lengths[coo.row] / lengths.mean())), (coo.row, coo.col)), shape=X.shape).T.tocsr()
wanted = [arity_of(prompt + "\n    pass\n", entry) for _, entry, prompt, _ in problems]
Q = (vec.transform([entry + " " + prompt for _, entry, prompt, _ in problems]) > 0).astype(np.float32).tocsr()
top = []
for lo in range(0, len(problems), 32):
    scores = (Q[lo : lo + 32] @ WT).toarray()
    for row, a, (pid, entry, *_) in zip(scores, wanted[lo : lo + 32], problems[lo : lo + 32]):
        row[(arities != a) | (named == entry)] = -np.inf  # une fonction du nom demandé n'est jamais proposée
        row[bodies.get(canon.get(pid), [])] = -np.inf
        best = np.argpartition(-row, K)[:K]
        top.append([int(j) for j in best[np.argsort(-row[best])] if np.isfinite(row[j])])
wrap = lambda i, j: problems[i][2] + "\n    pass\n\n" + sources[j] + f"\n{problems[i][1]} = {names[j]}\n"  # noqa: E731
pairs = [(i, j) for i in range(len(problems)) for j in top[i] if records[problems[i][0]]["checks"]]
shown = run_all(run_programs, [wrap(i, j) + EQ + "\n".join(records[problems[i][0]]["checks"]) + "\n" for i, j in pairs], timeout=2)
passing = [pair for pair, ok in zip(pairs, shown) if ok]
hidden = dict(zip(passing, run_all(run_programs, [wrap(i, j) + "\n\n" + problems[i][3] for i, j in passing], timeout=20)))
print(f"{bench} : index de {n} fonctions ; {len(passing)} fonctions de l'index passent les exemples, {sum(hidden.values())} sont justes ; {(time.time() - start) / 60:.0f} min", flush=True)
table, jobs = [], []
for i, (pid, entry, prompt, _) in enumerate(problems):
    r = records[pid]
    drawn = [(prompt + body + "\n", bool(ok)) for body, good, ok in zip(r["candidates"], r["examples_ok"], r["passed"]) if good]
    count = Counter(program for program, _ in drawn)
    mine = [{"source": "expert", "count": count[program], "right": ok, "program": program} for program, ok in dict(drawn).items()]
    mine += [{"source": "index", "count": 1, "right": bool(hidden[i, j]), "program": wrap(i, j), "name": names[j]} for j in top[i] if (i, j) in hidden]
    inputs, calls, seen = probes(r["checks"], entry)
    old = len(inputs)
    if RICH:
        consts = constants([cand["program"] for cand in mine])
        inputs += rich(calls, seen, consts)
    end = len(inputs)
    if FUZZ:
        inputs += fuzz(calls, seen, consts)
    table.append({"id": pid, "checks": len(r["checks"]), "greedy": bool(greedy[pid]), "probes": [repr(p) for p in inputs], "old": old, "rich": end, "candidates": mine})
    if len(mine) > 1 and inputs:
        jobs += [(i, c, cand["program"] + f"\nPROBES = {inputs!r}\nENTRY = {entry}\n" + PROBE) for c, cand in enumerate(mine)]
outs = run_all(run_outputs, [program for _, _, program in jobs], timeout=30, limit=40000)
for (i, c, _), o in zip(jobs, outs):
    try:
        table[i]["candidates"][c]["outputs"] = json.loads(o) if o else None
    except json.JSONDecodeError:
        table[i]["candidates"][c]["outputs"] = None
for row in table:
    for cand in row["candidates"]:
        cand.pop("program")
        cand.setdefault("outputs", None)
with open(os.path.join(ROOT, "out", "evals", f"table_juge_{bench}{'_fuzz' if FUZZ else '_riches' if RICH else ''}.json"), "w", encoding="utf-8") as f:
    json.dump({"bench": bench, "index": path, "index_functions": n, "k": K, "rich": RICH, "fuzz": FUZZ, "problems": table}, f, ensure_ascii=False)
with_any = sum(any(c["right"] for c in row["candidates"]) or (not row["candidates"] and row["greedy"]) for row in table)
print(f"{bench} : {len(table)} problèmes ; un candidat passe les exemples pour {sum(bool(row['candidates']) for row in table)} ; plafond {with_any} ; "
      f"vote possible pour {len({i for i, _, _ in jobs})} ; {(time.time() - start) / 60:.0f} min", flush=True)
