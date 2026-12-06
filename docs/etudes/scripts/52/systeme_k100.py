"""Système complet sans entraînement, avec 100 tirages de l'expert par problème et les K fonctions de l'index les plus
proches. Lit out/evals/verifier_<banc>_k100.jsonl (réponse gloutonne + 100 tirages ; tests cachés lancés pour les seuls
candidats qui passent les exemples de l'énoncé), out/evals/verifier_<banc>.jsonl (fiche 45 : note de la réponse
gloutonne) et out/evals/recherche_<nom>_<banc>.json (fonctions de l'index et leurs notes). Règles, les mêmes que pour
11 candidats (recherche_v2.py, juge_accord.py), fixées avant la mesure :
  expert seul      premier candidat de l'expert qui passe les exemples de l'énoncé, sinon sa réponse gloutonne
  expert d'abord   candidat de l'expert qui passe, sinon fonction de l'index qui passe, sinon gloutonne
  corpus d'abord   fonction de l'index qui passe, sinon candidat de l'expert qui passe, sinon gloutonne
  accord           parmi les candidats qui passent (expert puis index, textes identiques comptés une fois), le
                   comportement le plus partagé sur les sondes ; à égalité le plus tôt ; dans le groupe, le premier
  accord pondéré   le même vote, chaque tirage comptant pour un (un texte tiré 30 fois pèse 30) : variante annoncée
                   avant la mesure, c'est le vote habituel quand les candidats sont des tirages
Les tests cachés ne servent qu'à noter le candidat retenu. Usage : python systeme_k100.py index.jsonl nom [K] [suffixe] [bancs] [tirages]"""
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

from trainer import evolution
from trainer.bac_a_sable import run_outputs
from trainer.provenance import git_commit
from trainer.reecriture import practice

path, label = sys.argv[1], sys.argv[2]
K = int(sys.argv[3]) if len(sys.argv) > 3 else 10
SUFFIX = sys.argv[4] if len(sys.argv) > 4 else "_k100"  # "" : essai à blanc sur les 11 candidats de la fiche 45, rien d'enregistré
ONLY = sys.argv[5].split(",") if len(sys.argv) > 5 else ["humaneval", "mbpp"]
CAP = int(sys.argv[6]) if len(sys.argv) > 6 else 100  # tirages utilisés : les CAP premiers du fichier
DRY = os.environ.get("SEC") == "1"  # relecture pour analyse : détails par problème dans /tmp, rien d'enregistré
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
    """Transformations fixes d'une valeur d'exemple (les mêmes qu'à juge_accord.py)."""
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
        try:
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
load = lambda name: {str(r["id"]): r for r in map(json.loads, open(os.path.join(ROOT, "out", "evals", name), encoding="utf-8"))}  # noqa: E731
for bench, problems in benches.items():
    if bench not in ONLY:
        continue
    records, old = load(f"verifier_{bench}{SUFFIX}.jsonl"), load(f"verifier_{bench}.jsonl")
    for r in records.values():
        for key in ("candidates", "examples_ok", "passed"):
            r[key] = r[key][: CAP + 1]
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
    jobs, pool = [], {}  # pool : problème → (candidats de l'expert qui passent, fonctions de l'index qui passent, sondes)
    for i, (pid, entry, head, prompt) in enumerate(problems):
        r, found = records[pid], measured[pid]
        assert r["candidates"][0] == old[pid]["candidates"][0], f"réponse gloutonne différente pour {pid}"
        assert [names[j] for j in top[i]] == [m["function"] for m in found], f"index relu différemment pour {pid}"
        drawn = [(head + prompt + body + "\n", ok) for body, shown, ok in zip(r["candidates"], r["examples_ok"], r["passed"]) if shown]
        weight = Counter(program for program, _ in drawn)
        expert = list(dict(drawn).items())  # textes identiques une fois, dans l'ordre des tirages
        index = [(head + prompt + "\n    pass\n\n" + sources[j] + f"\n{entry} = {names[j]}\n", m["right"]) for j, m in zip(top[i], found) if m["examples"]]
        index = [c for c in dict(index).items() if c[0] not in weight]
        mine = expert + index
        inputs = probes(r["checks"], entry)
        pool[i] = (expert, index, [weight.get(program, 1) for program, _ in mine], inputs)
        if len(mine) > 1 and inputs:
            jobs += [(i, c, program + f"\nPROBES = {inputs!r}\nENTRY = {entry}\n" + PROBE) for c, (program, _) in enumerate(mine)]
    outs = dict(zip([(i, c) for i, c, _ in jobs], run_all([program for _, _, program in jobs])))
    scores = {"expert seul": 0, "expert d'abord": 0, "corpus d'abord": 0, "accord": 0, "accord pondéré": 0}
    voted = changed = gained = lost = wgained = wlost = false_positive = right_draws = passing_draws = 0
    ceiling = ceiling_expert = 0
    details = {}
    for i, (pid, *_) in enumerate(problems):
        r = records[pid]
        expert, index, weights, inputs = pool[i]
        mine = expert + index
        greedy = old[pid]["passed"][0]  # note de la réponse gloutonne, mesurée à la fiche 45 sans condition
        alone = expert[0][1] if expert else greedy
        first = mine[0][1] if mine else greedy
        corpus = index[0][1] if index else alone
        plain = weighted = first
        details[pid] = {"expert": len(expert), "index": len(index), "probes": len(inputs), "first": bool(first), "any": any(ok for _, ok in mine), "clusters": []}
        if len(mine) > 1 and inputs:
            groups = {}
            for c in range(len(mine)):
                groups.setdefault(outs.get((i, c)) or f"échec {c}", []).append(c)
            best = max(groups.values(), key=lambda g: (len(g), -g[0]))
            heavy = max(groups.values(), key=lambda g: (sum(weights[c] for c in g), -g[0]))
            plain, weighted, voted = mine[best[0]][1], mine[heavy[0]][1], voted + 1
            changed += best[0] != 0
            details[pid]["clusters"] = sorted(([len(g), sum(weights[c] for c in g), g[0], bool(mine[g[0]][1]), sum(c >= len(expert) for c in g)] for g in groups.values()), reverse=True)
        for name, value in (("expert seul", alone), ("expert d'abord", first), ("corpus d'abord", corpus), ("accord", plain), ("accord pondéré", weighted)):
            scores[name] += value
        gained, lost = gained + (plain and not first), lost + (first and not plain)
        wgained, wlost = wgained + (weighted and not first), wlost + (first and not weighted)
        false_positive += bool(expert) and not alone
        ceiling_expert += any(ok for _, ok in expert) or (not expert and greedy)
        ceiling += any(ok for _, ok in mine) or (not mine and greedy)
        right_draws += sum(ok and shown for ok, shown in zip(r["passed"][1:], r["examples_ok"][1:]))
        passing_draws += sum(r["examples_ok"][1:])
    count, draws = len(problems), sum(len(r["candidates"]) - 1 for r in records.values())
    print(
        f"{bench} ({label}, {n} fonctions, {draws // count} tirages) : {count} problèmes ; tirages qui passent les exemples {passing_draws}/{draws}, dont justes aux tests cachés {right_draws} ({100 * right_draws / draws:.2f} % des tirages). "
        f"Réussite aux tests cachés (plus haut = mieux) : " + " ; ".join(f"{name} {100 * v / count:.1f} % ({v}/{count})" for name, v in scores.items())
        + f". Plafond avec les exemples pour seul filtre : expert {ceiling_expert}/{count}, expert + index {ceiling}/{count} ; premier candidat de l'expert qui passe mais faux : {false_positive} ; "
        f"vote possible pour {voted}, choix changé pour {changed} ; accord face à expert d'abord : {gained} gagnés, {lost} perdus ; accord pondéré : {wgained} gagnés, {wlost} perdus ; {(time.time() - start) / 60:.0f} min",
        flush=True,
    )
    if DRY:
        json.dump(details, open(f"/tmp/minimind_outils/details_k{CAP}_{label}_{bench}.json", "w"))
    if SUFFIX != "_k100" or DRY:
        continue
    result = {"problems": count, "k": K, "draws": draws, "passing_draws": passing_draws, "right_draws": right_draws, "ceiling_expert": ceiling_expert, "ceiling": ceiling, "false_positives": false_positive,
              "voted": voted, "changed": changed, "gained": gained, "lost": lost, "weighted_gained": wgained, "weighted_lost": wlost,
              **{name.replace(" ", "_").replace("'", "_").replace("é", "e"): v for name, v in scores.items()}}  # fmt: skip
    with open(os.path.join(ROOT, "out", "evals", f"systeme_k{CAP}_{label}_{bench}.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
    tags = {"git_commit": git_commit(), "fichiers": f"out/evals/systeme_k{CAP}_{label}_{bench}.json, out/evals/verifier_{bench}_k100.jsonl, out/evals/recherche_{label}_{bench}.json",
            "methode": f"{CAP} premiers tirages de l'expert + K fonctions de l'index ; juge = exemples de l'énoncé puis vote par comportement"}  # fmt: skip
    mlflow = evolution.tracker("minimind-evolution", f"systeme_k{CAP}_{label}_{bench}", {"bench": bench, "k": K, "index": label, "draws": CAP, "probes": 20}, tags)
    evolution.track(mlflow, "log_metrics", result)
    evolution.track(mlflow, "end_run")
