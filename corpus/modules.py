"""
Marche « une fonction dans un vrai module » (étude 59) : des modules réels du corpus de code local, autonomes
(bibliothèque standard seulement), dont une fonction appelée par d'autres fonctions du module est retirée, puis récrite
avec tout le reste du fichier sous les yeux. Premier pas vers un logiciel complet : la pièce écrite doit tenir sa
place dans le code qui l'entoure.

Un problème : le module sans la fonction ni son bloc « __main__ », puis la fonction à écrire (signature, docstring
d'origine suivie de deux exemples façon doctest), mise en dernier ; ses appelants restent visibles à leur place.
Tests cachés, calculés par le code d'origine dans le bac à sable (aucun modèle n'écrit ni énoncé ni test) :
  - les appels de la fonction elle-même : entrées écrites par l'auteur, valeurs simples essayées, puis entrées
    voisines (corpus/banc_corpus.py : mutations par type), gardées quand elle rend deux fois la même valeur simple ;
  - des appels de ses appelants (tests d'intégration), gardés seulement si leur valeur change quand la fonction est
    cassée (remplacée par une fonction qui rend None).
Retenus : modules qui n'importent que la bibliothèque standard, numpy ou pandas (ce que le bac à sable connaît) et
se chargent dans le bac à sable ; 3 fonctions au moins, 5 500 caractères au plus sans la fonction ; une fonction par
module, de 1 à 3 paramètres positionnels, 2 à 25 lignes de corps indentées de 4 espaces, qui rend une valeur, sans
fichiers ni introspection ; 8 tests propres au moins, de 3 valeurs distinctes au moins, un test d'intégration au moins ; énoncé de 1 792 tokens au plus (l'expert
code a appris sur 2 048 tokens, dont 256 restent pour écrire).

Usage : python -m corpus.modules banc [--files 80-239] [--count 600]  → dataset/bancs/modules.jsonl (format des bancs,
            pour trainer/verifier.py modules)
        python -m corpus.modules taches --files 0-79 [--count 0]      → dataset/code/voir/taches_modules.jsonl (format
            des tâches de corpus/taches.py, tâche « module »)
"""

import ast
import glob
import hashlib
import json
import os
import random
import sys
import warnings

from corpus.banc_corpus import MACHINE
from corpus.voir import FORBIDDEN, own_calls

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ALLOWED = set(sys.stdlib_module_names) | {"numpy", "pandas"}  # ce que le bac à sable sait importer
BANNED = FORBIDDEN - {"print"}  # ni entrées, ni sorties de fichiers, ni introspection ; afficher est permis
MAX_CHARS = 5500

# ----------------------------------------------------------------------------------------------------------------------
# Code exécuté DANS le bac à sable, à la suite de corpus/banc_corpus.py:MACHINE (simple, mutate, tests).
# ----------------------------------------------------------------------------------------------------------------------
PROBE = r'''
POOL = [0, 1, 2, 3, 5, 10, -1, 7, 12, 0.5, 2.0, "abc", "hello world", "a,b,c", "12", "", "Racecar", [1, 2, 3], [3, 1, 2, 2],
        [], ["a", "bb", "a"], [5, -2, 9, 0], (1, 2), {"a": 1, "b": 2}, [[1, 2], [3, 4]], "x"]


def starts(arity, own, seeds, rng):
    """Entrées de départ : celles de l'auteur, puis des valeurs simples et les constantes du code, au hasard."""
    if arity == 1:
        tries = [[v] for v in POOL + seeds]
    else:
        tries = [[rng.choice(POOL + seeds) for _ in range(arity)] for _ in range(60)]
    return [list(a) for a in own] + tries


def probe(source, target, arity, own, seeds, callers, seed):
    """{"mine": [[arguments, valeur]], "joint": [[appel, valeur]]} ; None si le module ne se charge pas."""
    space = {"__name__": "module"}
    try:
        signal.setitimer(signal.ITIMER_REAL, 2.0)
        exec(compile(source, "<module>", "exec"), space)
    except BaseException:
        return None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    rng = random.Random(seed)
    mine = tests(source, target, starts(arity, own, seeds, rng), seed, tries=150, kept=40)[:40]
    joint, real = [], space[target]
    inputs = [ast.literal_eval(args) for args, _ in mine]  # entrées qui conviennent à la fonction : essayées sur ses appelants
    values = list({repr(v): v for args in inputs for v in args}.values())[:20]
    for name, n, their_own, their_seeds in callers:
        same = [args for args in inputs if len(args) == n][:10]
        for args, value in tests(source, name, starts(n, their_own + same, their_seeds + values, rng), seed, tries=60, kept=12):
            call = f"{name}({args[1:-1]})"
            space[target] = lambda *a, **k: None  # la fonction cassée : l'appel compte s'il en dépend
            try:
                signal.setitimer(signal.ITIMER_REAL, 0.2)
                broken = repr(eval(call, space))
            except BaseException:
                broken = None
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
                space[target] = real
            if broken != value and len(joint) < 6:
                joint.append([call, value])
    return {"mine": mine, "joint": joint}
'''


# ----------------------------------------------------------------------------------------------------------------------
# Côté machine : choisir les modules et la fonction à retirer (lecture seule), écrire énoncés et tests.
# ----------------------------------------------------------------------------------------------------------------------
def main_block(node):
    return isinstance(node, ast.If) and isinstance(node.test, ast.Compare) and isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__"


def plain(fn):
    """1 à 3 paramètres positionnels, ni décorateur, ni générateur, ni nom interdit (fichiers, introspection)."""
    a, nodes = fn.args, list(ast.walk(fn))
    return (
        1 <= len(a.args) <= 3
        and not (a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs or fn.decorator_list)
        and not any(isinstance(n, (ast.Yield, ast.YieldFrom, ast.Await, ast.Global, ast.Nonlocal)) for n in nodes)
        and not {n.id for n in nodes if isinstance(n, ast.Name)} & BANNED
    )


def calls(fn, name):
    return any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == name for n in ast.walk(fn))


def constants(fn):
    doc = ast.get_docstring(fn)
    values = [n.value for n in ast.walk(fn) if isinstance(n, ast.Constant) and type(n.value) in (int, float, str) and len(repr(n.value)) <= 30 and n.value != doc]
    return list(dict.fromkeys(values))[:8]


def pick(src, seed=0, max_chars=MAX_CHARS):
    """La fonction à retirer d'un module réel et ce qu'il faut pour l'essayer ; None si le module ne s'y prête pas
    (le module sans elle dépasse `max_chars` caractères, entre autres)."""
    src = src.replace("\r\n", "\n").replace("\r", "\n")  # fins de ligne Windows ou anciennes : celles d'Unix
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    lines = src.split("\n")
    body = [n for n in tree.body if not main_block(n)]
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and (n.level or (n.module or "").split(".")[0] not in ALLOWED):
            return None
        if isinstance(n, ast.Import) and any(a.name.split(".")[0] not in ALLOWED for a in n.names):
            return None
    funcs = [n for n in body if isinstance(n, ast.FunctionDef)]
    if len(funcs) < 3:
        return None
    loaded = {x.id for n in body if not isinstance(n, ast.FunctionDef) for x in ast.walk(n) if isinstance(x, ast.Name)}
    options = []
    for fn in funcs:
        first = fn.body[0]
        documented = isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str)
        doc = ast.get_docstring(fn) or ""
        callers = [c for c in funcs if c is not fn and calls(c, fn.name) and plain(c)]
        if fn.name in loaded or not callers or not plain(fn) or "\\" in doc or '"""' in doc or ">>>" in doc:
            continue
        if not any(isinstance(n, ast.Return) and n.value is not None for n in ast.walk(fn)) or first.lineno == fn.lineno:
            continue
        start = first.end_lineno if documented else first.lineno - 1  # première ligne du corps, sans la docstring
        solution = lines[start : fn.end_lineno]
        code = [line for line in solution if line.strip()]
        if not 2 <= len(code) <= 25 or not documented and len(fn.body) < 1 or any(not line.startswith("    ") for line in code):
            continue
        options.append((fn, documented, doc, start, solution, callers))
    if not options:
        return None
    fn, documented, doc, start, solution, callers = random.Random(seed).choice(options)
    main = {i for n in tree.body if main_block(n) for i in range(n.lineno - 1, n.end_lineno)}
    cut = main | set(range(fn.lineno - 1, fn.end_lineno))
    context = "\n".join(line for i, line in enumerate(lines) if i not in cut).rstrip()
    while "\n\n\n\n" in context:
        context = context.replace("\n\n\n\n", "\n\n\n")
    if len(context) > max_chars:
        return None
    signature = lines[fn.lineno - 1 : fn.body[0].lineno - 1]
    while signature and not signature[-1].strip():
        signature.pop()
    original = "\n".join(lines[fn.lineno - 1 : fn.end_lineno])
    return {
        "name": fn.name,
        "arity": len(fn.args.args),
        "context": context,
        "signature": "\n".join(signature),
        "doc": doc,
        "documented": documented,
        "solution": "\n".join(solution).rstrip() + "\n",
        "source": context + "\n\n\n" + original + "\n",  # la fonction d'origine mise en dernier : ce que verra le modèle
        "own": own_calls(tree, fn),
        "seeds": constants(fn),
        "callers": [[c.name, len(c.args.args), own_calls(tree, c), constants(c)] for c in callers],
        "text": "\n".join(line for i, line in enumerate(lines) if i not in main).rstrip("\n") + "\n",  # le fichier tel quel, sans bloc __main__
        "original": original,  # la fonction d'origine telle qu'écrite dans le fichier
        "head": "\n".join(lines[fn.lineno - 1 : start]),  # signature et docstring d'origine
    }


def prompt(f, shown):
    """L'énoncé : le module, puis la signature et la docstring d'origine suivie de deux exemples."""
    examples = "".join(f">>> {f['name']}({args[1:-1]})\n{value}\n" for args, value in shown)
    doc = "\n".join("    " + text if text else "" for text in ((f["doc"] + "\n\n" if f["doc"] else "") + examples).rstrip().split("\n"))
    opening = '\n    """' if f["doc"] else '\n    """\n    '  # sans docstring d'origine, le premier exemple a sa ligne
    return f["context"] + "\n\n\n" + f["signature"] + opening + doc.lstrip() + '\n    """\n'


def scan(job):
    import pyarrow.parquet as pq

    path, columns = job
    warnings.simplefilter("ignore")
    out = []
    table = pq.read_table(path, columns=columns)
    for row, values in enumerate(zip(*(table.column(c).to_pylist() for c in columns))):
        meta = dict(zip(columns, values))
        f = pick(meta.pop("code"), seed=row)
        if f:
            out.append(f | meta | {"file": os.path.basename(path), "row": row})
    return out


def files(spec):
    """Parquets locaux des fichiers d'origine du corpus (codeparrot/github-code-clean) « lo-hi » : les fichiers 0 à 79
    sont réunis dans les 10 parquets de Python-all/partial-train (pris tous dès que lo < 80), les fichiers 80 à 239
    sont dans complet/python-NNNNN.parquet."""
    lo, hi = map(int, spec.split("-"))
    paths = sorted(glob.glob(os.path.join(ROOT, "dataset", "code", "brut", "Python-all", "partial-train", "[0-9][0-9][0-9][0-9].parquet"))) if lo < 80 else []
    return paths + [p for k in range(max(lo, 80), hi + 1) if os.path.exists(p := os.path.join(ROOT, "dataset", "code", "brut", "complet", f"python-{k:05d}.parquet"))]


if __name__ == "__main__":
    import argparse
    from concurrent.futures import ThreadPoolExecutor
    from multiprocessing import Pool

    sys.path.insert(0, ROOT)
    from trainer.bac_a_sable import run_outputs
    from trainer.verifier import EQ, examples

    parser = argparse.ArgumentParser()
    parser.add_argument("form", choices=["banc", "taches"])
    parser.add_argument("--files", default="80-239", help="fichiers d'origine du corpus, bornes comprises")
    parser.add_argument("--count", type=int, default=600, help="problèmes gardés ; 0 : tous")
    parser.add_argument("--processes", type=int, default=3, help="lecture des fichiers en parallèle")
    parser.add_argument("--workers", type=int, default=2, help="conteneurs du bac à sable lancés à la fois")
    parser.add_argument("--max_tokens", type=int, default=1792, help="longueur maximale de l'énoncé en tokens de l'expert code : il a appris sur 2 048 tokens, dont 256 restent pour écrire")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "dataset", "code", "tokenizer_fr65_16k_code"))
    paths = files(args.files)
    jobs = [(p, ["code", "repo_name", "path"] + (["license"] if "complet" in p else [])) for p in paths]
    with Pool(args.processes) as pool:
        found = [f for part in pool.imap(scan, jobs) for f in part]
    unique = {}
    for f in found:  # un module recopié d'un dépôt à l'autre ne compte qu'une fois
        unique.setdefault(hashlib.md5(f["source"].encode()).hexdigest(), f)
    funcs = list(unique.values())
    random.Random(0).shuffle(funcs)
    print(f"{len(paths)} fichiers : {len(found)} modules retenus, {len(funcs)} distincts", flush=True)
    if args.count:
        funcs = funcs[: 3 * args.count]  # de quoi garder --count problèmes après les essais
    programs = [
        MACHINE + PROBE + f"\nprint('\\n' + json.dumps(probe({f['source']!r}, {f['name']!r}, {f['arity']}, {f['own']!r}, {f['seeds']!r}, {f['callers']!r}, {i})))\n"
        for i, f in enumerate(funcs)
    ]
    out = args.out or os.path.join(ROOT, "dataset", "bancs", "modules.jsonl") if args.form == "banc" else args.out or os.path.join(ROOT, "dataset", "code", "voir", "taches_modules.jsonl")
    cache = os.path.join(ROOT, "out", "analyses", "modules_essais_" + hashlib.md5("".join(programs).encode()).hexdigest()[:12] + ".json")
    if os.path.exists(cache):  # essais déjà faits dans le bac à sable pour exactement ces programmes
        outs = json.load(open(cache))
    else:
        chunks = [programs[i : i + 50] for i in range(0, len(programs), 50)]
        with ThreadPoolExecutor(args.workers) as pool:
            outs = [o for part in pool.map(lambda chunk: run_outputs(chunk, timeout=60, limit=80000), chunks) for o in part]
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        json.dump(outs, open(cache, "w"))
    rows = []
    for f, o in zip(funcs, outs):
        try:
            got = json.loads(o) if o else None
        except json.JSONDecodeError:  # sortie coupée : pas de problème pour ce module
            got = None
        if not got or len(got["mine"]) < 8 or len({v for _, v in got["mine"]}) < 3 or not got["joint"]:
            continue
        shown = [got["mine"][0]] + [t for t in got["mine"][1:] if t[1] != got["mine"][0][1]][:1]
        text = prompt(f, shown)
        try:
            readable = len(examples(text, f["name"])) == 2
        except ValueError:  # une docstring du module n'est pas un doctest valide : le juge des exemples échouerait
            readable = False
        if not readable or len(tok(text).input_ids) > args.max_tokens:
            continue  # exemples illisibles pour le juge des exemples (trainer/verifier.py), ou énoncé trop long
        own = [[f"{f['name']}({a[1:-1]})", v] for a, v in got["mine"]]
        meta = {"repo": f.get("repo_name", ""), "path": f.get("path", ""), "license": f.get("license", ""), "file": f["file"], "row": f["row"], "documented": f["documented"]}
        if args.form == "banc":
            asserts = [f"assert _eq({call}, {value})" for call, value in own + got["joint"]]
            rows.append({"task_id": f"modules/{len(rows)}", "entry_point": f["name"], "prompt": text, "canonical_solution": f["solution"], "test": EQ + "\n".join(asserts) + "\n",
                         "integration": len(got["joint"]), "callers": [c[0] for c in f["callers"]]} | meta)  # fmt: skip
        else:
            rows.append({"task": "module", "name": f["name"], "head": f["signature"], "body": "\n" + f["solution"], "prompt": text, "tests": own + got["joint"], "solution": f["solution"]} | meta)
        if args.count and len(rows) == args.count:
            break
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} problèmes sur {len(funcs)} modules essayés → {out}", flush=True)
