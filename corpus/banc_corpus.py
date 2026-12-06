"""
Banc maison « écrire une fonction », au format des bancs publics, tiré de fonctions d'auteur que l'expert code n'a
jamais lues (index vérifiés de la fiche 52 : dataset/code/voir/fonctions_080_159.jsonl et fonctions_160_239.jsonl).
Il sert à mettre au point le système (juge, recherche) sans toucher à HumanEval+ ni à MBPP+.

Un problème : l'énoncé (imports, signature, docstring d'origine, un ou deux exemples pris dans les appels vérifiés), et
des tests cachés calculés par la fonction d'origine sur des entrées voisines de ses appels vérifiés (mutations par
type, à la manière d'EvalPlus), gardées quand elle rend deux fois la même valeur simple.
  style « assert »   un exemple, « assert f(x) == y » dans la docstring, comme MBPP+ : deux problèmes sur trois ;
  style « doctest »  deux exemples « >>> f(x) » suivis de leur valeur, comme HumanEval+ : un sur trois, et toute
                     fonction dont un exemple rend un flottant (comparé avec une tolérance).
Fonctions retenues, règles fixées avant toute mesure : docstring en ASCII de 40 à 400 caractères et 6 mots au moins,
sans exemple déjà écrit ; corps de 2 lignes au moins ; 3 appels vérifiés au moins ; rien qui dépende du moment ou de
la machine ; un seul problème par nom de fonction ; 8 tests cachés au moins, de 3 valeurs distinctes au moins.

Usage : python -m corpus.banc_corpus [--count 600] → dataset/bancs/corpus.jsonl
"""

import ast
import hashlib
import json
import random
import re

from trainer.verifier import EQ, examples

SOURCES = ("dataset/code/voir/fonctions_080_159.jsonl", "dataset/code/voir/fonctions_160_239.jsonl")
UNSTABLE = re.compile(r"\b(random|datetime|time|os|sys|uuid|socket|getpass)\b")  # valeur qui dépend du moment ou de la machine

# ----------------------------------------------------------------------------------------------------------------------
# Code exécuté DANS le bac à sable (jamais sur la machine) : la fonction d'origine sur des entrées voisines.
# ----------------------------------------------------------------------------------------------------------------------
MACHINE = r'''
import ast, copy, json, random, signal


class Stop(BaseException):
    """Trop long : l'appel est interrompu."""


def _alarm(*_):
    raise Stop


signal.signal(signal.SIGALRM, _alarm)


def simple(v):
    try:
        return type(v) in (int, float, str, bool, list, tuple, dict, set) and len(repr(v)) <= 200 and ast.literal_eval(repr(v)) == v
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return False


def mutate(v, rng):
    """Une valeur voisine de v, du même type."""
    if isinstance(v, bool):
        return not v
    if isinstance(v, int):
        return rng.choice([v + 1, v - 1, v + 2, v * 2, v // 2, v + 10])
    if isinstance(v, float):
        return rng.choice([v + 1.0, v - 1.0, v * 2, v / 2, v + 0.5])
    if isinstance(v, str):
        if not v:
            return rng.choice(["a", "ab", " "])
        i = rng.randrange(len(v))
        return rng.choice([v[:i] + v[i + 1 :], v[:i] + v[i] + v[i:], v[::-1], v + v[i], v[:i] + v[i].swapcase() + v[i + 1 :], v[:i], v[i:] + v[:i]])
    if isinstance(v, (list, tuple)):
        if not v:
            return type(v)([rng.choice([0, 1, "a"])])
        i, items = rng.randrange(len(v)), list(v)
        other = mutate(items[i], rng)
        return type(v)(rng.choice([items[:i] + items[i + 1 :], items[:i] + [items[i]] + items[i:], items[::-1], items[:i] + [other] + items[i + 1 :], items + [other]]))
    if isinstance(v, dict) and v:
        k = rng.choice(sorted(v, key=repr))
        return rng.choice([{a: b for a, b in v.items() if a != k}, {**v, k: mutate(v[k], rng)}])
    return v


def tests(source, name, calls, seed, tries=150, kept=40):
    """[[arguments, valeur]] en repr : les appels vérifiés d'abord, puis des entrées obtenues en mutant un argument d'une
    entrée déjà retenue ; une entrée est retenue quand la fonction rend deux fois la même valeur simple."""
    space = {}
    exec(compile(source, "<f>", "exec"), space)
    f, rng, out, seen = space[name], random.Random(seed), [], set()
    for n in range(len(calls) + tries):
        if n < len(calls):
            args = calls[n]
        elif out and len(out) < kept:
            args = copy.deepcopy(ast.literal_eval(rng.choice(out)[0]))
            at = rng.randrange(len(args))
            args[at] = mutate(args[at], rng)
        else:
            break
        if repr(args) in seen or not simple(args):
            continue
        seen.add(repr(args))
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.2)
            first, again = f(*copy.deepcopy(args)), f(*copy.deepcopy(args))
        except BaseException:  # hors du domaine de la fonction, ou trop long : pas un test
            continue
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        if simple(first) and repr(first) == repr(again):
            out.append([repr(args), repr(first)])
    return out
'''


# ----------------------------------------------------------------------------------------------------------------------
# Côté machine : choisir les fonctions (lecture seule), écrire l'énoncé et le programme de tests.
# ----------------------------------------------------------------------------------------------------------------------
def source(f):
    return f["head"] + "\n" + "\n".join(f["body"]) + "\n"


def parts(f):
    """(imports, ligne « def », docstring) d'une fonction de l'index ; None si elle n'est pas retenue."""
    fn = [n for n in ast.parse(source(f)).body if isinstance(n, ast.FunctionDef)][-1]
    doc = ast.get_docstring(fn) or ""
    kept = 40 <= len(doc) <= 400 and len(doc.split()) >= 6 and doc.isascii() and ">>>" not in doc and "assert" not in doc and '"""' not in doc and "\\" not in doc
    if not kept or len(f["body"]) < 2 or len(f["samples"]) < 3 or UNSTABLE.search(source(f)):
        return None
    lines = f["head"].split("\n")
    return "\n".join(lines[: fn.lineno - 1] + [""]), lines[fn.lineno - 1], doc


def arguments(call):
    """Les arguments d'un appel vérifié « f(1, 'a') », en valeurs Python."""
    return [ast.literal_eval(a) for a in ast.parse(call, mode="eval").body.args]


def has_float(v):
    return isinstance(v, float) or (isinstance(v, (list, tuple, set)) and any(map(has_float, v))) or (isinstance(v, dict) and any(map(has_float, v.values())))


def statement(f):
    """(énoncé, style, nombre d'exemples montrés) : imports, signature, docstring d'origine suivie des exemples."""
    imports, header, doc = parts(f)
    shown = f["samples"][:2]
    floats = any(has_float(ast.literal_eval(s["value"])) for s in shown)
    style = "doctest" if floats or int(hashlib.md5(f["name"].encode()).hexdigest(), 16) % 3 == 0 else "assert"
    if style == "doctest":
        lines = [line for s in shown for line in (f">>> {s['call']}", s["value"])]
    else:
        lines = [f"assert {shown[0]['call']} == {shown[0]['value']}"]
    body = "\n".join("    " + line if line else "" for line in doc.split("\n") + lines)
    return f'{imports}{header}\n    """{body.strip()}\n    """\n', style, len(lines) // 2 if style == "doctest" else 1


def problem(f, found, task_id):
    """Le problème au format des bancs ; `found` = [[repr des arguments, repr de la valeur]] rendu par MACHINE.tests."""
    prompt, style, shown = statement(f)
    asserts = [f"assert _eq({f['name']}({args[1:-1]}), {value})" for args, value in found]
    return {"task_id": task_id, "entry_point": f["name"], "prompt": prompt, "canonical_solution": "\n".join(f["body"]) + "\n", "test": EQ + "\n".join(asserts) + "\n",
            "style": style, "shown": shown, "repo": f.get("repo", ""), "path": f.get("path", ""), "license": f.get("license", "")}  # fmt: skip


def usable(f, found, row):
    """Le problème tient : la fonction redonne ses appels vérifiés, les tests sont assez nombreux et variés, et les
    exemples lus dans l'énoncé (trainer/verifier.py) sont ceux qu'on y a mis."""
    same = [value for _, value in found[: len(f["samples"])]] == [s["value"] for s in f["samples"]]
    return same and len(found) >= 8 and len({value for _, value in found}) >= 3 and len(examples(row["prompt"], f["name"])) == row["shown"]


if __name__ == "__main__":
    import argparse
    import sys
    from concurrent.futures import ThreadPoolExecutor

    sys.path.insert(0, ".")
    from trainer.bac_a_sable import run_outputs, run_programs

    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=600, help="nombre de problèmes")
    parser.add_argument("--workers", type=int, default=4, help="conteneurs du bac à sable lancés à la fois")
    args = parser.parse_args()
    funcs, names = [], set()
    for f in (json.loads(line) for path in SOURCES for line in open(path, encoding="utf-8")):
        if f["name"] not in names and parts(f):
            names.add(f["name"])
            funcs.append(f)
    random.Random(0).shuffle(funcs)
    funcs = funcs[: 3 * args.count]  # de quoi garder --count problèmes après les contrôles
    programs = [
        MACHINE + f"\nprint('\\n' + json.dumps(tests({source(f)!r}, {f['name']!r}, {[arguments(s['call']) for s in f['samples']]!r}, {i})))\n"
        for i, f in enumerate(funcs)
    ]
    chunks = [programs[i : i + 100] for i in range(0, len(programs), 100)]
    with ThreadPoolExecutor(args.workers) as pool:
        outs = [o for part in pool.map(lambda chunk: run_outputs(chunk, timeout=30, limit=40000), chunks) for o in part]
    rows = []
    for f, o in zip(funcs, outs):
        try:
            found = json.loads(o or "[]")
        except json.JSONDecodeError:  # sortie coupée : pas de problème pour cette fonction
            continue
        row = problem(f, found, f"corpus/{len(rows)}")
        if usable(f, found, row):
            rows.append(row)
    # contrôle de bout en bout : la fonction d'origine passe ses exemples et ses tests cachés, par le chemin du banc
    whole = [r["prompt"] + r["canonical_solution"] + "\n" + EQ + "\n".join(examples(r["prompt"], r["entry_point"])) + "\n\n" + r["test"] for r in rows]
    passed = run_programs(whole, 20)
    rows = [r for r, ok in zip(rows, passed) if ok][: args.count]
    with open("dataset/bancs/corpus.jsonl", "w", encoding="utf-8") as out:
        for n, r in enumerate(rows):
            out.write(json.dumps({**r, "task_id": f"corpus/{n}"}, ensure_ascii=False) + "\n")
    counts = [r["test"].count("assert _eq(") for r in rows]
    print(f"{len(funcs)} fonctions essayées, {sum(passed)} problèmes tiennent, {len(rows)} écrits ; style assert {sum(r['style'] == 'assert' for r in rows)}, "
          f"doctest {sum(r['style'] == 'doctest' for r in rows)} ; tests cachés par problème : médiane {sorted(counts)[len(counts) // 2]}, minimum {min(counts)}")
