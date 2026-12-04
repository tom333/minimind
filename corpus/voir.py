"""
Corpus « écrire en voyant » : des fonctions réelles du corpus de code local, exécutées dans le bac à sable, chaque ligne
du corps suivie de ce qu'elle fait sur un exemple (variables changées, branche prise, valeur rendue).

La note d'une ligne est calculée sur la fonction telle qu'elle est écrite jusqu'à cette ligne : les suivantes n'existent
pas encore. C'est ce que le banc (trainer/eval_voir.py) calcule pendant que le modèle écrit : Python tourne après chaque
ligne et inscrit la note. Aucun modèle n'écrit les notes ; le code est écrit par des humains ; les entrées viennent des
exemples du fichier (doctest, appels écrits) ou d'une liste fixe de valeurs simples essayées au hasard.

Deux corpus sortent du même tirage : « voir » (notes après chaque ligne) et « temoin » (mêmes fonctions, même ligne
d'exemple, sans les notes).

Usage : python -m corpus.voir [--files 10] [--code_share 0.2]
        → dataset/code/{voir,temoin}.jsonl.{train,val}_rand2000.npy (+ .val_rand2000.langs.json)
          et dataset/code/voir/fonctions.jsonl (fonctions retenues, appels et notes)
"""

import ast
import builtins
import doctest
import glob
import hashlib
import json
import random
import re
import warnings

MARK = "  # → "
STD = {"math", "re", "itertools", "collections", "string", "functools", "operator", "heapq", "bisect", "datetime",
       "typing", "fractions", "decimal", "statistics", "copy"}  # fmt: skip
FORBIDDEN = {"open", "input", "exec", "eval", "__import__", "exit", "quit", "compile", "globals", "locals", "print",
             "breakpoint", "vars", "getattr", "setattr", "delattr", "help", "id", "hash"}  # fmt: skip
STATEMENTS = (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Expr, ast.Return, ast.If, ast.For, ast.While, ast.Break,
              ast.Continue, ast.Pass, ast.Assert, ast.Delete)  # fmt: skip

# ----------------------------------------------------------------------------------------------------------------------
# Code exécuté DANS le bac à sable (jamais sur la machine) : noter une ligne, essayer des entrées.
# ----------------------------------------------------------------------------------------------------------------------
MACHINE = r'''
import ast, copy, json, random, re, reprlib, signal, sys

_R = reprlib.Repr()
_R.maxlist = _R.maxtuple = _R.maxset = _R.maxfrozenset = _R.maxdict = 8
_R.maxstring = _R.maxlong = _R.maxother = 40
_R.maxlevel = 3
ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")  # adresse mémoire d'un objet : différente à chaque lancement


def short(v):
    return ADDRESS.sub("", _R.repr(v))


POOL = [0, 1, 2, 3, 5, 10, -1, 7, 12, 0.5, 2.0, "abc", "hello world", "a,b,c", "12", "", "Racecar", [1, 2, 3], [3, 1, 2, 2],
        [], ["a", "bb", "a"], [5, -2, 9, 0], (1, 2), {"a": 1, "b": 2}, [[1, 2], [3, 4]], "x"]


class Stop(BaseException):
    """Assez vu, ou trop long : l'appel est interrompu."""


def _alarm(*_):
    raise Stop


signal.signal(signal.SIGALRM, _alarm)


def annotate(prefix, name, args, budget=4000):
    """Ce que fait la dernière ligne de `prefix` (une fonction en cours d'écriture) pendant l'appel name(*args) : les
    variables changées à ses trois premières exécutions, la branche prise, la valeur rendue, l'erreur, ou « non atteinte »."""
    lines = prefix.rstrip("\n").split("\n")
    k, last = len(lines), lines[-1].split("  # →")[0].rstrip()
    src, header = "\n".join(lines) + "\n", False
    try:
        compile(src, "<f>", "exec")
    except IndentationError:  # la ligne ouvre un bloc qui n'existe pas encore (if, for, while, else…) : « pass » le ferme
        src, header = src + " " * (len(last) - len(last.lstrip()) + 4) + "pass\n", True
    except BaseException:  # toute autre erreur est rendue par l'exécution ci-dessous
        pass
    try:
        space = {}
        exec(compile(src, "<f>", "exec"), space)
        code = space[name].__code__
    except BaseException as e:
        return "erreur : " + type(e).__name__
    try:  # l'instruction de la ligne ; None pour « else », « elif », un commentaire ou une ligne mal écrite
        node = (ast.parse(last.strip() + ("\n    pass" if header else "")).body or [None])[0]
    except (SyntaxError, ValueError):
        node = None
    loop, returns, otherwise = isinstance(node, ast.For), isinstance(node, ast.Return), header and last.strip().startswith("else")
    # variables affectées par la ligne : montrées même si leur valeur ne change pas
    stores = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, (ast.For, ast.AugAssign, ast.AnnAssign)) else []
    targets = [n.id for t in stores for n in ast.walk(t) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]
    runs, st = [], {"line": None, "snap": {}, "steps": 0, "frame": None, "inside": 0}
    cap = 4 if loop else 3  # trois exécutions montrées ; pour un for, le passage suivant peut n'être que la fin de la boucle

    def tracer(frame, event, arg):
        if frame.f_code is not code or st["frame"] not in (None, frame):  # ni les fonctions appelées, ni la récursion
            return None
        st["frame"] = frame
        if event == "exception" and arg[0] is Stop:
            return None
        now = {n: short(v) for n, v in frame.f_locals.items()}
        again = event == "line" and frame.f_lineno == k  # la ligne visée (re)commence
        if st["line"] == k and again:  # même exécution : une compréhension fait repasser Python sur la ligne
            return tracer
        if st["line"] == k and len(runs) < 4:  # on quitte la ligne visée : son effet
            diff = ", ".join(f"{n} = {v}" for n, v in now.items() if n in targets or st["snap"].get(n) != v)
            entered = event == "line" and frame.f_lineno == k + 1
            if event == "exception":
                runs.append("erreur : " + arg[0].__name__)
            elif loop:
                if entered:  # un tour de boucle : les variables de boucle, même inchangées
                    runs.append(", ".join(f"{n} = {now[n]}" for n in targets if n in now) or "oui")
                elif not runs:
                    runs.append("aucun tour")
            elif header:
                runs.append("oui" if entered else "non")
            elif returns and event == "return":
                runs.append("rend " + (ADDRESS.sub("", repr(arg)) if len(repr(arg)) <= 120 else short(arg)))
            else:
                runs.append(diff or "rien")
        st["inside"] += header and event == "line" and frame.f_lineno == k + 1
        st["steps"] += 1
        if st["steps"] > budget or (again and len(runs) >= cap):
            runs.extend(["…"] * (again and len(runs) == 3))  # une quatrième exécution commence
            raise Stop
        st["line"], st["snap"] = (frame.f_lineno if event == "line" else None), now
        return tracer

    sys.settrace(tracer)
    signal.setitimer(signal.ITIMER_REAL, 1.0)
    try:
        space[name](*copy.deepcopy(args))
    except BaseException:  # erreur de la fonction ou interruption : ce qui compte est déjà noté dans `runs`
        pass
    finally:
        sys.settrace(None)
        signal.setitimer(signal.ITIMER_REAL, 0)
    if otherwise:  # la ligne « else: » n'est pas tracée par Python : elle est atteinte si son bloc est pris
        return "oui" if st["inside"] else "non atteinte"
    return " | ".join(runs[:3] + ["…"] * (len(runs) > 3)) if runs else "non atteinte"


def simple(v):
    try:
        return type(v) in (int, float, str, bool, list, tuple, dict, set) and len(repr(v)) <= 120 and ast.literal_eval(repr(v)) == v
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return False


def covered(f, args):
    """La valeur rendue par f(*args) et les lignes de f exécutées (le chemin pris)."""
    seen, code = set(), f.__code__

    def tracer(frame, event, arg):
        if frame.f_code is not code:
            return None
        seen.add(frame.f_lineno)
        return tracer

    sys.settrace(tracer)
    signal.setitimer(signal.ITIMER_REAL, 0.2)
    try:
        return f(*copy.deepcopy(args)), frozenset(seen)
    finally:
        sys.settrace(None)
        signal.setitimer(signal.ITIMER_REAL, 0)


def explore(head, body, name, arity, own, seeds, seed, keep=4):
    """Essaie des entrées sur la fonction complète (celles de l'auteur, les constantes de son code, puis des valeurs
    simples), garde jusqu'à `keep` appels aux valeurs rendues distinctes, par des chemins différents si possible, et
    note chaque ligne du corps pour chacun : [{"call", "value", "notes"}]."""
    space = {}
    exec(compile(head + "\n" + "\n".join(body) + "\n", "<f>", "exec"), space)
    f, rng = space[name], random.Random(seed)
    # des valeurs simples d'abord ; les constantes du code ensuite, pour les chemins que les valeurs simples ne prennent pas
    if arity == 1:
        tries = [(v,) for v in POOL + seeds + [[s] for s in seeds]]
    else:
        tries = [tuple(rng.choice(POOL) for _ in range(arity)) for _ in range(120)]
        tries += [tuple(s if i == at else rng.choice(POOL) for i in range(arity)) for s in seeds for at in range(arity) for _ in range(3)]
    kind = lambda args: tuple("nombre" if type(a) in (int, float, bool) else type(a).__name__ for a in args)  # noqa: E731
    found = {}  # types des entrées → chemin pris → [(valeur rendue, entrées)], une seule fois chaque valeur par types
    for args in [tuple(a) for a in own] + tries:
        try:
            got, path = covered(f, args)
        except BaseException:  # l'entrée ne convient pas à cette fonction : on essaie la suivante
            continue
        paths = found.setdefault(kind(args), {})
        if simple(got) and all(simple(a) for a in args) and not any(repr(got) == v for group in paths.values() for v, _ in group):
            paths.setdefault(path, []).append((repr(got), args))
    if len({v for paths in found.values() for group in paths.values() for v, _ in group}) < 2 and not own:
        return []  # même valeur quelle que soit l'entrée : rien à voir
    # Ordre d'essai : les types d'entrées de l'auteur, puis ceux qui font exécuter le plus de lignes de la fonction
    # (écrite pour une liste, elle « marche » parfois par accident sur un nombre, mais sort à la première ligne), puis
    # ceux qui lui font prendre le plus de chemins ; pour chaque type, un appel par chemin (les plus longs d'abord),
    # puis un deuxième par chemin…
    mine = {kind(tuple(a)) for a in own}
    rank = lambda sig: (sig not in mine, -len(frozenset().union(*found[sig])), -len(found[sig]), -sum(map(len, found[sig].values())))  # noqa: E731
    order = []
    for sig in sorted(found, key=rank):
        groups = [found[sig][path] for path in sorted(found[sig], key=len, reverse=True)]
        order += [g[i] for i in range(max(map(len, groups), default=0)) for g in groups if i < len(g)]
    out = []
    for value, args in order[:12]:
        if len(out) == keep or any(value == s["value"] for s in out):
            continue
        notes = [annotate(head + "\n" + "\n".join(body[: i + 1]), name, args) for i in range(len(body))]
        if "rend " + value in notes and not any(n.startswith("erreur") for n in notes):
            out.append({"call": f"{name}({', '.join(map(repr, args))})", "value": value, "notes": notes})
    reached = {i for s in out for i, n in enumerate(s["notes"]) if n != "non atteinte"}
    return out if 2 * len(reached) >= len(body) else []  # moins de la moitié des lignes exécutées : rien à voir
'''


# ----------------------------------------------------------------------------------------------------------------------
# Côté machine : choisir les fonctions (lecture seule), les envoyer au bac à sable, écrire les deux corpus.
# ----------------------------------------------------------------------------------------------------------------------
def free_names(fn):
    """Noms lus dans la fonction qui ne sont ni ses paramètres, ni ses variables, ni des noms de Python."""
    stored, loaded = set(), set()
    for n in ast.walk(fn):
        if isinstance(n, ast.Name):
            (loaded if isinstance(n.ctx, ast.Load) else stored).add(n.id)
        elif isinstance(n, ast.arg):
            stored.add(n.arg)
    return loaded - stored - set(dir(builtins))


def own_calls(tree, fn):
    """Entrées écrites par l'auteur : appels de la fonction avec des valeurs en dur, dans le fichier ou la docstring."""
    nodes, doc = list(ast.walk(tree)), ast.get_docstring(fn) or ""
    if ">>>" in doc:
        try:
            for ex in doctest.DocTestParser().get_examples(doc):
                nodes += list(ast.walk(ast.parse(ex.source)))
        except (ValueError, SyntaxError):
            pass  # doctest mal formé : on se passe de ses exemples
    calls = []
    for n in nodes:
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == fn.name and len(n.args) == len(fn.args.args) and not n.keywords:
            try:
                calls.append([ast.literal_eval(a) for a in n.args])
            except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                continue
    return calls[:8]


def candidates(src, skip):
    """Fonctions d'un fichier qui se prêtent à l'essai : courtes, autonomes, instructions simples, 1 à 3 paramètres."""
    try:
        tree = ast.parse(src)
        funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        if not funcs:
            return []
        imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)) and (n.names[0].name if isinstance(n, ast.Import) else n.module or "").split(".")[0] in STD]
        bound = {(a.asname or a.name).split(".")[0]: n for n in imports for a in n.names}
        out = []
        for fn in funcs:
            a = fn.args
            if fn.name in skip or hasattr(builtins, fn.name) or not 1 <= len(a.args) <= 3 or a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs or fn.decorator_list:
                continue
            nodes = list(ast.walk(fn))
            if any(isinstance(n, ast.stmt) and n is not fn and not isinstance(n, STATEMENTS) for n in nodes) or any(isinstance(n, (ast.Yield, ast.YieldFrom, ast.Await)) for n in nodes):
                continue
            if not any(isinstance(n, ast.Return) and n.value is not None for n in nodes):
                continue
            free, used = free_names(fn), {n.id for n in nodes if isinstance(n, ast.Name)}
            if not free <= set(bound) | {fn.name} or used & FORBIDDEN:
                continue
            lines = ast.unparse(fn).split("\n")
            first = ast.parse("\n".join(lines)).body[0].body[0]
            cut = first.end_lineno if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str) else 1
            head, body = lines[:cut], lines[cut:]
            if not 1 <= len(body) <= 25 or max(map(len, body)) > 110 or sum(map(len, head)) > 700:
                continue
            needed = "\n".join(dict.fromkeys(ast.unparse(bound[n]) for n in sorted(free & set(bound))))
            consts = [n.value for n in nodes if isinstance(n, ast.Constant) and type(n.value) in (int, float, str) and len(repr(n.value)) <= 30 and n.value != ast.get_docstring(fn)]
            out.append({"name": fn.name, "arity": len(a.args), "head": (needed + "\n\n\n" if needed else "") + "\n".join(head), "body": body, "own": own_calls(tree, fn),
                        "seeds": list(dict.fromkeys(consts))[:8]})  # fmt: skip
        return out
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return []


def scan(job):
    import pyarrow.parquet as pq

    path, skip = job
    warnings.simplefilter("ignore")
    return [c for batch in pq.ParquetFile(path).iter_batches(batch_size=2000, columns=["code"]) for src in batch.column(0).to_pylist() for c in candidates(src, skip)]


def text(f, sample, notes, rng):
    """Le document d'entraînement : la fonction, la ligne d'exemple (valeur attendue omise une fois sur cinq), puis le
    corps, chaque ligne suivie de sa note si `notes`."""
    example = f"    # exemple : {sample['call']}" + ("" if rng.random() < 0.2 else f" → {sample['value']}")
    body = [line + (MARK + note if notes else "") for line, note in zip(f["body"], sample["notes"])]
    return "\n".join([f["head"], example] + body) + "\n"


if __name__ == "__main__":
    import argparse
    import os
    import sys
    from concurrent.futures import ThreadPoolExecutor
    from multiprocessing import Pool

    import numpy as np
    from transformers import AutoTokenizer

    sys.path.insert(0, ".")
    from trainer.bac_a_sable import run_outputs

    parser = argparse.ArgumentParser()
    parser.add_argument("--files", type=int, default=10, help="fichiers parquet du corpus de code lus (10 = tout)")
    parser.add_argument("--code_share", type=float, default=0.2, help="part de code ordinaire ajoutée (mélange de la session 2 de l'expert code)")
    args = parser.parse_args()
    # les fonctions des bancs sont écartées par leur nom : aucune ne doit être vue avec ses valeurs
    skip = frozenset(json.loads(line)["entry_point"] for line in open("dataset/bancs/humanevalplus.jsonl")) | frozenset(
        name for line in open("dataset/bancs/mbppplus.jsonl") for name in re.findall(r"^def (\w+)\(", json.loads(line)["code"], re.M)
    )
    files = sorted(glob.glob("dataset/code/brut/Python-all/partial-train/*.parquet"))[: args.files]
    with Pool(5) as pool:
        found = [c for part in pool.map(scan, [(f, skip) for f in files]) for c in part]
    funcs = list({c["head"] + "\n".join(c["body"]): c for c in found}.values())  # une seule fois chaque fonction
    print(f"{len(found)} fonctions candidates, {len(funcs)} distinctes", flush=True)
    programs = [MACHINE + f"\nprint('\\n' + json.dumps(explore({f['head']!r}, {f['body']!r}, {f['name']!r}, {f['arity']}, {f['own']!r}, {f['seeds']!r}, {i})))\n" for i, f in enumerate(funcs)]
    chunks = [programs[i : i + 200] for i in range(0, len(programs), 200)]
    with ThreadPoolExecutor(6) as pool:
        outs = [o for part in pool.map(lambda ch: run_outputs(ch, timeout=30, limit=20000), chunks) for o in part]
    os.makedirs("dataset/code/voir", exist_ok=True)
    json.dump(outs, open("dataset/code/voir/sorties.json", "w"))  # 25 min de calcul : gardées avant tout traitement

    def samples(f, o):
        """Appels notés d'une fonction ; aucun si la sortie du bac à sable est absente, coupée, ou illisible en UTF-8.
        Une fonction d'une seule ligne (un simple « return ») n'apporte que deux appels : elles sont très nombreuses."""
        try:
            found = json.loads(o or "[]")[: 4 if len(f["body"]) > 1 else 2]
            json.dumps([f["head"], f["body"], found], ensure_ascii=False).encode("utf-8")
            return found
        except (json.JSONDecodeError, UnicodeEncodeError):
            return []

    kept = [{"name": f["name"], "head": f["head"], "body": f["body"], "own": len(f["own"]), "samples": samples(f, o)} for f, o in zip(funcs, outs)]
    kept = [f for f in kept if f["samples"]]
    with open("dataset/code/voir/fonctions.jsonl", "w", encoding="utf-8") as out:
        for f in kept:
            out.write(json.dumps(f) + "\n")

    tok = AutoTokenizer.from_pretrained("dataset/code/tokenizer_fr65_16k_code")
    bos, eos = tok.bos_token_id, tok.eos_token_id

    def tokens(texts):
        return [np.array([bos] + x + [eos], dtype=np.uint16) for x in tok(texts, add_special_tokens=False).input_ids]

    def sample_docs(path, n_tokens):
        """Des documents tirés au hasard dans un cache de tokens (rangé par source), jusqu'à n_tokens."""
        ids = np.load(path, mmap_mode="r")
        starts = np.append(np.flatnonzero(ids == bos), len(ids))
        docs, total = [], 0
        for i in np.random.default_rng(13).permutation(len(starts) - 1):
            if total >= n_tokens:
                break
            docs.append(np.asarray(ids[starts[i] : starts[i + 1]]))
            total += len(docs[-1])
        return docs

    is_val = lambda f: int(hashlib.md5((f["head"] + "\n".join(f["body"])).encode()).hexdigest(), 16) % 50 == 0  # noqa: E731
    sizes = {}
    for corpus, notes in (("voir", True), ("temoin", False)):
        rng = random.Random(7)  # mêmes tirages de la valeur attendue dans les deux corpus
        train = tokens([text(f, s, notes, rng) for f in kept if not is_val(f) for s in f["samples"]])
        val = tokens([text(f, s, notes, rng) for f in kept if is_val(f) for s in f["samples"]])
        if corpus == "voir":  # la même quantité de code ordinaire dans les deux corpus
            n_code = int(sum(map(len, train)) * args.code_share / (1 - args.code_share))
            code = sample_docs("dataset/code/session2.jsonl.train_rand2000.npy", n_code)
            code_val = sample_docs("dataset/code/session2.jsonl.val_rand2000.npy", 400_000)
        docs = train + code
        random.Random(11).shuffle(docs)
        out = f"dataset/code/{corpus}.jsonl"
        np.save(f"{out}.train_rand2000.npy", np.concatenate(docs))
        np.save(f"{out}.val_rand2000.npy", np.concatenate(val + code_val))
        json.dump([corpus] * len(val) + ["code"] * len(code_val), open(f"{out}.val_rand2000.langs.json", "w"))
        sizes[corpus] = (len(train), sum(map(len, train)), sum(map(len, code)), len(val))
    notes = [n for f in kept for s in f["samples"] for n in s["notes"]]
    print(
        f"{len(kept)} fonctions retenues ({sum(bool(f['own']) for f in kept)} avec des exemples de l'auteur), "
        f"{sum(len(f['samples']) for f in kept)} appels ; lignes par fonction : médiane {int(np.median([len(f['body']) for f in kept]))}"
    )
    for corpus, (n, t, c, v) in sizes.items():
        print(f"{corpus} : {n} documents, {t / 1e6:.1f}M tokens (+ {c / 1e6:.1f}M de code ordinaire) ; validation {v} documents")
    print(f"lignes notées : {len(notes)}, dont « non atteinte » {100 * notes.count('non atteinte') / len(notes):.1f} %")
