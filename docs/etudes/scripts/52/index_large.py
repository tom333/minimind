"""Index large du corpus de code local (dataset/code/brut/Python-all/partial-train/*.parquet) : toutes les fonctions de
premier niveau autonomes (noms libres = modules standard importés, elle-même, Python), qui rendent une valeur, de 1 à 40
lignes de corps, sans décorateur ni générateur ni entrée-sortie. Comme pour le corpus « voir » (corpus/voir.py), les
fonctions qui portent le nom d'une fonction des bancs sont écartées. Filtre fixé avant toute mesure.
Usage : python index_large.py sortie.jsonl"""
import ast
import builtins
import glob
import json
import os
import re
import sys
import warnings
from multiprocessing import Pool

ROOT = "/data/projets/perso/minimind"
sys.path.insert(0, ROOT)
from corpus.voir import FORBIDDEN, STD, free_names


def harvest(src, skip):
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return []
    imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)) and (n.names[0].name if isinstance(n, ast.Import) else n.module or "").split(".")[0] in STD]
    bound = {(a.asname or a.name).split(".")[0]: n for n in imports for a in n.names}
    out = []
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef):
            continue
        a = fn.args
        if fn.name in skip or hasattr(builtins, fn.name) or len(a.args) > 6 or a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs or fn.decorator_list:
            continue
        try:
            nodes = list(ast.walk(fn))
            if any(isinstance(n, (ast.Yield, ast.YieldFrom, ast.Await, ast.Global, ast.Nonlocal)) for n in nodes):
                continue
            if not any(isinstance(n, ast.Return) and n.value is not None for n in nodes):
                continue
            free, used = free_names(fn), {n.id for n in nodes if isinstance(n, ast.Name)}
            if not free <= set(bound) | {fn.name} or used & FORBIDDEN:
                continue
            lines = ast.unparse(fn).split("\n")
            if not 2 <= len(lines) <= 60 or max(map(len, lines)) > 150:
                continue
            needed = "\n".join(dict.fromkeys(ast.unparse(bound[n]) for n in sorted(free & set(bound))))
            out.append({"name": fn.name, "arity": len(a.args), "source": (needed + "\n\n\n" if needed else "") + "\n".join(lines) + "\n"})
        except (ValueError, RecursionError, MemoryError):
            continue
    return out


def scan(job):
    import pyarrow.parquet as pq

    path, skip = job
    warnings.simplefilter("ignore")
    found, files = {}, 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2000, columns=["code"]):
        for src in batch.column(0).to_pylist():
            files += 1
            for c in harvest(src, skip):
                found.setdefault(c["source"], c)
    return list(found.values()), files


if __name__ == "__main__":
    skip = frozenset(json.loads(line)["entry_point"] for line in open(os.path.join(ROOT, "dataset/bancs/humanevalplus.jsonl"))) | frozenset(
        name for line in open(os.path.join(ROOT, "dataset/bancs/mbppplus.jsonl")) for name in re.findall(r"^def (\w+)\(", json.loads(line)["code"], re.M)
    )
    files = sorted(glob.glob(os.path.join(ROOT, "dataset/code/brut/Python-all/partial-train/*.parquet")))
    with Pool(4) as pool:
        parts = pool.map(scan, [(f, skip) for f in files])
    distinct = {}
    for part, _ in parts:
        for c in part:
            distinct.setdefault(c["source"], c)
    with open(sys.argv[1], "w", encoding="utf-8") as out:
        for c in distinct.values():
            try:
                out.write(json.dumps(c, ensure_ascii=False) + "\n")
            except UnicodeEncodeError:
                continue
    print(f"{sum(n for _, n in parts)} fichiers lus, {sum(len(p) for p, _ in parts)} fonctions retenues, {len(distinct)} distinctes ; noms écartés (bancs) : {len(skip)}", flush=True)
