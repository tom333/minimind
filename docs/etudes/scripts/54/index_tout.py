"""Étude 54, prolongement de la courbe de taille : index « tout » des fichiers 0 à 79 du jeu public
(dataset/code/brut/Python-all/partial-train/*.parquet, aucun fichier du banc maison). Toutes les fonctions de premier
niveau de 2 à 40 lignes (lignes de 150 caractères au plus), sans décorateur ni annotation, aux valeurs par défaut
littérales (leur définition ne peut pas planter quand le contexte s'exécute avant le candidat), textes distincts. Ni
autonomie ni exécution exigées : ces fonctions ne servent que de contexte. Les noms des fonctions des bancs publics
sont écartés, comme pour l'index de la fiche 48. Format de corpus/recherche.py (name, head, body).

    python index_tout.py sortie.jsonl
"""

import ast
import glob
import json
import os
import re
import sys
import warnings
from multiprocessing import Pool

ROOT = "/data/projets/perso/minimind"


def literal(node):
    try:
        ast.literal_eval(node)
        return True
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return False


def harvest(src, skip):
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return []
    out = []
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef) or fn.name in skip or fn.decorator_list or fn.returns:
            continue
        a = fn.args
        every = a.posonlyargs + a.args + a.kwonlyargs + [x for x in (a.vararg, a.kwarg) if x]
        if any(x.annotation for x in every) or not all(literal(d) for d in a.defaults + [d for d in a.kw_defaults if d]):
            continue
        try:
            lines = ast.unparse(fn).split("\n")
        except (ValueError, RecursionError, MemoryError):
            continue
        if not 3 <= len(lines) <= 41 or max(map(len, lines)) > 150:
            continue
        out.append({"name": fn.name, "head": lines[0], "body": lines[1:]})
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
                found.setdefault(c["head"] + "\n" + "\n".join(c["body"]), c)
    return list(found.values()), files


if __name__ == "__main__":
    skip = frozenset(json.loads(line)["entry_point"] for line in open(os.path.join(ROOT, "dataset/bancs/humanevalplus.jsonl"))) | frozenset(
        name for line in open(os.path.join(ROOT, "dataset/bancs/mbppplus.jsonl")) for name in re.findall(r"^def (\w+)\(", json.loads(line)["code"], re.M)
    )
    files = sorted(f for f in glob.glob(os.path.join(ROOT, "dataset/code/brut/Python-all/partial-train/*.parquet")) if os.path.isfile(f))
    with Pool(3) as pool:
        parts = pool.map(scan, [(f, skip) for f in files])
    distinct = {}
    for part, _ in parts:
        for c in part:
            distinct.setdefault(c["head"] + "\n" + "\n".join(c["body"]), c)
    kept = 0
    with open(sys.argv[1], "w", encoding="utf-8") as out:
        for c in distinct.values():
            try:
                out.write(json.dumps(c, ensure_ascii=False) + "\n")
                kept += 1
            except UnicodeEncodeError:
                continue
    print(f"{sum(n for _, n in parts)} fichiers lus, {sum(len(p) for p, _ in parts)} fonctions retenues, {kept} distinctes écrites ; noms écartés (bancs publics) : {len(skip)}", flush=True)
