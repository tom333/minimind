"""Étude 59, hygiène des bancs : quelles tâches des bancs tirés des fichiers 80-239 (jamais lus à l'entraînement)
ont pourtant leur fonction, à l'identique, dans les fichiers d'entraînement 0-79 (code recopié d'un dépôt à l'autre) ?
Une fonction est « déjà vue » si une fonction de premier niveau d'un fichier d'entraînement a le même nom et le même
corps (lignes après la docstring, comme corpus/modules.py:pick). Un extrait « lire loin » est déjà vu si un fichier
d'entraînement commence par les mêmes 2 000 caractères.
Sortie : out/analyses/59/deja_vus.json et MLflow (run deja_vus). Avec --filtrer, les tâches et extraits déjà vus sont
retirés de dataset/bancs/bogues.jsonl et de dataset/bancs/lire_loin.jsonl (bancs encore jamais mesurés) ; le banc
« module », déjà au programme du jour, n'est pas touché : sa lecture sera donnée sur ses tâches jamais vues à part.
À lancer sur les bancs tels que les écrivent corpus/bogues.py et corpus/lire_loin.py.

    python docs/etudes/scripts/59/deja_vus.py [--filtrer]     (depuis la racine du dépôt, processeur, ~10 min)
"""

import ast
import hashlib
import json
import os
import sys
import warnings
from multiprocessing import Pool

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, ROOT)
from corpus.modules import files  # noqa: E402

md5 = lambda text: hashlib.md5(text.encode()).hexdigest()  # noqa: E731


def keys(code):
    """Clé (nom + corps) de chaque fonction de premier niveau du code ; [] s'il ne se lit pas."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return []
    lines, out = code.split("\n"), []
    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef) and fn.body:
            first = fn.body[0]
            documented = isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str)
            start = first.end_lineno if documented else first.lineno - 1
            out.append(md5(fn.name + "\n" + "\n".join(lines[start : fn.end_lineno]).rstrip() + "\n"))
    return out


def scan(job):
    import pyarrow.parquet as pq

    path, bodies, prefixes = job
    warnings.simplefilter("ignore")
    found_b, found_p = set(), set()
    for code in pq.read_table(path, columns=["code"]).column("code").to_pylist():
        code = code.replace("\r\n", "\n").replace("\r", "\n")
        if len(code) >= 2000 and md5(code[:2000]) in prefixes:
            found_p.add(md5(code[:2000]))
        found_b |= bodies.intersection(keys(code))
    return found_b, found_p


def bench_keys():
    """{clé : [identifiants]} pour les bancs bogues et modules ; {clé du début : identifiant} pour lire loin."""
    import pyarrow.parquet as pq

    out = {}
    for r in map(json.loads, open(os.path.join(ROOT, "dataset", "bancs", "bogues.jsonl"), encoding="utf-8")):
        if r["rung"] == 1:
            k = md5(r["entry_point"] + "\n" + r["canonical_solution"][1:])
        else:
            k = keys("def" + r["canonical_solution"])[0]
        out.setdefault(k, []).append(r["task_id"])
    for r in map(json.loads, open(os.path.join(ROOT, "dataset", "bancs", "modules.jsonl"), encoding="utf-8")):
        out.setdefault(md5(r["entry_point"] + "\n" + r["canonical_solution"]), []).append(r["task_id"])
    prefixes, tables = {}, {}
    for i, r in enumerate(map(json.loads, open(os.path.join(ROOT, "dataset", "bancs", "lire_loin.jsonl"), encoding="utf-8"))):
        path = next(p for p in files("80-239") if os.path.basename(p) == r["file"])
        if path not in tables:
            tables[path] = pq.read_table(path, columns=["code"]).column("code").to_pylist()
        code = tables[path][r["row"]].replace("\r\n", "\n").replace("\r", "\n")
        prefixes[md5(code[:2000])] = f"lire_loin/{i}"
    return out, prefixes


if __name__ == "__main__":
    bodies, prefixes = bench_keys()
    with Pool(3) as pool:
        parts = pool.map(scan, [(p, set(bodies), set(prefixes)) for p in files("0-79")])
    seen_b = set().union(*(b for b, _ in parts))
    seen_p = set().union(*(p for _, p in parts))
    ids = sorted({i for k in seen_b for i in bodies[k]})
    every = [i for v in bodies.values() for i in v]  # une même fonction peut servir aux deux bancs
    report = {
        "bogues : tâches déjà vues": sum(i.startswith("bogues/") for i in ids),
        "bogues : tâches": sum(i.startswith("bogues/") for i in every),
        "modules : tâches déjà vues": sum(i.startswith("modules/") for i in ids),
        "modules : tâches": sum(i.startswith("modules/") for i in every),
        "fonctions communes aux deux bancs": sum(any(i.startswith("bogues/") for i in v) and any(i.startswith("modules/") for i in v) for v in bodies.values()),
        "lire loin : extraits déjà vus": len(seen_p),
        "lire loin : extraits": len(prefixes),
        "identifiants déjà vus": ids + sorted(prefixes[k] for k in seen_p),
    }
    path = os.path.join(ROOT, "out", "analyses", "59", "deja_vus.json")
    json.dump(report, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "identifiants déjà vus"}, ensure_ascii=False, indent=1), flush=True)
    if "--filtrer" in sys.argv:
        bench = os.path.join(ROOT, "dataset", "bancs", "bogues.jsonl")
        rows = [r for r in map(json.loads, open(bench, encoding="utf-8")) if r["task_id"] not in set(ids)]
        with open(bench, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"bogues : {len(rows)} tâches gardées (marche 1 : {sum(r['rung'] == 1 for r in rows)}, marche 2 : {sum(r['rung'] == 2 for r in rows)})", flush=True)
        far = os.path.join(ROOT, "dataset", "bancs", "lire_loin.jsonl")
        gone = {prefixes[k] for k in seen_p}
        lines = [line for i, line in enumerate(open(far, encoding="utf-8")) if f"lire_loin/{i}" not in gone]
        open(far, "w", encoding="utf-8").writelines(lines)
        print(f"lire loin : {len(lines)} extraits gardés", flush=True)

    from trainer.evolution import track, tracker
    from trainer.provenance import git_commit

    mlflow = tracker("minimind-evolution", "deja_vus", {"filtrer": str("--filtrer" in sys.argv)}, {"git_commit": git_commit(), "fichiers": os.path.relpath(path, ROOT)})
    track(mlflow, "log_metrics", {"bogues_deja_vues": report["bogues : tâches déjà vues"], "bogues_taches": report["bogues : tâches"], "modules_deja_vues": report["modules : tâches déjà vues"],
                                  "modules_taches": report["modules : tâches"], "lire_loin_deja_vus": report["lire loin : extraits déjà vus"], "lire_loin_extraits": report["lire loin : extraits"]})  # fmt: skip
    track(mlflow, "end_run")
