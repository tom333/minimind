"""
Terrain « corriger un bug dans un fichier complet » (étude 59, accord de l'utilisateur du 7 décembre 2026) : un vrai
fichier du corpus local, autonome, dans lequel un bogue d'un seul token est injecté dans une fonction (opérateur,
comparaison, and/or, True/False, min/max, entier ± 1 : ceux de la niche « corriger », corpus/taches.py). Le modèle lit
le fichier entier, bogue compris, et le rapport d'un test qui échoue (appel, valeur obtenue ou erreur, valeur attendue,
au format de la niche « corriger »), puis écrit la version juste ; le programme noté (énoncé + réponse) redéfinit la
fonction en fin de fichier.
  marche 1  le test qui échoue appelle la fonction boguée ; « # Fixed version » est suivi de sa signature et de sa
            docstring : le modèle écrit le corps ;
  marche 2  le test qui échoue appelle une fonction du fichier qui appelle la fonction boguée : le modèle doit remonter
            jusqu'au coupable ; l'énoncé finit par « # Fixed version\ndef » et le modèle écrit la suite (« nom(...): ») ;
Tests cachés : ceux de corpus/modules.py, calculés par le code d'origine dans le bac à sable (les appels de la fonction,
8 au moins, de 3 valeurs distinctes au moins, et ceux de ses appelants qui en dépendent). Un bogue est gardé s'il fait
échouer un appel de la fonction (marche 1) ou d'un appelant (marche 2) ; trois bogues essayés par fonction au plus.
Contre-épreuve : la solution d'origine, écrite à la suite de l'énoncé, passe tous les tests cachés, deux fois, dans
les conditions de la notation (trainer/evolution.py:grade pour les tâches, trainer/verifier.py pour le banc).
Fichiers jusqu'à 30 000 caractères, énoncé de 7 680 tokens au plus (contexte visé : 8 192) : chaque tâche note sa
longueur et la distance, en tokens, entre le début de la fonction boguée et la fin de l'énoncé (lire loin).

Usage : python -m corpus.bogues taches [--files 0-79] [--count 5000]    → dataset/code/voir/taches_bogues.jsonl
        python -m corpus.bogues banc [--files 80-239] [--count 6000]    → dataset/bancs/bogues.jsonl (trainer/verifier.py
                                                                          bogues, --max_new 512 : corps de 491 tokens au plus)
"""

import hashlib
import json
import tokenize
import os
import random
import warnings

from corpus.banc_corpus import MACHINE
from corpus.modules import PROBE, files, pick
from corpus.taches import PROBE as SEEN
from corpus.taches import changes, inject, report

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MAX_CHARS = 30000
MAX_TOKENS = 7680  # 8 192 visés, 512 pour écrire la fonction


def scan(job):
    import pyarrow.parquet as pq

    path, columns = job
    warnings.simplefilter("ignore")
    table, out = pq.read_table(path, columns=columns), []
    for row, values in enumerate(zip(*(table.column(c).to_pylist() for c in columns))):
        meta = dict(zip(columns, values))
        f = pick(meta.pop("code"), seed=row, max_chars=MAX_CHARS)
        if f:
            out.append(f | meta | {"file": os.path.basename(path), "row": row})
    return out


def buggy_versions(f, rng, tries=3):
    """Jusqu'à `tries` versions du fichier, chacune avec un bogue d'un token dans le corps de la fonction."""
    body = f["solution"].rstrip("\n").split("\n")
    try:
        sites = changes(body)
    except (tokenize.TokenError, SyntaxError):  # corps que tokenize refuse seul : pas de bogue
        return []
    rng.shuffle(sites)
    out = []
    for change in sites[:tries]:
        text = f["text"].replace(f["original"], f["head"] + "\n" + "\n".join(inject(body, change)), 1)
        try:
            compile(text, "<bogue>", "exec")
        except (SyntaxError, ValueError):
            continue
        out.append(text)
    return out


def sandbox(programs, workers, timeout, name):
    """Dernières lignes des programmes dans le bac à sable, gardées sur disque (mêmes programmes : pas de nouvel essai)."""
    from concurrent.futures import ThreadPoolExecutor

    from trainer.bac_a_sable import run_outputs

    cache = os.path.join(ROOT, "out", "analyses", f"bogues_{name}_" + hashlib.md5("".join(programs).encode()).hexdigest()[:12] + ".json")
    if os.path.exists(cache):
        return json.load(open(cache))
    chunks = [programs[i : i + 40] for i in range(0, len(programs), 40)]
    with ThreadPoolExecutor(workers) as pool:
        outs = [o for part in pool.map(lambda chunk: run_outputs(chunk, timeout=timeout, limit=200000), chunks) for o in part]
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    json.dump(outs, open(cache, "w"))
    return outs


def parse(o):
    try:
        return json.loads(o) if o else None
    except json.JSONDecodeError:  # sortie coupée ou détournée : rien d'utilisable
        return None


def reference_ok(rows, form, workers):
    """Pour chaque tâche : la solution d'origine, à la suite de l'énoncé, passe-t-elle tous les tests cachés, deux fois,
    dans les conditions de la notation ? (Deux processus : l'ordre d'un ensemble de chaînes change de l'un à l'autre.)"""
    from concurrent.futures import ThreadPoolExecutor

    from trainer.bac_a_sable import run_programs

    if form == "banc":  # trainer/verifier.py : énoncé sans blancs finaux + réponse + tests, 20 s
        programs = [r["prompt"].rstrip() + r["canonical_solution"] + "\n\n" + r["test"] for r in rows]
        chunks = [programs[i : i + 40] for i in range(0, len(programs), 40)]
        with ThreadPoolExecutor(workers) as pool:
            runs = [[ok for part in pool.map(lambda c: run_programs(c, 20), chunks) for ok in part] for _ in range(2)]
        return [a and b for a, b in zip(*runs)]
    from trainer.evolution import CHECK, EQ  # trainer/evolution.py:grade : énoncé + réponse + tests, 3 s

    programs = [r["prompt"] + r["solution"] + "\n\n" + EQ + f"\nTESTS = {r['tests']!r}\n" + CHECK for r in rows]
    runs = [[parse(o) for o in sandbox(programs, workers, 3, f"reference{k}")] for k in range(2)]
    return [all(isinstance(o, list) and len(o) == len(r["tests"]) and all(o) for o in got) for r, *got in zip(rows, *runs)]


if __name__ == "__main__":
    import argparse
    from multiprocessing import Pool

    from transformers import AutoTokenizer

    from trainer.verifier import EQ

    warnings.simplefilter("ignore")  # code d'auteur recompilé (« x is not 0 »…) : sans effet ici
    parser = argparse.ArgumentParser()
    parser.add_argument("form", choices=["banc", "taches"])
    parser.add_argument("--files", default="", help="défaut : 80-239 pour le banc, 0-79 pour les tâches")
    parser.add_argument("--count", type=int, default=5000, help="modules essayés au plus (tirés au hasard)")
    parser.add_argument("--processes", type=int, default=3)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "dataset", "code", "tokenizer_fr65_16k_code"))
    paths = files(args.files or ("80-239" if args.form == "banc" else "0-79"))
    jobs = [(p, ["code", "repo_name", "path"] + (["license"] if "complet" in p else [])) for p in paths]
    with Pool(args.processes) as pool:
        found = [f for part in pool.imap(scan, jobs) for f in part]
    unique = {}
    for f in found:  # un fichier recopié d'un dépôt à l'autre ne compte qu'une fois
        unique.setdefault(hashlib.md5(f["text"].encode()).hexdigest(), f)
    funcs = list(unique.values())
    random.Random(0).shuffle(funcs)
    funcs = funcs[: args.count]
    print(f"{len(paths)} fichiers : {len(found)} modules, {len(unique)} distincts, {len(funcs)} essayés", flush=True)
    # 1. tests du code d'origine (corpus/modules.py) : appels de la fonction et de ses appelants qui en dépendent
    probes = [
        MACHINE + PROBE + f"\nprint('\\n' + json.dumps(probe({f['source']!r}, {f['name']!r}, {f['arity']}, {f['own']!r}, {f['seeds']!r}, {f['callers']!r}, {i})))\n"
        for i, f in enumerate(funcs)
    ]
    tested = []
    for f, o in zip(funcs, sandbox(probes, args.workers, 60, args.form + "_essais")):
        got = parse(o)
        if got and len(got["mine"]) >= 8 and len({v for _, v in got["mine"]}) >= 3:
            f["tests"] = [[f"{f['name']}({a[1:-1]})", v] for a, v in got["mine"]] + got["joint"]
            f["own_count"] = len(got["mine"])
            tested.append(f)
    print(f"{len(tested)} modules avec assez de tests", flush=True)
    # 2. bogues : chaque version boguée du fichier passe les tests dans le bac à sable (taches.PROBE)
    rng, bugs = random.Random(1), []
    for k, f in enumerate(tested):
        bugs += [(k, text) for text in buggy_versions(f, rng)]
    checks = [text + "\n\n" + EQ + f"\nTESTS = {tested[k]['tests']!r}\n" + SEEN for k, text in bugs]
    rows, done = [], set()
    for (k, text), o in zip(bugs, sandbox(checks, args.workers, 60, args.form + "_bogues")):
        seen, f = parse(o), tested[k]
        if not isinstance(seen, list) or len(seen) != len(f["tests"]):
            continue
        n = f["own_count"]
        failing = {1: [(t, s) for t, s in zip(f["tests"][:n], seen[:n]) if not s["ok"]], 2: [(t, s) for t, s in zip(f["tests"][n:], seen[n:]) if not s["ok"]]}
        header = f"# File: {f.get('path', '')}\n"
        for rung in (1, 2):
            if (k, rung) in done or not failing[rung]:
                continue
            (call, want), s = failing[rung][0]
            prompt = header + text + f"\n\n# {report(call, want, s)}\n\n# Fixed version\n" + (f["head"] if rung == 1 else "def")
            tokens = len(tok(prompt).input_ids)
            if tokens > MAX_TOKENS:
                continue
            at = len(header) + f["text"].index(f["original"])  # début de la fonction boguée, à sa place dans le fichier
            distance = tokens - len(tok(prompt[:at]).input_ids)
            solution = "\n" + f["solution"] if rung == 1 else f["original"][len("def") :] + "\n"
            meta = {"rung": rung, "tokens": tokens, "distance": distance, "repo": f.get("repo_name", ""), "path": f.get("path", ""), "license": f.get("license", ""), "file": f["file"], "row": f["row"]}
            if args.form == "banc":
                asserts = [f"assert _eq({c}, {v})" for c, v in f["tests"]]
                rows.append({"task_id": "", "entry_point": f["name"], "prompt": prompt, "canonical_solution": solution, "test": EQ + "\n".join(asserts) + "\n"} | meta)
            else:
                rows.append({"task": f"bogue{rung}", "name": f["name"], "head": f["head"], "body": "\n" + f["solution"], "prompt": prompt, "tests": f["tests"], "solution": solution} | meta)
            done.add((k, rung))
    print(f"{len(rows)} tâches avant la contre-épreuve", flush=True)
    rows = [r for r, ok in zip(rows, reference_ok(rows, args.form, args.workers)) if ok]
    for i, r in enumerate(rows):
        if args.form == "banc":
            r["task_id"] = f"bogues/{i}"
    out = args.out or (os.path.join(ROOT, "dataset", "bancs", "bogues.jsonl") if args.form == "banc" else os.path.join(ROOT, "dataset", "code", "voir", "taches_bogues.jsonl"))
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} tâches ({sum(r['rung'] == 1 for r in rows)} marche 1, {sum(r['rung'] == 2 for r in rows)} marche 2) → {out}", flush=True)
