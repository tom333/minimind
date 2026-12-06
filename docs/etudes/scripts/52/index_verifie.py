"""Index vérifié par exécution sur d'autres fichiers Python du même jeu public, avec les filtres et la sonde de la
fiche 48 (corpus/voir.py : `candidates`, puis `explore` dans le bac à sable) et la provenance de chaque fonction
(dépôt, chemin, licence). N'écrit que <sortie> et <sortie>.sorties.json : dataset/code/voir/fonctions.jsonl est lu,
jamais modifié. Les fonctions déjà dans cet index (même en-tête et même corps) sont écartées.

Usage : python -I index_verifie.py <sortie.jsonl> <workers> <parquet>...
"""
import json
import os
import re
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

ROOT = "/data/projets/perso/minimind"
sys.path.insert(0, ROOT)
from corpus.voir import MACHINE, candidates
from trainer.bac_a_sable import run_outputs


def scan(job):
    import pyarrow.parquet as pq

    path, skip = job
    warnings.simplefilter("ignore")
    out = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2000, columns=["code", "repo_name", "path", "license"]):
        for src, repo, where, license in zip(*[batch.column(i).to_pylist() for i in range(4)]):
            for c in candidates(src, skip):
                out.append({**c, "repo": repo, "path": where, "license": license})
    return out


def samples(f, o):
    """Même règle qu'à la fiche 48 : appels notés lisibles, deux au plus pour une fonction d'une seule ligne."""
    try:
        found = json.loads(o or "[]")[: 4 if len(f["body"]) > 1 else 2]
        json.dumps([f["head"], f["body"], found], ensure_ascii=False).encode("utf-8")
        return found
    except (json.JSONDecodeError, UnicodeEncodeError):
        return []


if __name__ == "__main__":
    out_path, workers, files = sys.argv[1], int(sys.argv[2]), sorted(sys.argv[3:])
    assert os.path.abspath(out_path) != os.path.join(ROOT, "dataset/code/voir/fonctions.jsonl"), "sortie = index de la fiche 48"
    start = time.time()
    skip = frozenset(json.loads(line)["entry_point"] for line in open(os.path.join(ROOT, "dataset/bancs/humanevalplus.jsonl"))) | frozenset(
        name for line in open(os.path.join(ROOT, "dataset/bancs/mbppplus.jsonl")) for name in re.findall(r"^def (\w+)\(", json.loads(line)["code"], re.M)
    )
    key = lambda f: f["head"] + "\n".join(f["body"])  # noqa: E731
    known = {key(json.loads(line)) for line in open(os.path.join(ROOT, "dataset/code/voir/fonctions.jsonl"), encoding="utf-8")}
    with Pool(min(4, len(files))) as pool:
        found = [c for part in pool.imap(scan, [(f, skip) for f in files]) for c in part]
    funcs = [f for f in {key(c): c for c in found}.values() if key(f) not in known]
    print(f"{len(files)} fichiers : {len(found)} fonctions candidates, {len(funcs)} distinctes et absentes de l'index de la fiche 48 ; {(time.time() - start) / 60:.0f} min", flush=True)
    programs = [MACHINE + f"\nprint('\\n' + json.dumps(explore({f['head']!r}, {f['body']!r}, {f['name']!r}, {f['arity']}, {f['own']!r}, {f['seeds']!r}, {i})))\n" for i, f in enumerate(funcs)]
    chunks = [programs[i : i + 200] for i in range(0, len(programs), 200)]
    done = [0]

    def run(chunk):
        out = run_outputs(chunk, timeout=30, limit=20000)
        done[0] += 1
        if done[0] % 50 == 0:
            print(f"  {done[0]}/{len(chunks)} paquets ; {(time.time() - start) / 60:.0f} min", flush=True)
        return out

    with ThreadPoolExecutor(workers) as pool:
        outs = [o for part in pool.map(run, chunks) for o in part]
    json.dump(outs, open(out_path + ".sorties.json", "w"))  # gardées avant tout traitement
    kept = [{"name": f["name"], "head": f["head"], "body": f["body"], "own": len(f["own"]), "samples": samples(f, o), "repo": f["repo"], "path": f["path"], "license": f["license"]} for f, o in zip(funcs, outs)]
    kept = [f for f in kept if f["samples"]]
    with open(out_path + ".tmp", "w", encoding="utf-8") as out:
        for f in kept:
            out.write(json.dumps(f) + "\n")
    os.replace(out_path + ".tmp", out_path)
    licenses = {}
    for f in kept:
        licenses[f["license"]] = licenses.get(f["license"], 0) + 1
    print(f"{len(kept)} fonctions retenues sur {len(funcs)} essayées ({sum(bool(f['own']) for f in kept)} avec des exemples de l'auteur) ; licences : "
          + ", ".join(f"{k} {v}" for k, v in sorted(licenses.items(), key=lambda kv: -kv[1])[:8]) + f" ; {(time.time() - start) / 60:.0f} min", flush=True)
