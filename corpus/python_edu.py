"""
Python-edu (SmolLM-Corpus) : fichiers Python de The Stack v2 notés au moins 4 sur 5 par un classifieur de qualité
éducative (même principe que FineWeb-Edu, déjà dans notre corpus). Le jeu ne donne que des identifiants ; le contenu se
télécharge depuis le stockage de Software Heritage (S3, accès anonyme). Licence : celle de The Stack v2 (fichiers sous
licence permissive ou sans licence, retraits sur demande respectés).

Les fichiers sont filtrés (taille, lignes, code réel), décontaminés (aucune suite de 13 mots en commun avec HumanEval+
ou MBPP+, problèmes et solutions), puis découpés au vocabulaire étendu et écrits directement en tokens : le texte brut
n'est pas gardé, faute de place. Un dépôt sur cent est tenu à part (validation, et un jeu de test gardé en texte).

Usage : python -m corpus.python_edu --tokens 2000000000 [--workers 128]
        → dataset/code/python_edu/python_edu.jsonl.{train,val}_rand2000.npy (+ .val_rand2000.langs.json)
          et dataset/code/test_edu/python_edu.jsonl
"""

import argparse
import glob
import gzip
import json
import os
import random
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from .code import held_out

URL = "https://softwareheritage.s3.amazonaws.com/content/{}"
WORDS = re.compile(r"\w+")


def fetch(blob_id):
    """Contenu d'un fichier, ou None si le téléchargement échoue."""
    try:
        with urllib.request.urlopen(URL.format(blob_id), timeout=30) as r:
            return gzip.decompress(r.read()).decode("utf-8", errors="ignore")
    except Exception:
        return None


def ngrams(text, n=13):
    words = WORDS.findall(text.lower())
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def good(code):
    """Filtres de corpus/code.py, sans la licence (déjà réglée par The Stack v2)."""
    if not 300 <= len(code) <= 50_000:
        return False
    lines = code.split("\n")
    if max(map(len, lines)) > 400 or len(code) / len(lines) > 100:
        return False
    return sum(c.isalnum() for c in code) / len(code) >= 0.25 and (
        "def " in code or "class " in code
    )


def npy_writer(path):
    """Fichier .npy de uint16 écrit au fil de l'eau : en-tête de taille fixe, réécrit à la fin avec la vraie longueur."""
    f = open(path, "wb")

    def header(n):
        text = "{'descr': '<u2', 'fortran_order': False, 'shape': (%d,), }" % n
        text = text.ljust(128 - 10 - 1) + "\n"
        return b"\x93NUMPY\x01\x00" + len(text).to_bytes(2, "little") + text.encode()

    f.write(header(0))
    return f, header


if __name__ == "__main__":
    import numpy as np
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tokens",
        type=int,
        default=2_000_000_000,
        help="tokens d'entraînement à écrire",
    )
    parser.add_argument("--workers", type=int, default=128)
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained("dataset/code/tokenizer_fr65_16k_code")
    bos, eos = tok.bos_token_id, tok.eos_token_id

    banned = set()
    for bench in glob.glob("dataset/bancs/*.jsonl"):
        for line in open(bench, encoding="utf-8"):
            row = json.loads(line)
            banned |= ngrams(
                " ".join(
                    str(row.get(k, ""))
                    for k in ("prompt", "canonical_solution", "code")
                )
            )
    rows = []
    for shard in sorted(glob.glob("dataset/code/python_edu/python-edu/*.parquet")):
        t = pq.read_table(shard, columns=["blob_id", "repo_name"]).to_pydict()
        rows += list(zip(t["blob_id"], t["repo_name"]))
    random.Random(0).shuffle(rows)

    out = "dataset/code/python_edu/python_edu.jsonl"
    f, header = npy_writer(f"{out}.train_rand2000.npy")
    written, held, counts = (
        0,
        [],
        {"lus": 0, "échecs": 0, "écartés": 0, "contaminés": 0, "gardés": 0},
    )
    with ThreadPoolExecutor(args.workers) as pool:
        for start in range(0, len(rows), 20_000):
            chunk = rows[start : start + 20_000]
            texts = []
            for (blob, repo), code in zip(
                chunk, pool.map(fetch, [b for b, _ in chunk])
            ):
                counts["lus"] += 1
                if code is None:
                    counts["échecs"] += 1
                elif not good(code):
                    counts["écartés"] += 1
                elif ngrams(code) & banned:
                    counts["contaminés"] += 1
                elif held_out(repo):
                    held.append(code)
                else:
                    texts.append(code)
            counts["gardés"] += len(texts)
            for i in range(0, len(texts), 2000):
                for ids in tok(texts[i : i + 2000], add_special_tokens=False).input_ids:
                    arr = np.array([bos] + ids + [eos], dtype=np.uint16)
                    f.write(arr.tobytes())
                    written += len(arr)
            print(f"{counts} ; {written / 1e6:.0f}M tokens écrits", flush=True)
            if written >= args.tokens:
                break
    f.seek(0)
    f.write(header(written))
    f.close()
    val = [
        np.array([bos] + x + [eos], dtype=np.uint16)
        for x in tok(held[:2000], add_special_tokens=False).input_ids
    ]
    np.save(f"{out}.val_rand2000.npy", np.concatenate(val))
    json.dump(["python_edu"] * len(val), open(f"{out}.val_rand2000.langs.json", "w"))
    os.makedirs("dataset/code/test_edu", exist_ok=True)
    with open("dataset/code/test_edu/python_edu.jsonl", "w", encoding="utf-8") as g:
        for text in held[2000:3000]:
            g.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
    check = np.load(f"{out}.train_rand2000.npy", mmap_mode="r")
    assert len(check) == written and int(check[0]) == bos
    print(
        f"fini : {written / 1e6:.0f}M tokens d'entraînement, {len(val)} fichiers de validation, {len(held[2000:3000])} de test ; {counts}"
    )
