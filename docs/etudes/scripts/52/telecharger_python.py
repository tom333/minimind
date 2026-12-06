"""Télécharge des fichiers de codeparrot/github-code-clean (branche principale, toutes langues mêlées), garde les fichiers
Python (code, dépôt, chemin, licence) dans un parquet compact par fichier d'origine, puis efface le fichier d'origine.

Usage : python -I telecharger_python.py <dossier de sortie> <premier> <dernier> [pas]   (numéros 0 à 879, bornes incluses)
Aucun jeton n'est envoyé ; la révision est figée ; un fichier déjà traité est sauté.
"""
import os
import sys
import time

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO, REVISION = "codeparrot/github-code-clean", "c48d40f9e70f0196f8236901ee35807f7d6c44c0"
out_dir, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
step = int(sys.argv[4]) if len(sys.argv) > 4 else (1 if last >= first else -1)
raw_dir = os.path.join(out_dir, "origine")
os.makedirs(raw_dir, exist_ok=True)
for n in range(first, last + step, step):
    target = os.path.join(out_dir, f"python-{n:05d}.parquet")
    if os.path.exists(target):
        continue
    start = time.time()
    path = hf_hub_download(REPO, f"data/train-{n:05d}-of-00880.parquet", repo_type="dataset", revision=REVISION, local_dir=raw_dir, token=False)
    took, size = time.time() - start, os.path.getsize(path)
    rows, kept, langs = 0, [], {}
    f = pq.ParquetFile(path)
    for batch in f.iter_batches(batch_size=4000, columns=["code", "repo_name", "path", "language", "license"]):
        rows += batch.num_rows
        for lang, count in zip(*[x.to_pylist() for x in pc.value_counts(batch.column("language")).flatten()]):
            langs[lang] = langs.get(lang, 0) + count
        kept.append(pa.Table.from_batches([batch]).filter(pc.equal(batch.column("language"), "Python")).drop_columns(["language"]))
    table = pa.concat_tables(kept)
    pq.write_table(table, target + ".tmp", compression="zstd")
    os.replace(target + ".tmp", target)
    os.remove(path)
    top = ", ".join(f"{k} {v}" for k, v in sorted(langs.items(), key=lambda kv: -kv[1])[:4])
    print(f"{n:05d} : {size / 1e6:.0f} Mo en {took:.0f} s ({size / 1e6 / max(took, 1e-9):.1f} Mo/s), {rows} fichiers, {table.num_rows} Python gardés ({os.path.getsize(target) / 1e6:.1f} Mo) ; {top}", flush=True)
