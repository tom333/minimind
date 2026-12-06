"""Étude 54 : dépôt d'origine des fonctions de l'index de la fiche 48 (dataset/code/voir/fonctions.jsonl, sans
provenance), retrouvé dans les fichiers d'origine 0 à 79 (dataset/code/brut/Python-all/partial-train) : une fonction
vient d'un dépôt si un de ses fichiers contient sa ligne « def » et tout son corps, retraits ignorés (les méthodes
sont désindentées dans l'index). Sortie :
out/analyses/54/provenance.json (rang dans l'index -> dépôts, 5 au plus). Processeur seul.

    python provenance.py
"""

import glob
import json
import os
import re
import sys

import pyarrow.parquet as pq

ROOT = "/data/projets/perso/minimind"
functions = [json.loads(line) for line in open(os.path.join(ROOT, "dataset", "code", "voir", "fonctions.jsonl"), encoding="utf-8")]
by_name = {}


def flat(text):
    return "\n".join(line.strip() for line in text.split("\n") if line.strip())


for n, f in enumerate(functions):
    header = [line for line in f["head"].split("\n") if line.startswith("def ")][-1]
    by_name.setdefault(f["name"], []).append((n, header.strip(), flat("\n".join(f["body"]))))
found = {}
files = sorted(glob.glob(os.path.join(ROOT, "dataset", "code", "brut", "Python-all", "partial-train", "*.parquet")))
for path in files:
    table = pq.ParquetFile(path)
    for group in range(table.metadata.num_row_groups):
        rows = table.read_row_group(group, columns=["code", "repo_name"]).to_pydict()
        for code, repo in zip(rows["code"], rows["repo_name"]):
            names = set(re.findall(r"^[ \t]*def (\w+)\(", code, re.M)) & by_name.keys()
            text = flat(code) if names else ""
            for name in names:
                for n, header, body in by_name[name]:
                    if len(found.get(n, ())) < 5 and header in text and body in text:
                        found.setdefault(n, [])
                        if repo not in found[n]:
                            found[n].append(repo)
    print(os.path.basename(path), "fonctions retrouvées :", len(found), "/", len(functions), flush=True)
json.dump({str(n): repos for n, repos in found.items()}, open(os.path.join(ROOT, "out", "analyses", "54", "provenance.json"), "w"))
print("fini", len(found), file=sys.stderr)
