"""Étude 54 : le gain du banc maison vient-il de fonctions du même dépôt que le problème ? Dépôts des fonctions de
l'index : out/analyses/54/provenance.json (provenance.py). Un problème est « même dépôt » si l'une des fonctions de
ses contextes vient du dépôt du problème ; « autre dépôt » si toutes ses fonctions ont un dépôt connu, différent ;
sinon « provenance incomplète ». Processeur seul ; sortie : out/evals/meme_depot.json.

    python meme_depot.py rag2 spread1 hasard2
"""

import json
import os
import re
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comparer_rag import ROOT, ceiling, first, pairs, rows  # noqa: E402

warnings.filterwarnings("ignore")
prov = {int(k): set(v) for k, v in json.load(open(os.path.join(ROOT, "out", "analyses", "54", "provenance.json"))).items()}
functions = [json.loads(line) for line in open(os.path.join(ROOT, "dataset", "code", "voir", "fonctions.jsonl"), encoding="utf-8")]
by_name = {}
for n, f in enumerate(functions):
    by_name.setdefault(f["name"], []).append((n, (f["head"] + "\n" + "\n".join(f["body"])).rstrip()))
bench = {r["task_id"]: r for r in map(json.loads, open(os.path.join(ROOT, "dataset", "bancs", "corpus.jsonl"), encoding="utf-8"))}
base = rows(os.path.join(ROOT, "out", "evals", "verifier_corpus_k100.jsonl"))
report = {"fonctions de l'index avec dépôt retrouvé": len(prov), "fonctions de l'index": len(functions)}
for suffix in sys.argv[1:]:
    rag = rows(os.path.join(ROOT, "out", "evals", f"verifier_corpus_{suffix}.jsonl"))
    groups = {"même dépôt": [], "autre dépôt": [], "provenance incomplète": []}
    for i, r in rag.items():
        same = known = True
        same = False
        for context in set(r["contexts"]):
            for name in set(re.findall(r"^def (\w+)\(", context, re.M)):
                for n, src in by_name.get(name, []):
                    if src in context:
                        same |= bench[i]["repo"] in prov.get(n, ())
                        known &= n in prov
        groups["même dépôt" if same else "autre dépôt" if known else "provenance incomplète"].append(i)
    report[suffix] = {}
    for name, ids in groups.items():
        count = lambda f: sum(bool(f(i)) for i in ids)  # noqa: E731
        report[suffix][name] = {
            "problèmes": len(ids),
            "glouton B": count(lambda i: rag[i]["passed"][0]),
            "glouton ordinaire": count(lambda i: base[i]["passed"][0]),
            "premier B 11": count(lambda i: first(pairs(rag[i], 11))),
            "premier ordinaire 11": count(lambda i: first(pairs(base[i], 11))),
            "plafond B 11": count(lambda i: ceiling(pairs(rag[i], 11))),
            "plafond ordinaire 11": count(lambda i: ceiling(pairs(base[i], 11))),
            "plafond union 22": count(lambda i: ceiling(pairs(base[i], 11) + pairs(rag[i], 11))),
            "plafond ordinaire 21": count(lambda i: ceiling(pairs(base[i], 21))),
        }
        print(suffix, name, report[suffix][name])
json.dump(report, open(os.path.join(ROOT, "out", "evals", "meme_depot.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
