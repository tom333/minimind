"""Étude 57, lecture après coup, sans verdict : ce que le TTT change à l'écriture selon la ressemblance à la solution
de référence du plus proche des voisins appris (difflib, espaces réduits). Banc maison : ressemblances notées par
`ttt.py mesurer` ; MBPP+ : voisins recalculés comme à l'écriture (même index, mêmes filtres).

    python proximite.py     (processeur, 1 min ; out/evals/ttt_proximite.json)
"""

import difflib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ttt  # noqa: E402
from comparer_rag import ascii_name, rows  # noqa: E402

SLICES = {"< 0,3": (0.0, 0.3), "0,3 à 0,5": (0.3, 0.5), "0,5 et plus": (0.5, 2.0)}


def table(ids, close, bench):
    run, base = rows(os.path.join(ttt.EVALS, f"verifier_{bench}_ttt.jsonl")), rows(os.path.join(ttt.EVALS, f"verifier_{bench}_k100.jsonl"))
    out = {}
    for label, (lo, hi) in SLICES.items():
        idx = [i for i, s in zip(ids, close) if lo <= s < hi]
        out[label] = {"problèmes": len(idx)} | {
            f"{name}, {who}": value
            for who, r in (("TTT", run), ("ordinaire", base))
            for name, value in (
                ("glouton", sum(bool(r[i]["passed"][0]) for i in idx)),
                ("plafond 51", sum(any(r[i]["passed"][:51]) for i in idx)),
                ("tirages justes (10 premiers)", sum(sum(r[i]["passed"][1:11]) for i in idx)),
            )
        }
    return out


def main():
    from transformers import AutoTokenizer

    report = {}
    measure = json.load(open(os.path.join(ttt.EVALS, "ttt_mesure.json"), encoding="utf-8"))
    house = [p["task_id"] for _, p in ttt.problems(ttt.TEST)]
    report["corpus"] = table(house, measure["ressemblance du voisin le plus proche"], "corpus")
    tok = AutoTokenizer.from_pretrained(os.path.join(ttt.ROOT, "dataset", "code", "tokenizer_fr65_16k_code"))
    probs = ttt.public("mbpp")
    index = next(iter(rows(os.path.join(ttt.EVALS, "verifier_mbpp_ttt.jsonl")).values()))["index"]
    close = [
        max((difflib.SequenceMatcher(None, ttt.flat(f), g, autojunk=False).ratio() for f in found for g in p["references"]), default=0.0)
        for (_, p), (found, _) in zip(probs, ttt.neighbors(index, tok, probs))
    ]
    report["mbpp"] = table([p["task_id"] for _, p in probs], close, "mbpp")
    path = os.path.join(ttt.EVALS, "ttt_proximite.json")
    json.dump(report, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    metrics = {ascii_name(f"{bench} {label} {k}"): v for bench, slices in report.items() for label, values in slices.items() for k, v in values.items()}
    ttt.track_run("ttt_proximite", {"benches": "corpus mbpp", "index_mbpp": index}, metrics, None, path)


if __name__ == "__main__":
    main()
