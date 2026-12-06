"""Étude 54 : l'expert écrit avec les 2 fonctions de l'index les plus proches devant l'énoncé (B), contre les tirages
ordinaires de l'étude 52. Mesures et verdict fixés avant les résultats (choix.txt) ; résultat dans
out/evals/<suffixe>_comparaison_<bancs>.json et dans MLflow (run du même nom).

    python comparer_rag.py rag2 mbpp humaneval      (lit out/evals/verifier_<banc>_rag2.{jsonl,log})
    python comparer_rag.py rag1 corpus
"""

import ast
import difflib
import json
import math
import os
import re
import sys
import unicodedata
import warnings

ROOT = "/data/projets/perso/minimind"
sys.path.insert(0, ROOT)
BENCHES = {"mbpp": "mbppplus.jsonl", "humaneval": "humanevalplus.jsonl", "corpus": "corpus.jsonl"}
NEAR = 0.9
warnings.filterwarnings("ignore", category=SyntaxWarning)  # échappements anciens de quelques solutions de référence


def rows(path):
    return {r["id"]: r for r in map(json.loads, open(path, encoding="utf-8"))}


def pairs(r, n):
    """(passe les exemples, juste) des n premiers candidats ; le glouton en premier."""
    return list(zip(r["examples_ok"][:n], r["passed"][:n]))


def first(cands):
    return next((right for ok, right in cands if ok), cands[0][1])


def ceiling(cands):
    return any(right for _, right in cands)


def functions(code):
    """Sources des fonctions de premier niveau, espaces réduits (comparaison de texte)."""
    tree = ast.parse(code)
    return [
        " ".join(ast.get_source_segment(code, node).split())
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    ]


def references(bench):
    out = {}
    for r in map(
        json.loads,
        open(os.path.join(ROOT, "dataset", "bancs", BENCHES[bench]), encoding="utf-8"),
    ):
        code = r["code"] if bench == "mbpp" else r["prompt"] + r["canonical_solution"]
        out[r["task_id"]] = functions(code)
    return out


def leaked(context, refs):
    return any(
        difflib.SequenceMatcher(None, f, g, autojunk=False).ratio() >= NEAR
        for f in functions(context)
        for g in refs
    )


def ascii_name(text):
    """Nom de métrique MLflow : lettres sans accent, chiffres, soulignés."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^0-9A-Za-z]+", "_", text).strip("_")


def sign_test(wins, losses):
    """Test du signe bilatéral sur les problèmes discordants."""
    n, k = wins + losses, min(wins, losses)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def minutes(bench, suffix):
    line = next(
        line
        for line in open(
            os.path.join(ROOT, "out", "evals", f"verifier_{bench}_{suffix}.log"),
            encoding="utf-8",
        )
        if line.startswith("écriture :")
    )
    m = re.match(
        r"écriture : ([\d.]+) min pour (\d+) réponses gloutonnes et (\d+) tirages", line
    )
    return float(m.group(1)), int(m.group(2)) + int(m.group(3))


def main(suffix, benches):
    report, totals = {}, {}
    for bench in benches:
        rag = rows(os.path.join(ROOT, "out", "evals", f"verifier_{bench}_{suffix}.jsonl"))
        base = rows(os.path.join(ROOT, "out", "evals", f"verifier_{bench}_k100.jsonl"))
        assert rag.keys() == base.keys(), bench
        refs = references(bench)
        leak = {i for i, r in rag.items() if any(leaked(c, refs[i]) for c in set(r.get("contexts") or [r["context"]]))}
        per = {}  # mesure -> {id: juste}
        for i in rag:
            b, o = rag[i], base[i]
            measures = {
                "glouton B": b["passed"][0],
                "glouton ordinaire": o["passed"][0],
                "premier B 11": first(pairs(b, 11)),
                "premier ordinaire 11": first(pairs(o, 11)),
                "plafond B 11": ceiling(pairs(b, 11)),
                "plafond ordinaire 11": ceiling(pairs(o, 11)),
                "plafond union 22": ceiling(pairs(o, 11) + pairs(b, 11)),
                "plafond ordinaire 21": ceiling(pairs(o, 21)),
                "premier union 22": first(pairs(o, 11) + pairs(b, 11)),
                "premier ordinaire 21": first(pairs(o, 21)),
                "nouveau (aucun juste parmi 101 ordinaires)": ceiling(pairs(b, 11))
                and not ceiling(pairs(o, 101)),
            }
            for name, value in measures.items():
                per.setdefault(name, {})[i] = bool(value)
        spent, written = minutes(bench, suffix)
        out = {
            "problèmes": len(rag),
            "fuite": sorted(leak),
            "secondes par réponse B": 60 * spent / written,
        }
        for scope, ids in (("tous", set(rag)), ("hors fuite", set(rag) - leak)):
            out[scope] = {name: sum(v[i] for i in ids) for name, v in per.items()}
            for a, c in (
                ("premier B 11", "premier ordinaire 11"),
                ("plafond union 22", "plafond ordinaire 21"),
            ):
                wins = sum(per[a][i] and not per[c][i] for i in ids)
                losses = sum(per[c][i] and not per[a][i] for i in ids)
                out[scope][f"{a} contre {c}"] = {
                    "gagnés": wins,
                    "perdus": losses,
                    "p": sign_test(wins, losses),
                }
                key = (scope, a, c)
                totals[key] = [
                    x + y for x, y in zip(totals.get(key, [0, 0]), (wins, losses))
                ]
        report[bench] = out
    report["somme"] = {
        f"{s} : {a} contre {c}": {"gagnés": w, "perdus": l, "p": sign_test(w, l)}
        for (s, a, c), (w, l) in totals.items()
    }
    verdict = report["somme"]
    report["verdict"] = {
        "B aide l'expert": verdict[
            "hors fuite : premier B 11 contre premier ordinaire 11"
        ]["gagnés"]
        > verdict["hors fuite : premier B 11 contre premier ordinaire 11"]["perdus"]
        and verdict["hors fuite : premier B 11 contre premier ordinaire 11"]["p"]
        < 0.05,
        "B complète les tirages": verdict[
            "hors fuite : plafond union 22 contre plafond ordinaire 21"
        ]["gagnés"]
        > verdict["hors fuite : plafond union 22 contre plafond ordinaire 21"]["perdus"]
        and verdict["hors fuite : plafond union 22 contre plafond ordinaire 21"]["p"]
        < 0.05,
    }
    stem = f"{suffix}_comparaison_{'_'.join(benches)}"
    path = os.path.join(ROOT, "out", "evals", f"{stem}.json")
    json.dump(report, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))

    from trainer.evolution import track, tracker
    from trainer.provenance import git_commit

    mlflow = tracker(
        "minimind-evolution",
        stem,
        {"suffix": suffix, "benches": " ".join(benches), "k": 10, "near": NEAR},
        {"git_commit": git_commit(), "fichiers": os.path.relpath(path, ROOT)},
    )
    metrics = {}
    for bench in benches:
        for scope in ("tous", "hors fuite"):
            for name, value in report[bench][scope].items():
                if isinstance(value, dict):
                    continue
                metrics[ascii_name(f"{bench} {scope} {name}")] = value
        metrics[f"{bench}_fuite"] = len(report[bench]["fuite"])
        metrics[f"{bench}_secondes_par_reponse"] = report[bench][
            "secondes par réponse B"
        ]
    track(mlflow, "log_metrics", metrics)
    track(mlflow, "set_tags", {ascii_name(k): str(v) for k, v in report["verdict"].items()})
    track(mlflow, "end_run")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
