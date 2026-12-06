"""Étude 54, passage à l'échelle : N candidats ordinaires + N candidats écrits avec contexte (variante retenue sur le
banc maison, out/nuit/variante.txt, 100 tirages) contre 2N − 1 candidats ordinaires, pour N = 11, 26, 51, et 101 si
la seconde centaine de tirages ordinaires existe (verifier_<banc>_k100_s1.jsonl, graine 1). Mesures et verdict fixés
avant les résultats (choix.txt) ; résultat dans out/evals/grand_comparaison_<bancs>.json et dans MLflow.

    python comparer_grand.py mbpp humaneval
"""

import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comparer_rag import (
    ROOT,
    ascii_name,
    ceiling,
    first,
    leaked,
    pairs,
    references,
    rows,
    sign_test,
)  # noqa: E402

SIZES = (11, 26, 51, 101)


def versus(a, b, ids):
    wins, losses = (
        sum(a[i] and not b[i] for i in ids),
        sum(b[i] and not a[i] for i in ids),
    )
    return {"gagnés": wins, "perdus": losses, "p": sign_test(wins, losses)}


def seconds(path):
    line = next(
        line for line in open(path, encoding="utf-8") if line.startswith("écriture :")
    )
    m = re.match(
        r"écriture : ([\d.]+) min pour (\d+) réponses gloutonnes et (\d+) tirages", line
    )
    return 60 * float(m.group(1)) / (int(m.group(2)) + int(m.group(3)))


def main(benches):
    variant = (
        open(os.path.join(ROOT, "out", "nuit", "variante.txt"), encoding="utf-8")
        .read()
        .strip()
    )
    report, totals = {"variante": variant}, {}
    # bancs qui ont leur seconde centaine de tirages ordinaires : les unions à N = 101 ne portent que sur eux
    report["seconde centaine"] = [b for b in benches if os.path.exists(os.path.join(ROOT, "out", "evals", f"verifier_{b}_k100_s1.jsonl"))]
    for bench in benches:
        stem = os.path.join(ROOT, "out", "evals", f"verifier_{bench}_")
        rag, base = rows(f"{stem}{variant}_k100.jsonl"), rows(f"{stem}k100.jsonl")
        more = (
            rows(f"{stem}k100_s1.jsonl")
            if os.path.exists(f"{stem}k100_s1.jsonl")
            else None
        )
        assert rag.keys() == base.keys(), bench
        refs = references(bench)
        leak = {
            i
            for i, r in rag.items()
            if any(leaked(c, refs[i]) for c in set(r["contexts"]))
        }
        clean = set(rag) - leak
        out = {
            "problèmes": len(rag),
            "fuite": sorted(leak),
            "secondes par réponse B": seconds(f"{stem}{variant}_k100.log"),
        }
        if more:
            out["secondes par réponse ordinaire (graine 1)"] = seconds(
                f"{stem}k100_s1.log"
            )
        ordinary = {
            i: pairs(base[i], 101) + (pairs(more[i], 101)[1:] if more else [])
            for i in rag
        }
        for n in SIZES:
            per = {
                "premier B": {i: first(pairs(rag[i], n)) for i in rag},
                "premier ordinaire": {i: first(ordinary[i][:n]) for i in rag},
                "plafond B": {i: ceiling(pairs(rag[i], n)) for i in rag},
                "plafond ordinaire": {i: ceiling(ordinary[i][:n]) for i in rag},
                "nouveaux (aucun juste parmi les ordinaires disponibles)": {
                    i: ceiling(pairs(rag[i], n)) and not ceiling(ordinary[i])
                    for i in rag
                },
            }
            # à nombre égal de candidats, sans union : ajouté après lecture de MBPP+ à 100 tirages, sans verdict
            versions = [("premier B", "premier ordinaire"), ("plafond B", "plafond ordinaire")]
            if 2 * n - 1 <= len(next(iter(ordinary.values()))):  # l'union demande 2N − 1 candidats ordinaires
                union = {i: ordinary[i][:n] + pairs(rag[i], n) for i in rag}
                same = {i: ordinary[i][: 2 * n - 1] for i in rag}
                per["premier union"] = {i: first(union[i]) for i in rag}
                per["premier autant d'ordinaires"] = {i: first(same[i]) for i in rag}
                per["plafond union"] = {i: ceiling(union[i]) for i in rag}
                per["plafond autant d'ordinaires"] = {i: ceiling(same[i]) for i in rag}
                versions = [("premier union", "premier autant d'ordinaires"), ("plafond union", "plafond autant d'ordinaires")] + versions
            for scope, ids in (("tous", set(rag)), ("hors fuite", clean)):
                block = {name: sum(bool(v[i]) for i in ids) for name, v in per.items()}
                for a, c in versions:
                    block[f"{a} contre {c}"] = versus(per[a], per[c], ids)
                    key = (n, scope, a, c)
                    totals[key] = [
                        x + y
                        for x, y in zip(
                            totals.get(key, [0, 0]),
                            (
                                block[f"{a} contre {c}"]["gagnés"],
                                block[f"{a} contre {c}"]["perdus"],
                            ),
                        )
                    ]
                out[f"N = {n}, {scope}"] = block
        report[bench] = out
    report["somme"] = {
        f"N = {n}, {s} : {a} contre {c}": {
            "gagnés": w,
            "perdus": l,
            "p": sign_test(w, l),
        }
        for (n, s, a, c), (w, l) in totals.items()
    }
    key = "N = 51, hors fuite : plafond union contre plafond autant d'ordinaires"
    system = "N = 51, hors fuite : premier union contre premier autant d'ordinaires"
    report["verdict"] = {
        "B complète à 100 candidats": report["somme"][key]["gagnés"]
        > report["somme"][key]["perdus"]
        and report["somme"][key]["p"] < 0.05,
        "le système gagne à 100 candidats": report["somme"][system]["gagnés"]
        > report["somme"][system]["perdus"]
        and report["somme"][system]["p"] < 0.05,
    }
    name = f"grand_comparaison_{'_'.join(benches)}"
    path = os.path.join(ROOT, "out", "evals", f"{name}.json")
    json.dump(report, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))

    from trainer.evolution import track, tracker
    from trainer.provenance import git_commit

    mlflow = tracker(
        "" if os.environ.get("GRAND_ESSAI") else "minimind-evolution",
        name,
        {"variant": variant, "benches": " ".join(benches)},
        {"git_commit": git_commit(), "fichiers": os.path.relpath(path, ROOT)},
    )
    metrics = {}
    for bench in benches:
        for block, values in report[bench].items():
            if not block.startswith("N = "):
                continue
            for k, v in values.items():
                if not isinstance(v, dict):
                    metrics[ascii_name(f"{bench} {block} {k}")] = v
        metrics[f"{bench}_fuite"] = len(report[bench]["fuite"])
        metrics[f"{bench}_secondes_par_reponse"] = report[bench][
            "secondes par réponse B"
        ]
    track(mlflow, "log_metrics", metrics)
    track(mlflow, "set_tags", {ascii_name(k): str(v) for k, v in report["verdict"].items()})
    track(mlflow, "end_run")


if __name__ == "__main__":
    main(sys.argv[1:])
