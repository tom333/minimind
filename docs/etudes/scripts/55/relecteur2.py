"""Étude 55, tour 2 : réunir le vote (consensus fuzz domaine, fiche 53) et la note coder (log p(candidat | énoncé),
tour 1), sur les mêmes candidats, sans carte. Règles et verdict : choix.txt (tour 2).

    python relecteur2.py
"""

import importlib.util
import json
import math
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/data/projets/perso/minimind"
sys.path.insert(0, ROOT)
RULES = ["rangs", "masse", "mixte"]  # ordre = départage


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fiche53():
    """outputs, domain, accord, consensus de docs/etudes/scripts/53/juges.py, à l'identique."""
    src = open(
        os.path.join(ROOT, "docs", "etudes", "scripts", "53", "juges.py"),
        encoding="utf-8",
    ).read()
    names = {}
    code = "\n".join(
        re.findall(
            r"^def (?:outputs|domain|accord|consensus)\(.*?(?=^\S)", src, re.M | re.S
        )
    )
    exec(compile("import json\n" + code, "juges53", "exec"), names)
    return names


def consensus_scores(f53, row, keep):
    """La note de consensus de chaque candidat (formule de juges.consensus, qui ne rend que le meilleur)."""
    cands = row["candidates"]
    outs = [f53["outputs"](c, 40, row, keep) for c in cands]
    scores = []
    for c, mine in enumerate(outs):
        if mine is None:
            scores.append(-1)
            continue
        total = (cands[c]["count"] - 1) * len(mine)
        for d, other in enumerate(outs):
            if d != c and other is not None:
                total += cands[d]["count"] * sum(a == b for a, b in zip(mine, other))
        scores.append(total)
    return scores, outs


def logsumexp(values):
    top = max(values)
    return top + math.log(sum(math.exp(v - top) for v in values))


def choose(rule, f53, row, expert, coder):
    row = {**row, "candidates": expert}
    keep = f53["domain"](row)
    if rule == "consensus fuzz domaine":
        return f53["consensus"](row, keep=keep)
    if rule == "coder":
        return max(range(len(expert)), key=lambda c: (coder[c], -c))
    scores, outs = consensus_scores(f53, row, keep)
    if rule == "rangs":
        by_vote = sorted(range(len(expert)), key=lambda c: (-scores[c], c))
        by_coder = sorted(range(len(expert)), key=lambda c: (-coder[c], c))
        return min(
            range(len(expert)),
            key=lambda c: (by_vote.index(c) + by_coder.index(c), by_vote.index(c), c),
        )
    if rule == "masse":
        groups = {}
        for c, o in enumerate(outs):
            groups.setdefault(
                json.dumps(o) if o is not None else f"échec {c}", []
            ).append(c)
        best = max(
            groups.values(), key=lambda g: (logsumexp([coder[c] for c in g]), -g[0])
        )
        return max(best, key=lambda c: (coder[c], -c))
    total, top = logsumexp(coder), max(scores)
    return max(
        range(len(expert)),
        key=lambda c: (
            (scores[c] / top if top > 0 else 0.0) + math.exp(coder[c] - total),
            -c,
        ),
    )


def main():
    rel = load(os.path.join(HERE, "relecteur.py"), "relecteur")
    f53 = fiche53()
    rules = ["consensus fuzz domaine", "coder"] + RULES
    report, per = {}, {}
    for bench in ("corpus", "mbpp", "humaneval"):
        scores = json.load(
            open(
                os.path.join(ROOT, "out", "evals", f"relecteur_{bench}.json"),
                encoding="utf-8",
            )
        )["scores"]
        got = {rule: [] for rule in rules}
        for n, (row, _, expert) in enumerate(rel.candidates(bench)):
            for rule in rules:
                if not expert:
                    got[rule].append(bool(row["greedy"]))
                    continue
                coder = [scores[str(n)][str(c)]["coder"][0] for c in range(len(expert))]
                got[rule].append(
                    bool(expert[choose(rule, f53, row, expert, coder)]["right"])
                )
        per[bench] = got
        report[bench] = {rule: sum(v) for rule, v in got.items()}
        print(bench, report[bench], flush=True)
        if bench == "corpus":  # la règle se choisit ici, avant toute mesure publique
            kept = max(RULES, key=lambda r: (report["corpus"][r], -RULES.index(r)))
            note = f"{time.strftime('%Y-%m-%d %H:%M:%S')} tour 2, règle mêlée retenue sur le banc maison : {kept}\n"
            open(
                os.path.join(ROOT, "out", "nuit", "relecteur_choix.txt"),
                "a",
                encoding="utf-8",
            ).write(note)
            print(note, flush=True)

    def versus(a, b, benches):
        x, y = (
            [v for bench in benches for v in per[bench][a]],
            [v for bench in benches for v in per[bench][b]],
        )
        wins, losses = (
            sum(p and not q for p, q in zip(x, y)),
            sum(q and not p for p, q in zip(x, y)),
        )
        return {"gagnés": wins, "perdus": losses, "p": rel.sign_test(wins, losses)}

    report["règle retenue"] = kept
    for ref in ("consensus fuzz domaine", "coder"):
        report[f"banc maison : {kept} contre {ref}"] = versus(kept, ref, ["corpus"])
        report[f"somme publique : {kept} contre {ref}"] = versus(
            kept, ref, ["mbpp", "humaneval"]
        )
    vote, coder = (
        report[f"somme publique : {kept} contre consensus fuzz domaine"],
        report[f"somme publique : {kept} contre coder"],
    )
    report["verdict"] = {
        "le mélange bat le vote": vote["gagnés"] > vote["perdus"] and vote["p"] < 0.05,
        "le mélange bat coder": coder["gagnés"] > coder["perdus"] and coder["p"] < 0.05,
    }
    path = os.path.join(ROOT, "out", "evals", "relecteur2_comparaison.json")
    json.dump(report, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))

    from trainer.evolution import track, tracker
    from trainer.provenance import git_commit

    mlflow = tracker(
        "minimind-evolution",
        "relecteur2_comparaison",
        {"rules": ", ".join(RULES), "kept": kept},
        {"git_commit": git_commit(), "fichiers": os.path.relpath(path, ROOT)},
    )
    metrics = {
        re.sub(r"[^0-9A-Za-z]+", "_", f"{bench} {rule}").strip("_"): value
        for bench in ("corpus", "mbpp", "humaneval")
        for rule, value in report[bench].items()
    }
    track(mlflow, "log_metrics", metrics)
    track(
        mlflow,
        "set_tags",
        {
            "melange_bat_le_vote": str(report["verdict"]["le mélange bat le vote"]),
            "melange_bat_coder": str(report["verdict"]["le mélange bat coder"]),
        },
    )
    track(mlflow, "end_run")


if __name__ == "__main__":
    main()
