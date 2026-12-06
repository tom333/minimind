"""Étude 54, le système complet : les candidats ordinaires et les candidats écrits avec contexte réunis, puis un juge
qui ne voit pas les tests cachés. Juges : « premier » (premier candidat qui passe les exemples, ordinaires d'abord) et
« coder », la règle retenue sur le banc maison à l'étude 55 : parmi les candidats qui passent les exemples, celui
que l'expert juge le plus probable sachant l'énoncé seul, log p(candidat | énoncé), sans contexte pour tous.
Configurations : 101 ordinaires ; 51 + 51 ; 201 ordinaires (graines 0 et 1) ; 101 + 101. Choix.txt fixe le verdict.

    python systeme_union.py noter mbpp humaneval   (carte : out/evals/coder_<banc>.json)
    python systeme_union.py juger mbpp humaneval   (processeur : out/evals/systeme_union_<bancs>.json)
"""

import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from comparer_rag import ROOT, rows, sign_test  # noqa: E402

LIMIT = int(
    os.environ.get("SYSTEME_LIMIT", 0)
)  # essais à blanc : premiers problèmes, sans MLflow
DEVICE = os.environ.get("SYSTEME_DEVICE", "cuda")


def relecteur():
    spec = importlib.util.spec_from_file_location(
        "relecteur", os.path.join(HERE, "..", "55", "relecteur.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def runs(bench):
    """(ordinaires graine 0, ordinaires graine 1 ou None, avec contexte) : lignes par identifiant."""
    variant = (
        open(os.path.join(ROOT, "out", "nuit", "variante.txt"), encoding="utf-8")
        .read()
        .strip()
    )
    stem = os.path.join(ROOT, "out", "evals", f"verifier_{bench}_")
    more = (
        rows(f"{stem}k100_s1.jsonl") if os.path.exists(f"{stem}k100_s1.jsonl") else None
    )
    return rows(f"{stem}k100.jsonl"), more, rows(f"{stem}{variant}_k100.jsonl")


def noter(benches):
    from trainer.reecriture import load_expert

    rel = relecteur()
    model, tok = load_expert(DEVICE)
    for bench in benches:
        base, more, rag = runs(bench)
        prompts = rel.prompts(bench)
        ids = list(base)[:LIMIT] if LIMIT else list(base)
        pairs, where = [], []
        for i in ids:
            texts = dict.fromkeys(
                c
                for run in (base, more, rag)
                if run
                for c, ok in zip(run[i]["candidates"], run[i]["examples_ok"])
                if ok
            )
            for text in texts:
                pairs.append((prompts[str(i)], text))
                where.append((str(i), text))
        scores = {}
        for (i, text), (logp, _) in zip(where, rel.logprobs(model, tok, pairs, DEVICE)):
            scores.setdefault(i, {})[text] = logp
        json.dump(
            scores,
            open(
                os.path.join(ROOT, "out", "evals", f"coder_{bench}.json"),
                "w",
                encoding="utf-8",
            ),
        )
        print(f"{bench} : {len(pairs)} candidats notés", flush=True)


def pick(cands, scores, rule):
    """Le candidat rendu parmi (texte, passe les exemples, juste) : son « juste » ; aucun ne passe : le glouton."""
    passing = [c for c in cands if c[1]]
    if not passing:
        return cands[0][2]
    if rule == "premier":
        return passing[0][2]
    return max(passing, key=lambda c: scores[c[0]])[
        2
    ]  # max garde le premier en cas d'égalité


def juger(benches):
    from trainer.evolution import track, tracker
    from trainer.provenance import git_commit

    report, per = {}, {}
    for bench in benches:
        base, more, rag = runs(bench)
        scores = json.load(
            open(
                os.path.join(ROOT, "out", "evals", f"coder_{bench}.json"),
                encoding="utf-8",
            )
        )
        ids = list(base)[:LIMIT] if LIMIT else list(base)
        cands = lambda run, i, lo, hi: list(
            zip(
                run[i]["candidates"][lo:hi],
                run[i]["examples_ok"][lo:hi],
                run[i]["passed"][lo:hi],
            )
        )  # noqa: E731
        configs = {
            "101 ordinaires": lambda i: cands(base, i, 0, 101),
            "51 + 51": lambda i: cands(base, i, 0, 51) + cands(rag, i, 0, 51),
            # ajouté après lecture de MBPP+ à 100 tirages (« premier » : 114 avec contexte, 100 sans), sans verdict
            "101 avec contexte": lambda i: cands(rag, i, 0, 101),
        }
        if more:
            configs["201 ordinaires"] = lambda i: (
                cands(base, i, 0, 101) + cands(more, i, 1, 101)
            )
            configs["101 + 101"] = lambda i: (
                cands(base, i, 0, 101) + cands(rag, i, 0, 101)
            )
        out = {}
        for name, build in configs.items():
            for rule in ("premier", "coder"):
                got = [bool(pick(build(i), scores.get(str(i), {}), rule)) for i in ids]
                per.setdefault((name, rule), {})[bench] = got
                out[f"{name}, {rule}"] = sum(got)
            out[f"{name}, plafond"] = sum(any(c[2] for c in build(i)) for i in ids)
        report[bench] = out
        print(bench, out, flush=True)

    def versus(a, b):
        shared = [bench for bench in per[a] if bench in per[b]]  # la seconde centaine peut manquer sur un banc
        x, y = ([v for bench in shared for v in per[key][bench]] for key in (a, b))
        wins, losses = (
            sum(p and not q for p, q in zip(x, y)),
            sum(q and not p for p, q in zip(x, y)),
        )
        return {"gagnés": wins, "perdus": losses, "p": sign_test(wins, losses)}

    report["somme"] = {
        "51 + 51 contre 101 ordinaires, coder": versus(
            ("51 + 51", "coder"), ("101 ordinaires", "coder")
        )
    }
    for rule in ("premier", "coder"):
        report["somme"][f"101 avec contexte contre 101 ordinaires, {rule}"] = versus(
            ("101 avec contexte", rule), ("101 ordinaires", rule)
        )
    report["somme"]["51 + 51 contre 101 ordinaires, premier"] = versus(
        ("51 + 51", "premier"), ("101 ordinaires", "premier")
    )
    if ("101 + 101", "coder") in per:
        report["seconde centaine"] = list(per[("101 + 101", "coder")])  # bancs des comparaisons à 200 candidats
        report["somme"]["101 + 101 contre 201 ordinaires, coder"] = versus(
            ("101 + 101", "coder"), ("201 ordinaires", "coder")
        )
        report["somme"]["201 ordinaires contre 101 ordinaires, coder"] = versus(
            ("201 ordinaires", "coder"), ("101 ordinaires", "coder")
        )
    main = report["somme"]["51 + 51 contre 101 ordinaires, coder"]
    report["verdict"] = {
        "le système gagne avec le juge coder, à 100 candidats": main["gagnés"]
        > main["perdus"]
        and main["p"] < 0.05
    }
    stem = f"systeme_union_{'_'.join(benches)}"
    path = os.path.join(ROOT, "out", "evals", f"{stem}.json")
    json.dump(report, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    mlflow = tracker(
        "" if LIMIT else "minimind-evolution",
        stem,
        {"benches": " ".join(benches)},
        {"git_commit": git_commit(), "fichiers": os.path.relpath(path, ROOT)},
    )
    names = {
        "101 ordinaires": "ord101",
        "51 + 51": "union51",
        "101 avec contexte": "ctx101",
        "201 ordinaires": "ord201",
        "101 + 101": "union101",
        "premier": "first",
        "coder": "coder",
        "plafond": "ceiling",
    }
    metrics = {}
    for bench in benches:
        for key, value in report[bench].items():
            config, rule = key.split(", ")
            metrics[f"{bench}_{names[config]}_{names[rule]}"] = value
    track(mlflow, "log_metrics", metrics)
    track(mlflow, "set_tags", {"systeme_gagne_avec_coder_a_100": str(next(iter(report["verdict"].values())))})
    track(mlflow, "end_run")


if __name__ == "__main__":
    (noter if sys.argv[1] == "noter" else juger)(sys.argv[2:])
