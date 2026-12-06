"""Étude 56 : deux experts qui communiquent. L'expert code écrit (glouton et 10 premiers tirages des passes à 100
tirages, fiches 52 et 53) ; Python exécute les exemples de l'énoncé ; la lignée « corriger 2 » de la fiche 50 répare
chaque brouillon qui échoue, dans le format qu'elle a appris (corpus/taches.py, fix) : version boguée, premier appel
qui échoue et ce qu'il rend, tête de la version juste. Témoin : l'expert de départ dans le rôle du correcteur, mêmes
invites. Une réparation tirée (T 0,8, top-p 0,95) par brouillon distinct. Mesures et verdict : choix.txt.

    python reparer.py corpus|mbpp|humaneval     (carte puis bac à sable : out/evals/reparer_<banc>.{jsonl,json})
    python reparer.py bilan                     (processeur : out/evals/reparer_comparaison.json)
"""

import ast
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = "/data/projets/perso/minimind"
sys.path.insert(0, ROOT)
WRITERS = {
    "corriger": os.path.join(ROOT, "out", "evolution", "niches_s1_temoin2_1024.pth"),
    "expert": None,
}
FIRST = (
    11  # le glouton et les 10 premiers tirages : le système ordinaire à 11 candidats
)
LIMIT = int(
    os.environ.get("REPARER_LIMIT", 0)
)  # essais à blanc : premiers problèmes seulement, sans MLflow
DEVICE = os.environ.get("REPARER_DEVICE", "cuda")


def problems(bench):
    """id (texte) -> (tête exécutée avant l'énoncé, énoncé donné à l'expert, tests cachés), comme trainer/verifier.py."""
    if bench == "mbpp":
        from trainer.reecriture import practice

        return {
            str(it["task_id"]): (it["head"], it["prompt"].rstrip(), it["test"])
            for half in "AB"
            for it in practice(half)
        }
    out = {}
    name = {"corpus": "corpus.jsonl", "humaneval": "humanevalplus.jsonl"}[bench]
    for r in map(
        json.loads, open(os.path.join(ROOT, "dataset", "bancs", name), encoding="utf-8")
    ):
        test = r["test"] + (
            f"\ncheck({r['entry_point']})\n" if bench == "humaneval" else ""
        )
        out[str(r["task_id"])] = ("", r["prompt"].rstrip(), test)
    return out


def calls(checks):
    """(appel, valeur attendue) des vérifications de l'énoncé : « assert _eq(a, b) » ou « assert a == b »."""
    out = []
    for check in checks:
        test = ast.parse(check).body[0].test
        if (
            isinstance(test, ast.Call)
            and getattr(test.func, "id", "") == "_eq"
            and len(test.args) == 2
        ):
            out.append((ast.unparse(test.args[0]), ast.unparse(test.args[1])))
        elif (
            isinstance(test, ast.Compare)
            and len(test.ops) == 1
            and isinstance(test.ops[0], ast.Eq)
        ):
            out.append((ast.unparse(test.left), ast.unparse(test.comparators[0])))
    return out


def feedback(seen, pairs):
    """Le message de corpus/taches.py (fix) pour le premier appel qui échoue ; None si aucun."""
    for (call, want), got in zip(pairs, seen):
        if not got["ok"]:
            if "error" in got:
                return f"{call} raises {got['error']} instead of returning {want}"
            return f"{call} returns {got['got'][:80]}{'...' * (len(got['got']) > 80)} instead of {want}"
    return None


def observe(programs, workers=4, size=200):
    from trainer.bac_a_sable import run_outputs

    chunks = [programs[i : i + size] for i in range(0, len(programs), size)]
    with ThreadPoolExecutor(workers) as pool:
        return [o for part in pool.map(run_outputs, chunks) for o in part]


def first(cands):
    return next((right for ok, right in cands if ok), cands[0][1])


def ceiling(cands):
    return any(right for _, right in cands)


def sign_test(wins, losses):
    n, k = wins + losses, min(wins, losses)
    return (
        1.0
        if n == 0
        else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
    )


def versus(a, b):
    wins, losses = (
        sum(x and not y for x, y in zip(a, b)),
        sum(y and not x for x, y in zip(a, b)),
    )
    return {"gagnés": wins, "perdus": losses, "p": sign_test(wins, losses)}


def measures(rows):
    """Par correcteur : union (11 ordinaires + réparations) contre autant de candidats ordinaires, problème par problème."""
    out, per = {}, {}
    for name in WRITERS:
        union_first, base_first, union_top, base_top, new = [], [], [], [], []
        for r in rows:
            fixed = list(zip(r[name]["examples_ok"], r[name]["passed"]))
            ordinary = list(zip(r["examples_ok"], r["passed"]))
            union, base = ordinary[:FIRST] + fixed, ordinary[: FIRST + len(fixed)]
            union_first.append(first(union))
            base_first.append(first(base))
            union_top.append(ceiling(union))
            base_top.append(ceiling(base))
            new.append(ceiling(fixed) and not ceiling(ordinary))
        repairs = [
            x
            for r in rows
            for x in zip(r[name]["examples_ok"], r[name]["passed"], r[name]["same"])
        ]
        per[name] = {
            "premier": union_first,
            "premier ordinaire": base_first,
            "plafond": union_top,
            "plafond ordinaire": base_top,
        }
        out[name] = {
            "réparations": len(repairs),
            "passent les exemples": sum(ok for ok, _, _ in repairs),
            "justes": sum(right for _, right, _ in repairs),
            "identiques au brouillon": sum(same for _, _, same in repairs),
            "premier ordinaire 11": sum(
                first(list(zip(r["examples_ok"], r["passed"]))[:FIRST]) for r in rows
            ),
            "premier union": sum(union_first),
            "premier ordinaire, autant de candidats": sum(base_first),
            "plafond union": sum(union_top),
            "plafond ordinaire, autant de candidats": sum(base_top),
            "nouveaux (aucun juste parmi 101 ordinaires)": sum(new),
            "premier : union contre ordinaire": versus(union_first, base_first),
            "plafond : union contre ordinaire": versus(union_top, base_top),
        }
    out["premier : corriger contre expert"] = versus(
        per["corriger"]["premier"], per["expert"]["premier"]
    )
    return out, per


def reparer(bench):
    import torch

    from corpus.taches import PROBE
    from trainer.evolution import track, tracker, write
    from trainer.provenance import git_commit
    from trainer.reecriture import load_expert
    from trainer.verifier import EQ, run_chunks

    start = time.time()
    probs = problems(bench)
    rows = [
        json.loads(line)
        for line in open(
            os.path.join(ROOT, "out", "evals", f"verifier_{bench}_k100.jsonl"),
            encoding="utf-8",
        )
    ]
    rows = rows[:LIMIT] if LIMIT else rows
    jobs = []  # (rang du problème, rang du brouillon, appels de l'énoncé)
    for n, r in enumerate(rows):
        pairs, seen = calls(r["checks"]), set()
        for j in range(FIRST if pairs else 0):
            if not r["examples_ok"][j] and r["candidates"][j] not in seen:
                seen.add(r["candidates"][j])
                jobs.append((n, j, pairs))

    def program(n, j):
        head, prompt, _ = probs[str(rows[n]["id"])]
        return head + prompt + rows[n]["candidates"][j]

    # 1. ce que rend chaque brouillon sur les appels de l'énoncé (bac à sable)
    observed = observe(
        [
            program(n, j) + "\n" + EQ + f"TESTS = {pairs!r}\n" + PROBE
            for n, j, pairs in jobs
        ]
    )
    todo, skipped = [], 0
    for (n, j, pairs), out in zip(jobs, observed):
        message = None
        if out is None:
            try:
                ast.parse(program(n, j))
            except SyntaxError:
                message = f"{pairs[0][0]} raises SyntaxError instead of returning {pairs[0][1]}"
        else:
            try:
                message = feedback(json.loads(out), pairs)
            except ValueError:
                pass
        if message:
            todo.append((n, j, message))
        else:
            skipped += 1
    # 2. chaque correcteur tire une réparation par brouillon
    prompts = []
    for n, j, message in todo:
        statement = probs[str(rows[n]["id"])][1].lstrip("\n")
        prompts.append(
            f"# Buggy version\n{statement}{rows[n]['candidates'][j].rstrip()}\n\n# {message}\n\n# Fixed version\n{statement}"
        )
    repairs, minutes = {}, {}
    for name, path in WRITERS.items():
        model, tok = load_expert(DEVICE, path) if path else load_expert(DEVICE)
        began = time.time()
        torch.manual_seed(0)
        dtype = torch.bfloat16 if DEVICE.startswith("cuda") else torch.float32
        repairs[name] = write(model, tok, prompts, 256, DEVICE, 96, dtype, 0.8)  # tirée comme un candidat ordinaire
        minutes[name] = (time.time() - began) / 60
        del model
        if DEVICE.startswith("cuda"):
            torch.cuda.empty_cache()
        print(
            f"{bench} {name} : {len(prompts)} réparations écrites en {minutes[name]:.2f} min",
            flush=True,
        )
    # 3. exemples de l'énoncé, puis tests cachés pour celles qui passent
    for r in rows:
        r["drafts"], r["messages"] = [], []
        for name in WRITERS:
            r[name] = {"repairs": [], "examples_ok": [], "passed": [], "same": []}
    for name in WRITERS:
        full = [
            probs[str(rows[n]["id"])][0] + probs[str(rows[n]["id"])][1] + text
            for (n, _, _), text in zip(todo, repairs[name])
        ]
        ok = run_chunks(
            [
                p + "\n" + EQ + "\n".join(rows[n]["checks"]) + "\n"
                for p, (n, _, _) in zip(full, todo)
            ],
            5,
            workers=4,
        )
        hidden = [i for i, good in enumerate(ok) if good]
        right = dict(
            zip(
                hidden,
                run_chunks(
                    [
                        full[i] + "\n\n" + probs[str(rows[todo[i][0]]["id"])][2]
                        for i in hidden
                    ],
                    20,
                    workers=4,
                ),
            )
        )
        for i, ((n, j, message), text) in enumerate(zip(todo, repairs[name])):
            r = rows[n]
            r[name]["repairs"].append(text)
            r[name]["examples_ok"].append(bool(ok[i]))
            r[name]["passed"].append(bool(right.get(i, False)))
            r[name]["same"].append(text.strip() == r["candidates"][j].strip())
            if name == "corriger":
                r["drafts"].append(j)
                r["messages"].append(message)
    result, _ = measures(rows)
    result |= {
        "problèmes": len(rows),
        "brouillons": len(jobs),
        "sans message": skipped,
        "minutes d'écriture": minutes,
        "minutes": (time.time() - start) / 60,
    }
    stem = os.path.join(ROOT, "out", "evals", f"reparer_{bench}")
    with open(stem + ".jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(
                json.dumps(
                    {k: r[k] for k in ("id", "drafts", "messages", *WRITERS)},
                    ensure_ascii=False,
                )
                + "\n"
            )
    json.dump(
        result,
        open(stem + ".json", "w", encoding="utf-8"),
        ensure_ascii=False,
        indent=1,
    )
    print(json.dumps(result, ensure_ascii=False, indent=1), flush=True)
    mlflow = tracker(
        "" if LIMIT else "minimind-evolution",
        f"reparer_{bench}",
        {
            "bench": bench,
            "first": FIRST,
            "fixer": os.path.basename(WRITERS["corriger"]),
        },
        {
            "git_commit": git_commit(),
            "fichiers": os.path.relpath(stem + ".jsonl", ROOT),
        },
    )
    metrics = {
        "problems": len(rows),
        "drafts": len(jobs),
        "skipped": skipped,
        "minutes": result["minutes"],
    }
    for name, key in (("corriger", "fixer"), ("expert", "control")):
        m = result[name]
        metrics |= {
            f"{key}_repairs": m["réparations"],
            f"{key}_pass_examples": m["passent les exemples"],
            f"{key}_right": m["justes"],
            f"{key}_same_as_draft": m["identiques au brouillon"],
            f"{key}_first_union": m["premier union"],
            f"{key}_first_ordinary_same_count": m[
                "premier ordinaire, autant de candidats"
            ],
            f"{key}_ceiling_union": m["plafond union"],
            f"{key}_ceiling_ordinary_same_count": m[
                "plafond ordinaire, autant de candidats"
            ],
            f"{key}_new": m["nouveaux (aucun juste parmi 101 ordinaires)"],
            f"{key}_writing_minutes": minutes[name],
        }
    track(mlflow, "log_metrics", metrics)
    track(mlflow, "end_run")


def bilan():
    from trainer.evolution import track, tracker
    from trainer.provenance import git_commit

    report, public = {}, {name: {} for name in WRITERS}
    for bench in ("corpus", "mbpp", "humaneval"):
        path = os.path.join(ROOT, "out", "evals", f"reparer_{bench}.jsonl")
        if not os.path.exists(path):
            continue
        base = {
            str(r["id"]): r
            for r in map(
                json.loads,
                open(
                    os.path.join(ROOT, "out", "evals", f"verifier_{bench}_k100.jsonl"),
                    encoding="utf-8",
                ),
            )
        }
        rows = [
            base[str(r["id"])] | r
            for r in map(json.loads, open(path, encoding="utf-8"))
        ]
        report[bench], per = measures(rows)
        if bench != "corpus":
            for name in WRITERS:
                for key, values in per[name].items():
                    public[name].setdefault(key, []).extend(values)
    helps = versus(
        public["corriger"]["premier"], public["corriger"]["premier ordinaire"]
    )
    special = versus(public["corriger"]["premier"], public["expert"]["premier"])
    report["somme publique"] = {
        "premier : union (corriger) contre ordinaire": helps,
        "plafond : union (corriger) contre ordinaire": versus(
            public["corriger"]["plafond"], public["corriger"]["plafond ordinaire"]
        ),
        "premier : union (expert en correcteur) contre ordinaire": versus(
            public["expert"]["premier"], public["expert"]["premier ordinaire"]
        ),
        "premier : corriger contre expert en correcteur": special,
    }
    report["verdict"] = {
        "la réparation aide": helps["gagnés"] > helps["perdus"] and helps["p"] < 0.05,
        "le spécialiste compte": special["gagnés"] > special["perdus"]
        and special["p"] < 0.05,
    }
    path = os.path.join(ROOT, "out", "evals", "reparer_comparaison.json")
    json.dump(report, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    mlflow = tracker(
        "" if LIMIT else "minimind-evolution",
        "reparer_comparaison",
        {"first": FIRST},
        {"git_commit": git_commit(), "fichiers": os.path.relpath(path, ROOT)},
    )
    track(
        mlflow,
        "log_metrics",
        {
            "public_first_wins": helps["gagnés"],
            "public_first_losses": helps["perdus"],
            "public_first_p": helps["p"],
            "specialist_wins": special["gagnés"],
            "specialist_losses": special["perdus"],
            "specialist_p": special["p"],
        },
    )
    track(mlflow, "set_tags", {"reparation_aide": str(report["verdict"]["la réparation aide"]), "specialiste_compte": str(report["verdict"]["le spécialiste compte"])})
    track(mlflow, "end_run")


if __name__ == "__main__":
    bilan() if sys.argv[1] == "bilan" else reparer(sys.argv[1])
