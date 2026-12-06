"""DS-1000 (Lai et al. 2022 ; version simplifiée xlangai/DS-1000, téléchargée le 7 décembre 2026) : questions réelles
posées sur StackOverflow en analyse de données, chacune avec son contexte de test. Gardés : pandas et numpy (le bac à
sable n'a ni sklearn, ni matplotlib, ni scipy, ni torch, ni tensorflow), et parmi eux les 439 problèmes dont la
solution de référence passe dans le bac à sable (ds1000_valides.json : le banc est écrit pour pandas 1.5.3 et
numpy 1.26.4, le bac à sable a pandas 3.1 et numpy 2.5 ; 47 références pandas et 25 numpy y échouent). Invite
officielle (elle finit par « BEGIN SOLUTION <code> »), écriture arrêtée à « </code> ». Banc public : mesure finale
seulement, il ne choisit rien.

    python ds1000.py ecrire <nom> [poids.pth]   (carte : réponse gloutonne et 10 tirages, T 0,8, top-p 0,95, 256 tokens)
    python ds1000.py noter <nom>                (bac à sable, sans carte : out/evals/ds1000_<nom>.json, run MLflow)
"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/data/projets/perso/minimind"
sys.path.insert(0, ROOT)

DATA = os.path.join(ROOT, "dataset", "ds1000", "test.jsonl")
EVALS = os.environ.get("DS1000_EVALS", os.path.join(ROOT, "out", "evals"))  # essais à blanc : un autre dossier, sans MLflow
TRIAL = "DS1000_EVALS" in os.environ
LIMIT = int(os.environ.get("DS1000_LIMIT", 0))
DEVICE = os.environ.get("DS1000_DEVICE", "cuda")
K = 10
STOPS = ["</code>", "END SOLUTION", "\n```"]
CONTAINERS = 6


def problems():
    keep = set(json.load(open(os.path.join(HERE, "ds1000_valides.json"))))
    rows = [json.loads(line) for line in open(DATA, encoding="utf-8")]
    rows = [r for r in rows if r["metadata"]["problem_id"] in keep]
    return rows[:LIMIT] if LIMIT else rows


def cut(text):
    ends = [text.find(s) for s in STOPS if s in text]
    return text[: min(ends)] if ends else text


def program(r, code):
    """Le test officiel : la solution insérée dans le contexte d'exécution, comparée à la réponse attendue."""
    ctx = r["code_context"]
    return ctx + f"\ncode = {code!r}\ntest_execution(code)\n" + ("test_string(code)\n" if "test_string(" in ctx else "")


def ecrire(name, weights=""):
    import torch

    from trainer import evolution
    from trainer.reecriture import load_expert

    evolution.STOPS, evolution.cut = STOPS, cut  # write s'arrête aux marques de DS-1000, pas à la fin d'une fonction
    model, tok = load_expert(DEVICE, weights) if weights else load_expert(DEVICE)
    rows = problems()
    prompts = [r["prompt"] for r in rows]
    start = time.time()
    greedy = evolution.write(model, tok, prompts, 256, DEVICE, 96, torch.bfloat16)
    drawn = evolution.write(model, tok, [p for p in prompts for _ in range(K)], 256, DEVICE, 96, torch.bfloat16, 0.8)
    minutes = (time.time() - start) / 60
    with open(os.path.join(EVALS, f"ds1000_{name}.jsonl"), "w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            cands = [greedy[i]] + drawn[K * i : K * (i + 1)]
            f.write(json.dumps({"id": r["metadata"]["problem_id"], "library": r["metadata"]["library"], "candidates": cands}) + "\n")
    print(f"écriture : {minutes:.1f} min pour {len(rows)} réponses gloutonnes et {K * len(rows)} tirages", flush=True)


def noter(name):
    from trainer.bac_a_sable import run_programs
    from trainer.evolution import track, tracker
    from trainer.provenance import git_commit

    by_id = {r["metadata"]["problem_id"]: r for r in problems()}
    written = [json.loads(line) for line in open(os.path.join(EVALS, f"ds1000_{name}.jsonl"), encoding="utf-8")]
    programs = [program(by_id[w["id"]], c) for w in written for c in w["candidates"]]
    size = max(16, -(-len(programs) // CONTAINERS))
    chunks = [programs[i : i + size] for i in range(0, len(programs), size)]
    with ThreadPoolExecutor(CONTAINERS) as pool:
        flat = [ok for part in pool.map(lambda ch: run_programs(ch, timeout=30), chunks) for ok in part]
    report, at = {}, 0
    for w in written:
        w["passed"] = flat[at : at + len(w["candidates"])]
        at += len(w["candidates"])
    for scope in ("Pandas", "Numpy", "tout"):
        mine = [w for w in written if scope in ("tout", w["library"])]
        report[scope] = {
            "problèmes": len(mine),
            "glouton juste": sum(w["passed"][0] for w in mine),
            "plafond 11 (un candidat juste)": sum(any(w["passed"]) for w in mine),
            "tirage juste, en % (pass@1 estimé sur 10 tirages)": 100 * sum(sum(w["passed"][1:]) for w in mine) / max(1, K * len(mine)),
        }
    path = os.path.join(EVALS, f"ds1000_{name}.json")
    json.dump({"rapport": report, "passes": {w["id"]: w["passed"] for w in written}}, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)
    mlflow = tracker("" if TRIAL else "minimind-evolution", f"ds1000_{name}", {"problems": len(written), "k": K}, {"git_commit": git_commit(), "fichiers": os.path.relpath(path, ROOT)})
    names = {"glouton juste": "greedy", "plafond 11 (un candidat juste)": "ceiling11", "tirage juste, en % (pass@1 estimé sur 10 tirages)": "sample_pass1_pct", "problèmes": "problems"}
    track(mlflow, "log_metrics", {f"{scope.lower()}_{names[k]}": v for scope, r in report.items() for k, v in r.items()})
    track(mlflow, "end_run")


if __name__ == "__main__":
    {"ecrire": ecrire, "noter": noter}[sys.argv[1]](*sys.argv[2:])
