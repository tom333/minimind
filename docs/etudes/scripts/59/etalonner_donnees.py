"""Étude 59 : étalonnage de la niche « analyse de données » (corpus/donnees.py) : l'expert, ou d'autres poids, écrit
sa réponse gloutonne et DONNEES_K tirages (4 par défaut) sur les DONNEES_N premières tâches ; part des tâches
entièrement réussies (tous les tests cachés), par domaine, et les notes de chaque tâche (comparaisons appariées). Sans verdict (choix.txt) : une niche n'apprend de ses succès que s'il y en a.

    python etalonner_donnees.py <nom> [poids.pth]   (carte pour l'écriture, puis bac à sable ;
                                                     out/evals/etalonnage_donnees_<nom>.json, run MLflow du même nom)
"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = "/data/projets/perso/minimind"
sys.path.insert(0, ROOT)
N = int(os.environ.get("DONNEES_N", 200))
K = int(os.environ.get("DONNEES_K", 4))  # étude 62, la carte : 100
DEVICE = os.environ.get("DONNEES_DEVICE", "cuda")
EVALS = os.environ.get("DONNEES_EVALS", os.path.join(ROOT, "out", "evals"))  # essais à blanc : un autre dossier, sans MLflow
TRIAL = "DONNEES_EVALS" in os.environ
TASKS = os.environ.get("DONNEES_TASKS", os.path.join(ROOT, "dataset", "code", "voir", "taches_donnees.jsonl"))


def main(name, weights=""):
    import torch

    from trainer.bac_a_sable import run_outputs
    from trainer.evolution import CHECK, track, tracker, write
    from trainer.provenance import git_commit
    from trainer.reecriture import load_expert
    from trainer.verifier import EQ

    tasks = [json.loads(line) for line in open(TASKS, encoding="utf-8")][:N]
    model, tok = load_expert(DEVICE, weights) if weights else load_expert(DEVICE)
    start = time.time()
    prompts = [t["prompt"] for t in tasks]
    greedy = write(model, tok, prompts, 256, DEVICE, 96, torch.bfloat16)
    drawn = write(model, tok, [p for p in prompts for _ in range(K)], 256, DEVICE, 96, torch.bfloat16, 0.8)
    minutes = (time.time() - start) / 60
    del model
    torch.cuda.empty_cache()  # carte rendue avant le bac à sable ; « tirages faits » : repère du lanceur de l'étude 62
    print(f"tirages faits en {minutes:.1f} min", flush=True)
    texts = [[greedy[i]] + drawn[K * i : K * (i + 1)] for i in range(len(tasks))]
    programs = [t["prompt"] + x + "\n\n" + EQ + f"\nTESTS = {t['tests']!r}\n" + CHECK for t, xs in zip(tasks, texts) for x in xs]
    chunks = [programs[i : i + 50] for i in range(0, len(programs), 50)]
    with ThreadPoolExecutor(4) as pool:
        outs = [o for part in pool.map(lambda ch: run_outputs(ch, timeout=30), chunks) for o in part]
    scores = []
    for t, o in zip((t for t in tasks for _ in range(K + 1)), outs):
        try:
            scores.append(sum(json.loads(o)) / len(t["tests"]) if o else 0.0)
        except (json.JSONDecodeError, TypeError):  # le programme a détourné sa sortie : échec
            scores.append(0.0)
    per = [scores[i * (K + 1) : (i + 1) * (K + 1)] for i in range(len(tasks))]

    def block(rows):
        return {
            "tâches": len(rows),
            "glouton entièrement juste": sum(p[0] == 1 for p in rows),
            f"un des {K + 1} entièrement juste": sum(any(s == 1 for s in p) for p in rows),
            "note moyenne du glouton, %": round(100 * sum(p[0] for p in rows) / max(1, len(rows)), 1),
        }

    report = {"tout": block(per), "minutes d'écriture": round(minutes, 2)}
    for domain in sorted({t["domain"] for t in tasks}):
        report[domain] = block([p for t, p in zip(tasks, per) if t["domain"] == domain])
    stem = f"etalonnage_donnees_{name}"
    path = os.path.join(EVALS, f"{stem}.json")
    json.dump(report | {"exemples": [{"tâche": t["name"], "glouton": x[0][:400]} for t, x in zip(tasks[:5], texts[:5])], "par tâche": [{"tâche": t["name"], "notes": p} for t, p in zip(tasks, per)]}, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)
    mlflow = tracker("" if TRIAL else "minimind-evolution", stem, {"tasks": len(tasks), "k": K, "weights": weights or "expert"}, {"git_commit": git_commit(), "fichiers": os.path.relpath(path, ROOT)})
    names = {"glouton entièrement juste": "greedy_right", f"un des {K + 1} entièrement juste": f"any{K + 1}_right", "note moyenne du glouton, %": "greedy_score_pct", "tâches": "tasks"}
    track(mlflow, "log_metrics", {f"{scope}_{names[k]}": v for scope, r in report.items() if isinstance(r, dict) for k, v in r.items()} | {"writing_minutes": minutes})
    track(mlflow, "end_run")


if __name__ == "__main__":
    main(*sys.argv[1:])
