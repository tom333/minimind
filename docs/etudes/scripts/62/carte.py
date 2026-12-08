"""Étude 62, la carte : ce que la recherche trouve au-delà du modèle seul, sur les vrais cas. lancer.sh fait écrire à
chaque modèle (la fusion de l'étude 59, point de départ ; l'expert, repère) sa réponse gloutonne (le modèle seul) et
K tirages (température 0,8), tous notés sur les tests cachés, pour trois cas :
  bogues   les paires de marches de paires.txt (banc « bogues ») : même fonction, même fichier bogué, énoncés de
           1 792 tokens au plus ; marche 1 : l'énoncé finit par la signature et la docstring de la fonction
           boguée (coupable désignée) ; marche 2 : par « def » (coupable à trouver) ;
  modules  les premiers problèmes du banc « une fonction dans un vrai module » ;
  données  les premières tâches de la niche « analyse de données » (docs/etudes/scripts/59/etalonner_donnees.py).
Mesures par modèle et par cas, sans verdict ici (règles : choix.txt) :
  - pass@k sans biais (Chen et al., 2021), k = 1, 10, 100 (au plus K) ;
  - frontière : tâches que la réponse gloutonne rate et qu'un tirage au moins réussit (de quoi apprendre de ses
    réussites), par nombre de tirages justes ; réserve = tâches réussies par l'un des K + 1 candidats / tâches
    réussies par la réponse gloutonne ;
  - bogues, marche 1 contre marche 2 sur les mêmes paires (test du signe bilatéral ; gagnés : la marche 1 réussit et
    la marche 2 rate) ;
  - localisation (marche 2) : candidats qui nomment la coupable, ou la fonction appelée par le test qui échoue ;
    réussite des tirages qui nomment la coupable, face à celle des tirages de la marche 1 sur les mêmes paires.

    python carte.py paires [nombre]   (identifiants des `nombre` premières paires du banc, toutes sinon : un par
                                       ligne, marche 1 puis marche 2 ; paires.txt)
    python carte.py [modèle …]        (processeur ; défaut : fusion expert ; out/evals/carte_62.json, run MLflow
                                       carte_62 ; CARTE_EVALS=<dossier> : essai à blanc, sans MLflow)
"""

import json
import math
import os
import re
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [
    os.path.join(HERE, "..", d) for d in ("54", "59", "61")
]  # comparer_rag, modules_bilan, adoption
from adoption import flat  # noqa: E402
from comparer_rag import ROOT, rows  # noqa: E402
from modules_bilan import versus  # noqa: E402

EVALS = os.environ.get(
    "CARTE_EVALS", os.path.join(ROOT, "out", "evals")
)  # essais à blanc : un autre dossier, sans MLflow
TRIAL = "CARTE_EVALS" in os.environ
BENCH = os.path.join(ROOT, "dataset", "bancs", "bogues.jsonl")
# Énoncés lus en entier : au-delà, génome RoPE ou fenêtre (études 60 et 61).
WINDOW = 1792
KS = (1, 10, 100)
# Règle de choix.txt (carburant d'une boucle où le modèle apprend de ce que la recherche trouve) : GO pour un cas si
# les tâches réussies par l'un des candidats font au moins RESERVE fois celles de la réponse gloutonne (plancher : 1 %
# des tâches) et si la frontière fait au moins FRONTIER des tâches.
RESERVE, FRONTIER = 3, 0.10


def split(r):
    """[fichier bogué, rapport du test qui échoue] d'une tâche « bogues »."""
    return r["prompt"].rsplit("\n\n# Fixed version", 1)[0].rsplit("\n\n# ", 1)


def failing(r):
    """La fonction appelée par le test qui échoue (marche 2 : une fonction qui appelle la coupable)."""
    return re.match(r"\w+", split(r)[1]).group(0)


def pairs(bench):
    """Paires (marche 1, marche 2) du banc, dans son ordre : même fonction (même fichier, même rang), même fichier
    bogué, énoncés de WINDOW tokens au plus ; en marche 2, le test qui échoue n'appelle pas la coupable elle-même
    (une fonction récursive est son propre appelant)."""
    by = defaultdict(dict)
    for r in bench:
        by[(r["file"], r["row"])][r["rung"]] = r
    return [
        (v[1], v[2])
        for v in by.values()
        if len(v) == 2
        and max(v[1]["tokens"], v[2]["tokens"]) <= WINDOW
        and split(v[1])[0] == split(v[2])[0]
        and failing(v[2]) != v[2]["entry_point"]
    ]


def pass_at(n, c, k):
    """pass@k sans biais (Chen et al., 2021) : probabilité qu'au moins un de k tirages pris sans remise parmi n, dont c
    justes, soit juste, 1 - C(n - c, k) / C(n, k)."""
    if n - c < k:
        return 1.0
    return 1.0 - math.prod(1 - k / i for i in range(n - c + 1, n + 1))


def percent(a, b):
    return round(100 * a / b, 1) if b else None


def curve(n, counts, label="pass"):
    """pass@k moyen, en %, pour n tirages par tâche dont counts justes."""
    return {
        f"{label}@{k}, %": percent(sum(pass_at(n, c, k) for c in counts), len(counts))
        for k in KS
        if k <= n
    }


def summary(tasks):
    """tasks : (réponse gloutonne juste, [tirage juste, …]) par tâche, le même nombre de tirages pour toutes."""
    n = len(tasks[0][1])
    assert all(len(d) == n for _, d in tasks), "nombre de tirages inégal"
    counts = [sum(d) for _, d in tasks]
    greedy = sum(g for g, _ in tasks)
    frontier = [c for (g, _), c in zip(tasks, counts) if not g and c]
    return (
        {"tâches": len(tasks), "tirages par tâche": n, "glouton": greedy}
        | curve(n, counts)
        | {
            "un candidat juste au moins": greedy + len(frontier),
            "frontière": len(frontier),
            "frontière, 1 tirage juste": sum(c == 1 for c in frontier),
            "frontière, 2 à 9": sum(2 <= c <= 9 for c in frontier),
            "frontière, 10 et plus": sum(c >= 10 for c in frontier),
            "réserve (×)": round((greedy + len(frontier)) / greedy, 2)
            if greedy
            else None,
        }
    )


def fuel(s):
    """La règle de choix.txt sur un résumé (summary)."""
    found, n = s["un candidat juste au moins"], s["tâches"]
    return found >= RESERVE * max(s["glouton"], 0.01 * n) and s["frontière"] >= FRONTIER * n


def task(r):
    """(réponse gloutonne juste, [tirage juste, …]) d'une ligne de trainer/verifier.py, le glouton en premier."""
    return r["passed"][0], r["passed"][1:]


def named(text):
    """La fonction que définit un candidat de marche 2 (l'énoncé finit par « def »)."""
    m = re.match(r"\s*(\w+)", text)
    return m.group(1) if m else ""


def bugs(run, chosen):
    """Marche 1 contre marche 2 sur les paires de la passe, et localisation en marche 2."""
    one = [task(run[a["task_id"]]) for a, _ in chosen]
    two = [task(run[b["task_id"]]) for _, b in chosen]
    n, draws = len(two[0][1]), len(two[0][1]) * len(chosen)
    names = [[named(t) for t in run[b["task_id"]]["candidates"]] for _, b in chosen]
    culprit = [[x == b["entry_point"] for x in xs] for xs, (_, b) in zip(names, chosen)]
    symptom = [[x == failing(b) for x in xs] for xs, (_, b) in zip(names, chosen)]
    found = [sum(hits[1:]) for hits in culprit]
    fixed = sum(
        h and ok for hits, (_, d) in zip(culprit, two) for h, ok in zip(hits[1:], d)
    )
    return {
        "paires": len(chosen),
        "marche 1": summary(one),
        "marche 2": summary(two),
        "les deux marches": summary(one + two),
        "marche 1 contre marche 2": {
            "glouton": versus([g for g, _ in one], [g for g, _ in two]),
            "un candidat juste au moins": versus(
                [g or any(d) for g, d in one], [g or any(d) for g, d in two]
            ),
        },
        "localisation (marche 2)": {
            "glouton nomme la coupable": sum(h[0] for h in culprit),
            "glouton nomme la fonction du test qui échoue": sum(s[0] for s in symptom),
            "tirages qui nomment la coupable, %": percent(sum(found), draws),
            "tirages qui nomment la fonction du test qui échoue, %": percent(
                sum(sum(s[1:]) for s in symptom), draws
            ),
            **curve(n, found, "trouver la coupable, pass"),
            "réussite des tirages qui nomment la coupable, %": percent(
                fixed, sum(found)
            ),
            "réussite des tirages de la marche 1, %": percent(
                sum(sum(d) for _, d in one), draws
            ),
        },
    }


def model(name, chosen):
    """La carte d'un modèle, pour les cas dont la passe existe."""
    out = {}
    path = os.path.join(EVALS, f"carte_bogues_{name}.jsonl")
    if os.path.exists(path):
        run = rows(path)
        out["bogues"] = bugs(
            run,
            [(a, b) for a, b in chosen if a["task_id"] in run and b["task_id"] in run],
        )
    path = os.path.join(EVALS, f"carte_modules_{name}.jsonl")
    if os.path.exists(path):
        out["modules"] = summary([task(r) for r in rows(path).values()])
    path = os.path.join(EVALS, f"etalonnage_donnees_carte_{name}.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            notes = [t["notes"] for t in json.load(f)["par tâche"]]
        out["données"] = summary([(s[0] == 1, [x == 1 for x in s[1:]]) for s in notes])
    for case, s in out.items():  # bogues : les tâches des deux marches
        out[case]["carburant (règle de choix.txt)"] = fuel(s.get("les deux marches", s))
    return out


def list_pairs(count=0):
    with open(BENCH, encoding="utf-8") as f:
        chosen = pairs(map(json.loads, f))
    for a, b in chosen[: int(count) or None]:
        print(a["task_id"], b["task_id"], sep="\n")


def main(names):
    with open(BENCH, encoding="utf-8") as f:
        chosen = pairs(map(json.loads, f))
    report = {name: m for name in names if (m := model(name, chosen))}
    if not report:
        sys.exit(f"aucune passe de {' '.join(names)} dans {EVALS}")
    path = os.path.join(EVALS, "carte_62.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)

    from trainer.evolution import track, tracker
    from trainer.provenance import git_commit

    mlflow = tracker(
        "" if TRIAL else "minimind-evolution",
        "carte_62",
        {"models": " ".join(report)},
        {"git_commit": git_commit(), "fichiers": os.path.relpath(path, ROOT)},
    )
    track(mlflow, "log_metrics", flat("", report))
    track(mlflow, "end_run")


if __name__ == "__main__":
    if sys.argv[1:2] == ["paires"]:
        list_pairs(*sys.argv[2:])
    else:
        main(sys.argv[1:] or ["fusion", "expert"])
