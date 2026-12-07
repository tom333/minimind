"""Étude 61, règle 2 de choix.txt : la fusion de l'étude 59 (out/evolution/fusion_s1_meilleur_1024.pth) devient-elle le
point de départ ? Mesures de l'étape 1 (docs/etudes/scripts/59/lancer_etape1.sh), fusion contre expert, test du signe
bilatéral sur les cas discordants :
  A  banc « modules », 100 premiers problèmes : « premier » à 11 candidats (out/evals/verifier_modules_<modèle>.jsonl,
     calcul de modules_bilan.py) ;
  B  niche « données », 200 premières tâches : un des 5 candidats passe tous les tests cachés
     (out/evals/etalonnage_donnees_<modèle>.json, notes par tâche).
Recul = p < 0,05 avec plus de cas perdus que gagnés par la fusion. Aucun recul sur A ni sur B : la fusion devient le
point de départ ; un recul sur A ou sur B : l'expert le reste (un recul suffit, même si l'autre mesure manque : elle ne
changerait rien) ; sinon, une mesure manquante (passe sautée ou échouée) : décision reportée.
Lectures sans verdict : glouton et plafond 11 sur A ; A sans les problèmes déjà vus à l'entraînement ; glouton sur B ;
B par domaine.

    python docs/etudes/scripts/61/adoption.py   (processeur : out/evals/adoption_61.json, run MLflow adoption_61)
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [
    os.path.join(HERE, "..", "54"),
    os.path.join(HERE, "..", "59"),
]  # comparer_rag, modules_bilan
from comparer_rag import ROOT, ascii_name, rows
from modules_bilan import block, versus

EVALS = os.environ.get(
    "ADOPTION_EVALS", os.path.join(ROOT, "out", "evals")
)  # essais à blanc : un autre dossier, sans MLflow
TRIAL = "ADOPTION_EVALS" in os.environ
TASKS = os.path.join(ROOT, "dataset", "code", "voir", "taches_donnees.jsonl")
SEEN = os.path.join(ROOT, "out", "analyses", "59", "deja_vus.json")
STARTS = {
    "fusion": "out/evolution/fusion_s1_meilleur_1024.pth",
    "expert": "out/experts/expert-code-edu-s1_1024.pth",
}
NAMES = ("expert", "fusion")


def modules():
    """A : problèmes justes et face-à-face de modules_bilan.py (block), sur tous les problèmes et sans ceux déjà vus à
    l'entraînement ; None si l'une des deux passes manque."""
    paths = [os.path.join(EVALS, f"verifier_modules_{n}.jsonl") for n in NAMES]
    if not all(os.path.exists(p) for p in paths):
        return None
    runs = {n: rows(p) for n, p in zip(NAMES, paths)}
    ids = list(runs["expert"])
    assert list(runs["fusion"]) == ids, "les deux passes n'ont pas les mêmes problèmes"
    with open(SEEN, encoding="utf-8") as f:
        seen = set(json.load(f)["identifiants déjà vus"])
    return block(runs, ids) | {
        "sans les problèmes déjà vus à l'entraînement": block(
            runs, [i for i in ids if i not in seen]
        )
    }


def data():
    """B : tâches réussies (un des 5 candidats, et glouton) et face-à-face, sur toutes les tâches et par domaine ; None si
    l'un des deux étalonnages manque ou n'a pas les notes par tâche."""
    paths = [os.path.join(EVALS, f"etalonnage_donnees_{n}.json") for n in NAMES]
    if not all(os.path.exists(p) for p in paths):
        return None
    per = {}
    for n, p in zip(NAMES, paths):
        with open(p, encoding="utf-8") as f:
            per[n] = json.load(f).get("par tâche")
    if not all(per.values()):
        return None
    names = [t["tâche"] for t in per["expert"]]
    assert [t["tâche"] for t in per["fusion"]] == names, (
        "les deux étalonnages n'ont pas les mêmes tâches"
    )
    with open(TASKS, encoding="utf-8") as f:
        tasks = [json.loads(line) for line, _ in zip(f, names)]
    assert [t["name"] for t in tasks] == names, (
        "les tâches notées ne sont pas les premières de la niche"
    )
    got = {}
    for n in NAMES:
        got[f"{n} : un des 5"] = [any(s == 1 for s in t["notes"]) for t in per[n]]
        got[f"{n} : glouton"] = [t["notes"][0] == 1 for t in per[n]]

    def duels(keep):
        return {
            f"fusion contre expert, {m}": versus(
                [got[f"fusion : {m}"][i] for i in keep],
                [got[f"expert : {m}"][i] for i in keep],
            )
            for m in ("un des 5", "glouton")
        }

    everything = range(len(names))
    report = (
        {"tâches": len(names)}
        | {k: sum(v) for k, v in got.items()}
        | {"face à face": duels(everything)}
    )
    domains = sorted({t["domain"] for t in tasks})
    report["par domaine"] = {
        d: duels([i for i in everything if tasks[i]["domain"] == d])
        | {"tâches": sum(t["domain"] == d for t in tasks)}
        for d in domains
    }
    return report


def backward(duel):
    """Recul de la fusion : p < 0,05 avec plus de cas perdus que gagnés."""
    return duel["p"] < 0.05 and duel["perdus"] > duel["gagnés"]


def decide(duels):
    """La décision de la règle 2 d'après les deux face-à-face (None : mesure manquante) ; et le point de départ (None :
    décision reportée)."""
    back = [k for k, d in duels.items() if d is not None and backward(d)]
    missing = [k for k, d in duels.items() if d is None]
    if back:
        return (
            f"l'expert reste le point de départ (recul de la fusion sur {' et '.join(back)})",
            STARTS["expert"],
        )
    if missing:
        return f"reportée jusqu'à la mesure {' et '.join(missing)} (manquante)", None
    return "la fusion devient le point de départ (aucun recul sur A ni sur B)", STARTS[
        "fusion"
    ]


def flat(prefix, value):
    """Les nombres d'un rapport, à plat, pour MLflow (noms sans accent)."""
    if isinstance(value, dict):
        return {
            k: v
            for key, sub in value.items()
            for k, v in flat(f"{prefix} {key}", sub).items()
        }
    return (
        {ascii_name(prefix): value}
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        else {}
    )


def main():
    a, b = modules(), data()
    duels = {
        "A": a and a["face à face"]["fusion contre expert, premier 11"],
        "B": b and b["face à face"]["fusion contre expert, un des 5"],
    }
    decision, start = decide(duels)
    report = {
        "décision": decision,
        "point de départ": start,
        "A (banc modules)": a,
        "B (niche données)": b,
    }
    path = os.path.join(EVALS, "adoption_61.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)
    for key, duel in duels.items():
        text = (
            "manquante"
            if duel is None
            else f"{duel['gagnés']} gagnés, {duel['perdus']} perdus par la fusion, p = {duel['p']:.3f}"
            + (" : recul" if backward(duel) else " : pas de recul")
        )
        print(
            f"{key} : {text} (recul = p < 0,05 et plus de perdus que de gagnés)",
            flush=True,
        )
    print(f"décision : {decision}", flush=True)

    from trainer.evolution import track, tracker
    from trainer.provenance import git_commit

    params = {
        "A": "verifier_modules_{expert,fusion}.jsonl, premier 11",
        "B": "etalonnage_donnees_{expert,fusion}.json, un des 5",
    }
    mlflow = tracker(
        "" if TRIAL else "minimind-evolution",
        "adoption_61",
        params,
        {"git_commit": git_commit(), "fichiers": os.path.relpath(path, ROOT)},
    )
    track(mlflow, "log_metrics", flat("A", a or {}) | flat("B", b or {}))
    track(
        mlflow,
        "set_tags",
        {"decision": decision, "point_de_depart": start or "reporte"},
    )
    track(mlflow, "end_run")


if __name__ == "__main__":
    main()
