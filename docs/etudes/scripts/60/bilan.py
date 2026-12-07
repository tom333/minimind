"""Étude 60 : gènes de RoPE (trainer/genes_rope.py). Le meilleur génome de la série rope_s1 lit les 281 extraits « lire
loin » tenus à part (note finale de genes_rope.py, extrait par extrait : out/evolution/rope_s1_banc.json) et écrit sa
réponse gloutonne sur les énoncés longs du banc « bogues » (plus de 1 792 tokens : trainer/verifier.py --rope
--min_tokens 1793), face à l'expert tel quel et à l'expert qui ne lit que leurs --window derniers tokens. Verdicts fixés
d'avance : choix.txt. Les deux premiers extraits du banc « lire loin » ont été lus par un essai à blanc sur processeur
avant choix.txt : ils sont écartés (SEEN).

    python bilan.py        (processeur : out/evals/rope_bilan.json, run MLflow rope_bilan)
    ROPE_EVALS=/tmp/essai ROPE_BANC=/tmp/essai/banc.json python bilan.py      (essai à blanc, sans MLflow)
"""

import json
import os
import random
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "54"))
from comparer_rag import ROOT, ascii_name, rows, sign_test  # noqa: E402

EVALS = os.environ.get("ROPE_EVALS", os.path.join(ROOT, "out", "evals"))  # essais à blanc : un autre dossier, sans MLflow
TRIAL = "ROPE_EVALS" in os.environ
BANC = os.environ.get("ROPE_BANC", os.path.join(ROOT, "out", "evolution", "rope_s1_banc.json"))
SHORT = 1792  # énoncé court : lu en entier par l'expert, 256 tokens laissés pour écrire (corpus/bogues.py)
SEEN = 2  # les 2 premiers extraits du banc « lire loin », lus par l'essai à blanc du 7 décembre avant choix.txt
LOG = os.environ.get("ROPE_LOG", os.path.join(ROOT, "out", "evolution", "rope_s1.jsonl"))  # journal de la série
RUNS = ("meilleur", "identite", "fenetre")  # out/evals/verifier_bogues_rope_<nom>.jsonl (lancer.sh)
DUELS = (("meilleur", "identite"), ("meilleur", "fenetre"), ("identite", "fenetre"))


def versus(a, b):
    """a contre b, cas par cas : gagnés (a seul réussit), perdus (b seul), test du signe bilatéral sur ces discordants."""
    wins = sum(x and not y for x, y in zip(a, b, strict=True))
    losses = sum(y and not x for x, y in zip(a, b, strict=True))
    return {"gagnés": wins, "perdus": losses, "p": sign_test(wins, losses)}


def lower(a, b):
    """Pertes de a contre celles de b, extrait par extrait : gagné quand celle de a est plus basse."""
    return versus([x < y for x, y in zip(a, b, strict=True)], [y < x for x, y in zip(a, b, strict=True)])


def won(duel):
    return duel["gagnés"] > duel["perdus"] and duel["p"] < 0.05


def reading(banc):
    """Lire loin, extraits tenus à part : pertes moyennes (nats par token, plus bas = mieux) et face-à-face."""
    far = {label: [m[0] for m in marks[SEEN:]] for label, marks in banc["pertes"].items()}
    tail = {label: [m[1] for m in marks[SEEN:]] for label, marks in banc["pertes"].items()}
    duels = {f"meilleur contre {label}": lower(far["meilleur"], far[label]) for label in far if label != "meilleur"}
    duels |= {f"{label} contre court": lower(far[label], far["court"]) for label in ("identite", "pi", "ntk", "yarn")}
    duels["meilleur contre court, 1 024 derniers tokens"] = lower(tail["meilleur"], tail["court"])
    genome = banc["genome"]
    return {
        "extraits": len(far["court"]),
        "générations": banc["generations"],
        "génome du meilleur": {"température": genome["temperature"], "facteurs": genome["factors"]},
        "noms lus loin, nats par token": {label: statistics.fmean(v) for label, v in far.items()},
        "1 024 derniers tokens, nats par token": {label: statistics.fmean(v) for label, v in tail.items()},
        "face à face": duels,
    }


def selection(path):
    """La sélection voit-elle de vraies différences ? (ajout du 7 décembre, comme docs/etudes/scripts/59/bruit_selection.py)
    Pour les élites choisies ensemble à une génération : corrélation entre leur gain sur le lot qui les a choisies et
    leur gain sur le lot suivant, centrés dans la cohorte (la référence commune s'annule) ; générations 0 à 2, puis 3
    et suivantes ; test par permutation (2 000 tirages, graine 0). Proche de 0 : la sélection tire au sort."""
    gens = [r for r in map(json.loads, open(path, encoding="utf-8")) if "generation" in r]
    pairs = {"générations 0 à 2": [], "générations 3 et suivantes": []}
    for now, nxt in zip(gens, gens[1:]):
        later = {json.dumps(ind["genome"]): ind["judged"][-1] for ind in nxt["individuals"]}
        cohort = [(ind["judged"][-1], later[json.dumps(ind["genome"])]) for ind in now["individuals"] if json.dumps(ind["genome"]) in later]
        a, b = statistics.fmean(x for x, _ in cohort), statistics.fmean(y for _, y in cohort)
        pairs["générations 0 à 2" if now["generation"] < 3 else "générations 3 et suivantes"] += [(x - a, y - b) for x, y in cohort]
    rng, out = random.Random(0), {}
    for period, p in pairs.items():
        xs, ys = [x for x, _ in p], [y for _, y in p]
        if len(set(xs)) < 2 or len(set(ys)) < 2:
            continue
        r = statistics.correlation(xs, ys)
        drawn = sum(abs(statistics.correlation(xs, rng.sample(ys, len(ys)))) >= abs(r) for _ in range(2000))
        out[period] = {"élites": len(p), "corrélation": r, "p (permutation)": drawn / 2000}
    return out


def writing(tasks, runs):
    """Banc « bogues », énoncés longs, réponse gloutonne : tâches justes par groupe d'énoncés, et face-à-face tâche par
    tâche (une passe n'entre dans un groupe que si elle en a toutes les tâches)."""
    groups = {
        "longs": [i for i, t in tasks.items() if t["tokens"] > SHORT],
        "bogue à plus de 2 048 tokens de la fin": [i for i, t in tasks.items() if t["distance"] > 2048],
    }
    out = {}
    for group, ids in groups.items():
        right = {n: [bool(r[i]["passed"][0]) for i in ids] for n, r in runs.items() if all(i in r for i in ids)}
        duels = {f"{a} contre {b}": versus(right[a], right[b]) for a, b in DUELS if a in right and b in right}
        out[group] = {"tâches": len(ids)} | {f"{n} : justes": sum(v) for n, v in right.items()} | {"face à face": duels}
    return out


def main():
    report, verdict = {}, {}
    if os.path.exists(BANC):
        report["lire loin"] = reading(json.load(open(BANC, encoding="utf-8")))
        duels = report["lire loin"]["face à face"]
        verdict["V1 le meilleur lit loin mieux que la fenetre courte"] = won(duels["meilleur contre court"])
        verdict["V2 le meilleur lit loin mieux que YaRN"] = won(duels["meilleur contre yarn"])
    else:
        report["lire loin"] = "note finale absente"
    if os.path.exists(LOG):
        report["sélection, lecture sans verdict"] = selection(LOG)
    tasks = {r["task_id"]: r for r in map(json.loads, open(os.path.join(ROOT, "dataset", "bancs", "bogues.jsonl"), encoding="utf-8"))}
    paths = {n: os.path.join(EVALS, f"verifier_bogues_rope_{n}.jsonl") for n in RUNS}
    runs = {n: rows(p) for n, p in paths.items() if os.path.exists(p)}
    report["passes bogues absentes"] = [n for n in RUNS if n not in runs]
    report["bogues"] = writing(tasks, runs)
    long_ = report["bogues"]["longs"]["face à face"]
    if "meilleur contre identite" in long_:
        verdict["V3 le meilleur corrige plus de bogues longs que l expert"] = won(long_["meilleur contre identite"])
    if "meilleur contre fenetre" in long_:
        verdict["V4 le meilleur corrige plus de bogues longs que l expert a fenetre courte"] = won(long_["meilleur contre fenetre"])
    report["verdict"] = verdict
    path = os.path.join(EVALS, "rope_bilan.json")
    json.dump(report, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)

    from trainer.evolution import track, tracker
    from trainer.provenance import git_commit

    mlflow = tracker("" if TRIAL else "minimind-evolution", "rope_bilan", {"banc": os.path.relpath(BANC, ROOT)}, {"git_commit": git_commit(), "fichiers": os.path.relpath(path, ROOT)})
    metrics = {}
    if isinstance(report["lire loin"], dict):
        far = report["lire loin"]
        metrics |= {ascii_name(f"far {k}"): v for k, v in far["noms lus loin, nats par token"].items()}
        metrics |= {ascii_name(f"tail {k}"): v for k, v in far["1 024 derniers tokens, nats par token"].items()}
        metrics |= {ascii_name(f"far {duel} {k}"): v for duel, r in far["face à face"].items() for k, v in r.items()}
        metrics["temperature_best"] = far["génome du meilleur"]["température"]
    for period, v in report.get("sélection, lecture sans verdict", {}).items():
        key = "early" if period.startswith("générations 0") else "late"
        metrics |= {f"selection_corr_{key}": v["corrélation"], f"selection_p_{key}": v["p (permutation)"], f"selection_elites_{key}": v["élites"]}
    for group, g in report["bogues"].items():
        metrics |= {ascii_name(f"bogues {group} {k}"): v for k, v in g.items() if k != "face à face"}
        metrics |= {ascii_name(f"bogues {group} {duel} {k}"): v for duel, r in g["face à face"].items() for k, v in r.items()}
    track(mlflow, "log_metrics", metrics)
    track(mlflow, "set_tags", {ascii_name(k): str(v) for k, v in verdict.items()})
    track(mlflow, "end_run")


if __name__ == "__main__":
    main()
