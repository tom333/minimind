"""
Fusion évolutive des acquis : un algorithme génétique cherche comment ajouter à l'ancêtre ce qu'ont appris les lignées
d'une série d'evolution.py (niches_s1 : --evolving 0 --niches 1, apprentissage seul, chaque lignée dans sa tâche).
L'acquis de la lignée k est ce que son apprentissage a changé : δ_k = poids de la lignée − poids de l'ancêtre, tableau
par tableau, gardé sur l'appareil en bfloat16 (0,5 Go par lignée du 250M, chaque δ à 0,4 % près), avec l'ancêtre en
float32. Aucun gradient : des évaluations.

  génome      un coefficient par acquis et par groupe de couches : chaque bloc forme un groupe, ce qui est hors des blocs
              (plongements, partagés avec la sortie, et normalisation finale) un de plus ; 8 acquis × 19 groupes pour
              niches_s1 sur le 250M. Enfant = ancêtre + Σ_k coefficient(k, groupe du tableau) × δ_k : arithmétique des
              tâches par couche (Ilharco et al. 2023). Akiba et al. 2024 cherchent des coefficients de ce genre par
              CMA-ES, avec élagage TIES/DARE ; ici un algorithme génétique, sans élagage. Coefficients non bornés : un
              négatif retire un acquis.
  départ      l'ancêtre (0 partout), chaque lignée seule (1 pour son acquis, 0 pour les autres), la moyenne des acquis
              (1/n partout : la soupe de Wortsman et al. 2022), leur somme (1 partout), puis des génomes tirés autour de
              la moyenne (bruit gaussien d'écart type --sigma sur chaque gène).
  génération  tous les génomes, et l'ancêtre, écrivent en glouton le même lot de --judge problèmes, tiré à neuf dans
              la réserve (tâches mêlées). Note d'un génome sur un lot : part des problèmes entièrement justes
              (--fitness full) ou note moyenne, part des appels réussis (partial) ; sa forme est la moyenne de ses
              écarts à l'ancêtre sur tous les lots qu'il a écrits (l'écart sur un même lot annule la difficulté du
              lot, qui change à chaque génération). Les --elite mieux formés passent tels quels et sont rejugés au
              lot suivant : leur forme se précise. Le meilleur est le mieux formé des élites jugées sur deux lots au
              moins (un enfant jugé une fois doit souvent sa place au hasard de son lot). Chaque autre place reçoit
              l'enfant de deux parents tirés dans le meilleur quart : chaque gène vient de l'un ou de l'autre à pile
              ou face (croisement uniforme), puis reçoit un bruit gaussien d'écart type --sigma (mutation).
  problèmes   même partage que la série des acquis (evolution.py:set_aside, mêmes --problems, --held, --reserve, et sa
              graine en --split_seed) : la réserve n'a jamais été vécue par les lignées, les problèmes tenus à part ne
              servent qu'à la note finale.
  garde       banc MBPP+ moitié B de l'ancêtre au départ, puis du meilleur toutes les --guard_every générations, au
              journal seulement (comme les niches d'evolution.py) : il ne choisit rien.
  fin         sur les problèmes tenus à part : le meilleur de la dernière génération, chaque lignée seule, la moyenne
              des acquis, l'ancêtre. Poids du meilleur en float32 pour trainer/banc_code.py (en float16, ils perdraient
              une part des petits δ), récrits à chaque génération ; dernière population (génomes, notes) en .pt.
Suivi : un run MLflow par série (--mlflow_experiment, serveur MINIMIND_MLFLOW_URI), une mesure par génération et la note
finale ; journal (génome et notes de chacun, par génération) dans out/evolution/<nom>.jsonl.

Usage : cd trainer && python fusion.py ancetre.pth@fiche.json ../out/evolution/niches_s1_population.pt [--device cuda] …
"""

import argparse
import json
import math
import os
import random
import re
import statistics
import sys
import time
from itertools import chain

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from trainer import evolution
from trainer.evolution import (
    ROOT,
    bench,
    by_task,
    judge_notes,
    load_problems,
    set_aside,
    track,
    tracker,
)
from trainer.provenance import git_commit


def merge_groups(model):
    """Groupe de chaque tableau de poids (dans l'ordre de model.parameters()) : son bloc, de 0 à n − 1, ou n pour ce qui
    est hors des blocs (plongements, partagés avec la sortie, et normalisation finale) ; 19 groupes pour 18 blocs."""
    depth = len(model.model.layers)
    return [
        int(found.group(1)) if (found := re.search(r"layers\.(\d+)\.", name)) else depth
        for name, _ in model.named_parameters()
    ]


def load_deltas(path, ancestor, chosen=None):
    """Les acquis des lignées `chosen` (rangs dans la population ; toutes si None) d'une population d'evolution.py
    (population.pt, poids en float32) : poids − ancêtre, tableau par tableau, en bfloat16 sur l'appareil de l'ancêtre ;
    et le nom de chacune (« rang niche »). Le fichier est lu en place (8 Go pour huit lignées du 250M)."""
    individuals = torch.load(path, map_location="cpu", mmap=True, weights_only=True)[
        "individuals"
    ]
    chosen = range(len(individuals)) if chosen is None else chosen
    deltas = [
        [
            (w.to(a.device) - a).bfloat16()
            for w, a in zip(individuals[k]["weights"], ancestor, strict=True)
        ]
        for k in chosen
    ]
    return deltas, [f"{k} {individuals[k]['niche']}" for k in chosen]


@torch.no_grad()
def compose(params, ancestor, deltas, genome, groups):
    """Écrit dans `params` l'enfant d'un génome : ancêtre + Σ_k genome[k][g] × acquis k, g le groupe de chaque tableau
    (ancêtre, acquis et poids sur le même appareil). Un coefficient nul n'ajoute rien : le génome nul rend l'ancêtre à
    l'identique."""
    for i, (p, a, g) in enumerate(zip(params, ancestor, groups, strict=True)):
        p.copy_(a)
        for k, d in enumerate(deltas):
            if genome[k][g]:
                p.add_(d[i], alpha=genome[k][g])


def composed(params, ancestor, deltas, groups, genomes):
    """Chaque génome composé à son tour dans `params`, qui est rendu : pour judge_notes et bench d'evolution.py, qui
    recopient chaque jeu de poids dans le modèle, ici sur lui-même (sans effet) ; aucun jeu de poids en plus en
    mémoire."""
    for genome in genomes:
        compose(params, ancestor, deltas, genome, groups)
        yield params


def first_population(size, count, width, sigma, rng):
    """Génomes de départ (`count` acquis × `width` groupes), dans cet ordre : l'ancêtre (0 partout), chaque lignée seule
    (1 pour son acquis, 0 pour les autres), la moyenne des acquis (1/count partout), leur somme (1 partout), puis des
    génomes tirés autour de la moyenne (bruit gaussien d'écart type `sigma` sur chaque gène)."""

    def everywhere(c):
        return [[c] * width for _ in range(count)]

    alone = [[[float(j == k)] * width for j in range(count)] for k in range(count)]
    drawn = [
        [
            [1 / count + rng.gauss(0.0, sigma) for _ in range(width)]
            for _ in range(count)
        ]
        for _ in range(size - count - 3)
    ]
    return [everywhere(0.0), *alone, everywhere(1 / count), everywhere(1.0), *drawn]


def next_generation(genomes, fitness, rng, elite, sigma):
    """Les rangs des `elite` mieux formés (`fitness`), du meilleur au moins bon (à égalité, le sort décide), qui passent
    tels quels ; et un enfant pour chaque autre place, de deux parents distincts tirés dans le meilleur quart : chaque
    gène vient de l'un ou de l'autre à pile ou face (croisement uniforme), puis reçoit un bruit gaussien d'écart type
    `sigma` (mutation)."""
    order = sorted(range(len(genomes)), key=lambda i: (-fitness[i], rng.random()))
    quarter = order[: max(2, len(genomes) // 4)]
    children = []
    for _ in range(len(genomes) - elite):
        a, b = (genomes[i] for i in rng.sample(quarter, 2))
        children.append(
            [
                [
                    (x if rng.random() < 0.5 else y) + rng.gauss(0.0, sigma)
                    for x, y in zip(ra, rb)
                ]
                for ra, rb in zip(a, b)
            ]
        )
    return order[:elite], children


def proven_first(kept, judged):
    """Les élites `kept` (du mieux formé au moins bon), la mieux formée de celles jugées sur deux lots au moins en
    tête (l'ordre ne change pas s'il n'y en a pas) : un enfant jugé sur un seul lot doit souvent sa place au hasard
    de ce lot."""
    top = next((i for i in kept if len(judged[i]) >= 2), kept[0])
    return [top] + [i for i in kept if i != top]


def summary(problems, notes):
    """Mesures d'un jeu de poids d'après ses notes, problème par problème : note moyenne (« score », part des appels
    réussis), part des problèmes entièrement justes (« right »), et l'une et l'autre par tâche."""
    right = [float(n == 1) for n in notes]
    return {
        "score": sum(notes) / len(notes),
        "right": sum(right) / len(right),
        "tasks": by_task(problems, notes),
        "tasks_right": by_task(problems, right),
    }


def flat(prefix, marks):
    """Les mesures d'un jeu de poids (summary) pour MLflow, en % : {prefix}_score, {prefix}_right, et par tâche."""
    out = {
        f"{prefix}_score": 100 * marks["score"],
        f"{prefix}_right": 100 * marks["right"],
    }
    out |= {f"{prefix}_score_{task}": 100 * v for task, v in marks["tasks"].items()}
    return out | {
        f"{prefix}_right_{task}": 100 * v for task, v in marks["tasks_right"].items()
    }


def metrics(row, key):
    """Les mesures MLflow d'une génération, tirées de sa ligne du journal, notes en % (`key` : « right » ou « score ») :
    forme du meilleur (moyenne de ses écarts à l'ancêtre) et nombre de lots qu'il a écrits ; notes sur le lot de la génération du
    meilleur, de la population (moyenne, pire) et de l'ancêtre, écart du meilleur à l'ancêtre ; dès la deuxième
    génération, note du meilleur d'avant (le premier de la population) sur ce lot neuf et son écart à l'ancêtre, sans
    biais de sélection ; notes du meilleur et de l'ancêtre par tâche (flat) ; coefficient moyen du meilleur par acquis
    (coef_best_k{k}, k : rang parmi les acquis) ; diversité (écart type moyen d'un gène dans la population, 0 : tous
    pareils) ; garde MBPP+ B."""
    everyone, best = row["individuals"], row["individuals"][row["best"]]
    lot = [ind[key] for ind in everyone]
    genes = list(
        zip(*([c for coefs in ind["genome"] for c in coefs] for ind in everyone))
    )
    out = {
        "minutes": row["minutes"],
        "fitness_best": 100 * best["fitness"],
        "judgments_best": len(best["judged"]),
        "lot_best": 100 * best[key],
        "lot_mean": 100 * sum(lot) / len(lot),
        "lot_min": 100 * min(lot),
        "lot_ancestor": 100 * row["ancestor"][key],
        "diversity": sum(statistics.pstdev(gene) for gene in genes) / len(genes),
    }
    out["gap_best_ancestor"] = out["lot_best"] - out["lot_ancestor"]
    if row["generation"]:
        out["lot_previous_best"] = 100 * everyone[0][key]
        out["gap_previous_best_ancestor"] = (
            out["lot_previous_best"] - out["lot_ancestor"]
        )
    out |= flat("best", best) | flat("ancestor", row["ancestor"])
    out |= {
        f"coef_best_k{k}": sum(coefs) / len(coefs)
        for k, coefs in enumerate(best["genome"])
    }
    return out | {
        f"guard_{label}": 100 * v for label, v in row.get("guard", {}).items()
    }


def main(argv=None):
    from transformers import AutoTokenizer

    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    from trainer.eval_experts import load_weights
    from trainer.reecriture import practice

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "model", help="poids.pth@fiche.json de l'ancêtre, celui de la série des acquis"
    )
    parser.add_argument(
        "series",
        help="population.pt de la série des acquis (evolution.py : poids des lignées en float32, avec leur niche)",
    )
    parser.add_argument(
        "--acquis",
        default="",
        help="rangs des lignées dont l'acquis entre au génome, séparés par des virgules (0,2,6) ; vide : toutes",
    )
    parser.add_argument(
        "--problems",
        default=os.path.join(ROOT, "dataset", "code", "voir", "taches.jsonl"),
    )
    parser.add_argument(
        "--held",
        type=int,
        default=1024,
        help="problèmes tenus à part, jamais jugés : note finale (même valeur que la série des acquis)",
    )
    parser.add_argument(
        "--reserve",
        type=int,
        default=4096,
        help="problèmes réservés au jugement (même valeur que la série des acquis)",
    )
    parser.add_argument(
        "--split_seed",
        type=int,
        default=0,
        help="graine du partage des problèmes : le --seed de la série des acquis (sinon, des problèmes vécus par les lignées passent au jugement ou à la note finale)",
    )
    parser.add_argument(
        "--population", type=int, default=64, help="génomes par génération"
    )
    parser.add_argument(
        "--elite",
        type=int,
        default=8,
        help="mieux formés qui passent tels quels à la génération suivante, où ils sont rejugés",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=0.1,
        help="écart type du bruit gaussien de chaque gène : mutation des enfants, et génomes de départ tirés autour de la moyenne (1 : un acquis entier)",
    )
    parser.add_argument(
        "--fitness",
        default="full",
        choices=["full", "partial"],
        help="note d'un génome sur un lot : part des problèmes entièrement justes (full) ou note moyenne, part des appels réussis (partial)",
    )
    parser.add_argument(
        "--judge",
        type=int,
        default=128,
        help="problèmes du lot de jugement, tiré à neuf dans la réserve à chaque génération",
    )
    parser.add_argument(
        "--guard_every",
        type=int,
        default=3,
        help="garde au journal : banc MBPP+ moitié B de l'ancêtre au départ, puis du meilleur toutes ces générations ; 0 : pas de garde",
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=0,
        help="générations au plus ; 0 : autant que la durée en permet",
    )
    parser.add_argument(
        "--hours",
        type=float,
        default=3.7,
        help="durée des générations ; la note finale vient en plus (un quart d'heure environ sur le 250M)",
    )
    parser.add_argument(
        "--mlflow_experiment",
        default="minimind-evolution",
        help="expérience MLflow (serveur MINIMIND_MLFLOW_URI, défaut https://mlflow.tgu.ovh), un run par série nommé --name ; vide : pas de suivi",
    )
    parser.add_argument("--out_dir", default=os.path.join(ROOT, "out", "evolution"))
    parser.add_argument("--max_new", type=int, default=128)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument(
        "--dtype",
        default="float32",
        choices=["float32", "bfloat16"],
        help="précision des calculs sur la carte (les poids restent en float32)",
    )
    parser.add_argument(
        "--containers",
        type=int,
        default=6,
        help="conteneurs du bac à sable lancés en parallèle pour noter",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="graine de l'algorithme génétique et des lots de jugement",
    )
    parser.add_argument("--name", default="fusion")
    args = parser.parse_args(argv)
    evolution.CONTAINERS = args.containers
    path, _, fiche = args.model.partition("@")
    start = time.time()
    with open(fiche) as f:
        meta = json.load(f)
    tok = AutoTokenizer.from_pretrained(
        os.path.join(ROOT, "dataset", meta["tokenizer"])
    )
    model = MiniMindForCausalLM(
        MiniMindConfig(vocab_size=len(tok), **meta.get("config", {}))
    )
    model.load_state_dict(load_weights(path))
    # les poids gardent requires_grad, comme dans evolution.py : l'autocast ne met en cache que leurs conversions en
    # demi-précision (une par lot d'écriture, evolution.write) ; sans, chaque token reconvertirait tous les poids
    model = model.to(args.device).eval()
    params, dtype = list(model.parameters()), getattr(torch, args.dtype)
    ancestor = [
        p.detach().clone() for p in params
    ]  # sur l'appareil, en float32, à côté des acquis
    deltas, names = load_deltas(
        args.series,
        ancestor,
        [int(k) for k in args.acquis.split(",")] if args.acquis else None,
    )
    groups = merge_groups(model)
    assert len(deltas) + 3 <= args.population and 1 <= args.elite < args.population, (
        "la population de départ contient l'ancêtre, chaque lignée seule, la moyenne et la somme ; il faut une élite et des places d'enfants"
    )
    rng = random.Random(args.seed)
    held, rest = set_aside(
        load_problems(args.problems, None, args.split_seed), args.held
    )
    reserve, _ = set_aside(rest, args.reserve)
    genomes = first_population(
        args.population, len(deltas), max(groups) + 1, args.sigma, rng
    )
    seeds = genomes[
        1 : len(deltas) + 2
    ]  # chaque lignée seule, puis la moyenne : repères de la note finale
    judged = [
        [] for _ in genomes
    ]  # notes de chaque génome, lot après lot ; sa forme en est la moyenne
    key, tasks_key, measure = (
        ("right", "tasks_right", "entièrement justes")
        if args.fitness == "full"
        else ("score", "tasks", "note moyenne")
    )
    print(
        f"problèmes : {len(held)} tenus à part, {len(reserve)} pour le jugement ; acquis : {', '.join(names)} ; génome : {len(deltas)} × {max(groups) + 1} coefficients",
        flush=True,
    )
    os.makedirs(args.out_dir, exist_ok=True)
    weights_path = os.path.join(
        args.out_dir, f"{args.name}_meilleur_{model.config.hidden_size}.pth"
    )
    population_path = os.path.join(args.out_dir, f"{args.name}_population.pt")
    with open(os.path.join(args.out_dir, f"{args.name}.jsonl"), "a") as log:
        stdout = os.path.realpath(
            "/proc/self/fd/1"
        )  # le journal texte, si la sortie est redirigée vers un fichier
        files = [
            os.path.relpath(p, ROOT) for p in (log.name, stdout) if os.path.isfile(p)
        ]
        files += [
            os.path.relpath(p, ROOT) for p in (weights_path, population_path)
        ]  # écrits en cours de série, à la fin
        tags = {
            "git_commit": git_commit(),
            "ancestor": path,
            "acquis": args.series,
            "niches": " ; ".join(names),
            "fichiers": ", ".join(files),
        }
        mlflow = tracker(
            args.mlflow_experiment, args.name, vars(args), tags
        )  # pas d'artefact : chemins des fichiers en tag
        guard, count, last = (practice("B") if args.guard_every else []), 0, 0.0
        if guard:
            (guarded,) = bench(
                model, tok, [ancestor], guard, args.device, args.batch, dtype
            )
            print(
                f"garde : ancêtre {100 * guarded:.1f} % sur les {len(guard)} problèmes MBPP+ B (plus haut = mieux)",
                flush=True,
            )
            track(mlflow, "log_metric", "guard_ancestor", 100 * guarded, step=0)
        # une génération de plus doit tenir dans la durée
        while (
            not args.generations or count < args.generations
        ) and time.time() - start + last < args.hours * 3600:
            began, judge = time.time(), rng.sample(reserve, args.judge)
            everyone = chain(
                composed(params, ancestor, deltas, groups, genomes), [ancestor]
            )
            notes = judge_notes(
                model,
                tok,
                everyone,
                judge,
                args.max_new,
                args.device,
                args.batch,
                dtype,
            )
            *marks, reference = [summary(judge, n) for n in notes]
            for history, m in zip(judged, marks, strict=True):
                # écart à l'ancêtre sur ce lot : la difficulté du lot s'annule
                history.append(m[key] - reference[key])
            fitness = [sum(h) / len(h) for h in judged]
            kept, children = next_generation(
                genomes, fitness, rng, args.elite, args.sigma
            )
            kept = proven_first(kept, judged)
            top = kept[0]  # mieux formée des élites jugées deux fois au moins ; à égalité, le sort a décidé
            best = genomes[top]
            row = {
                "generation": count,
                "minutes": (time.time() - start) / 60,
                "best": top,
                "ancestor": reference,
                "individuals": [
                    {"genome": g, "fitness": f, "judged": list(h), **m}
                    for g, f, h, m in zip(genomes, fitness, judged, marks)
                ],
            }
            compose(
                params, ancestor, deltas, best, groups
            )  # poids du meilleur, pour les bancs : récrits à chaque génération
            torch.save(
                {k: v.cpu() for k, v in model.state_dict().items()}, weights_path
            )
            if (
                guard and (count + 1) % args.guard_every == 0
            ):  # au journal seulement ; le modèle porte le meilleur
                (checked,) = bench(
                    model, tok, [params], guard, args.device, args.batch, dtype
                )
                row["guard"] = {"ancestor": guarded, "best": checked}
            logged = metrics(row, key)
            values = [
                float(n == 1) if key == "right" else n for n in notes[-1]
            ]  # l'ancêtre, problème par problème
            spread = 100 * statistics.pstdev(values) / math.sqrt(len(values))
            print(
                f"génération {count} : {measure} sur un lot de {len(judge)} (plus haut = mieux ; écart type d'une note sur ce lot ±{spread:.1f} points) : "
                f"meilleur {logged['lot_best']:.1f} % (forme {logged['fitness_best']:+.1f} points sur l'ancêtre, sur {logged['judgments_best']} lot(s)), "
                f"population {logged['lot_mean']:.1f} % en moyenne (pire {logged['lot_min']:.1f}), ancêtre {logged['lot_ancestor']:.1f} %"
                + (
                    f" ; le meilleur d'avant sur ce lot neuf {logged['lot_previous_best']:.1f} % ({logged['gap_previous_best_ancestor']:+.1f} points sur l'ancêtre, sans biais de sélection)"
                    if count
                    else ""
                )
                + f" ; diversité des gènes {logged['diversity']:.3f} (0 : tous pareils) ; {row['minutes']:.0f} min\n"
                "  meilleur par tâche (ancêtre) : "
                + ", ".join(
                    f"{t} {100 * v:.1f} ({100 * reference[tasks_key][t]:.1f})"
                    for t, v in sorted(marks[top][tasks_key].items())
                )
                + " ; coefficient moyen du meilleur par acquis (0 : rien, 1 : tout l'acquis) : "
                + ", ".join(
                    f"{name} {sum(r) / len(r):.2f}" for name, r in zip(names, best)
                ),
                flush=True,
            )
            if count == 0:
                labels = [
                    "ancêtre",
                    *(f"{name} seule" for name in names),
                    "moyenne des acquis",
                    "somme des acquis",
                ]
                print(
                    "  repères sur le même lot : "
                    + ", ".join(
                        f"{label} {100 * m[key]:.1f}" for label, m in zip(labels, marks)
                    )
                    + " %",
                    flush=True,
                )
            if "guard" in row:
                print(
                    f"garde (MBPP+ B, plus haut = mieux) : meilleur {100 * row['guard']['best']:.1f} %, ancêtre {100 * guarded:.1f} %",
                    flush=True,
                )
            log.write(json.dumps(row) + "\n")
            log.flush()
            track(mlflow, "log_metrics", logged, step=count)
            count, last = count + 1, time.time() - began
            genomes = [genomes[i] for i in kept] + children
            judged = [judged[i] for i in kept] + [[] for _ in children]
        assert count, "aucune génération n'a tenu dans --hours"
        # note finale sur les problèmes tenus à part : le meilleur, chaque lignée seule, la moyenne des acquis, l'ancêtre
        labels = [
            "best",
            *(f"lineage{k}" for k in range(len(deltas))),
            "mean",
            "ancestor",
        ]
        everyone = chain(
            composed(params, ancestor, deltas, groups, [best, *seeds]), [ancestor]
        )
        notes = judge_notes(
            model, tok, everyone, held, args.max_new, args.device, args.batch, dtype
        )
        final = {
            label: summary(held, n) for label, n in zip(labels, notes, strict=True)
        }
        log.write(
            json.dumps(
                {"final": final, "genome": best, "generations": count, "acquis": names}
            )
            + "\n"
        )
        held_metrics = {}
        for label, result in final.items():
            held_metrics |= flat(f"held_{label}", result)
        track(mlflow, "log_metrics", held_metrics, step=count)
        track(mlflow, "end_run")
    torch.save(
        {
            "generation": row["generation"],
            "individuals": row["individuals"],
            "best": row["best"],
            "acquis": names,
        },
        population_path,
    )

    def both(marks, task=None):
        """Part entièrement juste / note moyenne, en %, globale ou d'une tâche."""
        if task is None:
            return f"{100 * marks['right']:.1f} / {100 * marks['score']:.1f}"
        return (
            f"{100 * marks['tasks_right'][task]:.1f} / {100 * marks['tasks'][task]:.1f}"
        )

    lines = [
        f"fin : {count} générations, {(time.time() - start) / 60:.0f} min ; sur les {len(held)} problèmes tenus à part, entièrement justes / note moyenne en % (plus haut = mieux) :",
        f"  meilleur {both(final['best'])} ; ancêtre {both(final['ancestor'])} ; moyenne des acquis {both(final['mean'])} ; lignées seules "
        + ", ".join(
            f"{name} {both(final[f'lineage{k}'])}" for k, name in enumerate(names)
        ),
    ]
    for task in sorted(final["best"]["tasks"]):
        lone = max(
            range(len(names)), key=lambda k: final[f"lineage{k}"]["tasks_right"][task]
        )
        lines.append(
            f"  {task} : meilleur {both(final['best'], task)}, ancêtre {both(final['ancestor'], task)}, "
            f"meilleure lignée seule ({names[lone]}) {both(final[f'lineage{lone}'], task)}, moyenne des acquis {both(final['mean'], task)}"
        )
    print(
        "\n".join(lines)
        + f"\n  poids du meilleur (float32) : {weights_path} ; dernière population : {population_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
