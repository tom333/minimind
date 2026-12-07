"""
Étude 61, diagnostic avant la fusion jugée sur les bogues (docs/etudes/scripts/61/choix.txt, règle 3) : ce que décident
les modèles fusionnés sur les tâches « corriger un bogue dans un fichier complet » (corpus/bogues.py), lu en une passe
avant par tâche, sans rien écrire ni exécuter.

  décision    la fonction juste recopie la version boguée du fichier, sauf au bogue (un token injecté) ; en marche 2,
              il faut d'abord nommer la fonction à récrire (la coupable). Jetons de décision : ceux où la réponse juste
              et la même réponse avec le bogue du fichier (tokenisées chacune seule) diffèrent ; en marche 2, aussi ceux
              du nom de la fonction.
  lecture     le modèle lit [BOS], l'énoncé, puis la réponse juste (forçage par l'enseignant) ; par tâche :
                marge       log p(jeton juste) − log p(jeton du bogue) au premier jeton de décision, en nats (> 0 : il
                            préfère corriger à recopier le bogue) ;
                correction  perte sur les jetons de décision du bogue, en nats (−log p de la correction entière) ;
                nom         marche 2 : perte sur les jetons du nom, en nats ;
                justes      à chaque jeton de décision de la correction (et du nom), le jeton juste est le plus probable ;
                réponse     perte moyenne sur toute la réponse, en nats par token (la recopie comprise).
  modèles     enfants de trainer/fusion.py (ancêtre + Σ coefficient × acquis) : les génomes de départ de fusion.py
              (l'ancêtre, chaque lignée seule, la moyenne et la somme des acquis), puis le génome retenu d'une série de
              fusion.py (--fusion).
  RoPE        --rope : tables d'un génome de trainer/genes_rope.py pour les énoncés de plus de SHORT tokens (règle
              d'emploi de l'étude 60), tables d'origine en dessous ; --window N à la place : le modèle ne lit que les N
              derniers tokens de ces énoncés longs (tables d'origine).
  tâches      celles dont la fonction (même corps, 3 lignes au moins) a servi aux tâches des niches des lignées
              (dataset/code/voir/fonctions.jsonl) sont écartées : les lignées ont pu les apprendre.
Résumé : par modèle, moyennes sur toutes les tâches, par marche et par longueur d'énoncé ; face à l'ancêtre, tâches aux
décisions justes gagnées et perdues (test du signe bilatéral) et écart moyen de marge ; fidélité du jeu de tâches :
corrélation des rangs des modèles (marge moyenne, part juste) entre deux moitiés des tâches tirées au hasard ;
complémentarité (choix.txt, règle 3) : part des tâches où le point de départ (la fusion, ou l'ancêtre) se trompe et où
un autre modèle (la somme des acquis exceptée) a toutes ses décisions justes ; GO = 5 % au moins.
Lectures tâche par tâche dans out/evolution/<nom>.json ; un run MLflow (--mlflow_experiment).

Usage : cd trainer && python fusion_bogues.py ancetre.pth@fiche.json ../out/evolution/niches_s1_population.pt --device cuda --dtype bfloat16 …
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

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from trainer.evolution import ROOT, correlation, track, tracker
from trainer.fusion import compose, first_population, load_deltas, merge_groups
from trainer.genes_rope import install, load_genome
from trainer.provenance import git_commit

MARK = "# Fixed version\n"  # corpus/bogues.py : la fonction juste suit, dans l'énoncé puis dans la réponse
SHORT = 1792  # énoncés de 1 792 tokens au plus (sans BOS) : tables d'origine (règle d'emploi de l'étude 60)
FUNCTIONS = os.path.join(
    ROOT, "dataset", "code", "voir", "fonctions.jsonl"
)  # fonctions des tâches des niches
GO = 0.05  # complémentarité qui justifie la recherche (choix.txt, règle 3)
BROKEN = (
    "somme",
)  # repère cassé (perte de la réponse ~13 nats par token), hors de la complémentarité


def seen_by_niches(tasks, path=FUNCTIONS):
    """Rangs des tâches (format des tâches de corpus/bogues.py, champ body) dont la fonction, au même corps (3 lignes au
    moins, blancs de fin de ligne non comptés), a servi aux tâches des niches (docs/etudes/scripts/59/controle_niches.py)."""
    norm = lambda lines: "\n".join(x.rstrip() for x in lines)  # noqa: E731
    with open(path, encoding="utf-8") as f:
        niche = {norm(g["body"]) for g in map(json.loads, f) if len(g["body"]) >= 3}
    return {
        i
        for i, t in enumerate(tasks)
        if "body" in t and norm(t["body"].strip("\n").split("\n")) in niche
    }


def buggy_answer(prompt, answer):
    """La réponse avec le bogue du fichier, ou None s'il n'est pas retrouvé. La fonction juste (ce qui suit « # Fixed
    version » dans l'énoncé, puis la réponse) est cherchée dans le fichier à sa première ligne ; sa version boguée a les
    mêmes lignes sauf une (blancs de fin de ligne non comptés). Seuls les caractères qui diffèrent sont remplacés."""
    cut = prompt.rindex(MARK)
    fixed = prompt[cut + len(MARK) :] + answer
    lines = fixed.rstrip("\n").split("\n")
    at = prompt.find(lines[0] + "\n")
    while 0 <= at < cut:
        found = prompt[at:cut].split("\n")[: len(lines)]
        diff = [
            i for i, (a, b) in enumerate(zip(lines, found)) if a.rstrip() != b.rstrip()
        ]
        if (
            (at == 0 or prompt[at - 1] == "\n")
            and len(found) == len(lines)
            and len(diff) == 1
        ):
            a, b = lines[diff[0]].rstrip(), found[diff[0]].rstrip()
            p = len(os.path.commonprefix([a, b]))
            s = len(os.path.commonprefix([a[p:][::-1], b[p:][::-1]]))
            o = (
                sum(len(line) + 1 for line in lines[: diff[0]])
                + p
                - (len(fixed) - len(answer))
            )  # le bogue, dans la réponse
            return (
                answer[:o] + b[p : len(b) - s] + answer[o + len(a) - p - s :]
                if o >= 0
                else None
            )
        at = prompt.find(lines[0] + "\n", at + 1)
    return None


def decisions(task, tok):
    """Ce que lit le modèle pour une tâche « bogues » (format des tâches ou du banc de corpus/bogues.py) et où sont ses
    jetons de décision, dans la réponse : la correction de first à stop (premier jeton où la réponse juste et la réponse
    boguée diffèrent, jusqu'à leur fin commune ; au moins un jeton), « bug » le jeton de la réponse boguée à la place de
    first, « name » les premiers jetons qui écrivent le nom de la fonction (marche 2 ; 0 en marche 1). None si le bogue
    n'est pas retrouvé dans le fichier (buggy_answer)."""
    prompt, answer = (
        task["prompt"],
        task["solution"] if "solution" in task else task["canonical_solution"],
    )
    buggy = buggy_answer(prompt, answer)
    if buggy is None:
        return None
    enc = tok(answer, add_special_tokens=False, return_offsets_mapping=True)
    ids, other = enc.input_ids, tok(buggy, add_special_tokens=False).input_ids
    limit = min(len(ids), len(other))
    first = next((j for j, (x, y) in enumerate(zip(ids, other)) if x != y), limit)
    if first == limit:  # l'une prolonge l'autre : pas de jeton où choisir
        return None
    same = next(
        (k for k in range(limit - first) if ids[-1 - k] != other[-1 - k]), limit - first
    )  # jetons communs à la fin
    named = re.match(r"\s*\w+", answer).end() if task["rung"] == 2 else 0
    head = tok(prompt, add_special_tokens=False).input_ids
    return {
        "prompt": [tok.bos_token_id] + head,
        "answer": ids,
        "first": first,
        "stop": max(first + 1, len(ids) - same),
        "bug": other[first],
        "name": sum(start < named for start, _ in enc.offset_mapping),
        "rung": task["rung"],
        "long": len(head) > SHORT,
    }


@torch.no_grad()
def read(model, items, device, dtype=torch.float32, rope=None, window=0):
    """Chaque tâche (decisions) lue par le modèle tel qu'il est, une tâche par passe avant : [BOS], l'énoncé, puis la
    réponse juste sans son dernier jeton ; chaque position de la réponse prédit le jeton suivant. Tables de `rope`
    (génome de genes_rope.py) pour les énoncés longs, d'origine pour les autres ; sans `rope`, `window` > 0 : des
    énoncés longs, [BOS] puis leurs `window` derniers tokens seulement. Le modèle garde ensuite les tables d'origine.
    Rend, dans l'ordre des tâches : marge, correction et fix_right, nom et name_right (None en marche 1), réponse (voir
    l'en-tête)."""
    amp = torch.autocast(
        "cuda",
        dtype=dtype,
        enabled=dtype != torch.float32 and device.startswith("cuda"),
    )
    original, out = load_genome("identite", model), [None] * len(items)
    long = [rope is not None and it["long"] for it in items]
    for tables, flag in ((original, False), (rope, True)):
        rows = [i for i, is_long in enumerate(long) if is_long == flag]
        if not rows:
            continue
        install(model, tables)
        with amp:  # un seul contexte : les poids convertis en demi-précision le sont une fois pour toutes ces tâches
            for i in rows:
                it = items[i]
                prompt = it["prompt"]
                if window and rope is None and it["long"]:
                    prompt = prompt[:1] + prompt[1:][-window:]
                ids = torch.tensor([prompt + it["answer"][:-1]], device=device)
                logp = (
                    model(ids, logits_to_keep=len(it["answer"]))
                    .logits[0]
                    .float()
                    .log_softmax(-1)
                )
                y = torch.tensor(it["answer"], device=device)
                nll, best = -logp.gather(-1, y[:, None])[:, 0], logp.argmax(-1) == y
                f, s, n = it["first"], it["stop"], it["name"]
                out[i] = {
                    "margin": float(logp[f, y[f]] - logp[f, it["bug"]]),
                    "fix": float(nll[f:s].sum()),
                    "fix_right": bool(best[f:s].all()),
                    "name": float(nll[:n].sum()) if n else None,
                    "name_right": bool(best[:n].all()) if n else None,
                    "answer": float(nll.mean()),
                }
    install(model, original)
    return out


def right(r):
    """Décisions toutes justes : la correction, et le nom en marche 2."""
    return r["fix_right"] and r["name_right"] is not False


def summary(readings):
    """Moyennes de lectures (read) : marge (nats, plus haut = mieux), part des tâches où elle est positive, part des tâches
    aux décisions toutes justes, perte de la correction (nats) et de la réponse (nats par token), plus bas = mieux ; part
    des noms justes s'il y a des tâches de marche 2."""
    named = [r["name_right"] for r in readings if r["name_right"] is not None]
    out = {
        "tasks": len(readings),
        "margin": statistics.fmean(r["margin"] for r in readings),
        "prefers_fix": statistics.fmean(r["margin"] > 0 for r in readings),
        "right": statistics.fmean(right(r) for r in readings),
        "fix": statistics.fmean(r["fix"] for r in readings),
        "answer": statistics.fmean(r["answer"] for r in readings),
    }
    return out | ({"name_right": statistics.fmean(named)} if named else {})


def scopes(items):
    """Rangs des tâches de chaque partie du résumé : toutes, par marche, par longueur d'énoncé (SHORT tokens au plus, ou
    plus) ; les parties vides sont omises."""
    parts = {
        "all": list(range(len(items))),
        "rung1": [i for i, it in enumerate(items) if it["rung"] == 1],
        "rung2": [i for i, it in enumerate(items) if it["rung"] == 2],
        "short": [i for i, it in enumerate(items) if not it["long"]],
        "long": [i for i, it in enumerate(items) if it["long"]],
    }
    return {scope: rows for scope, rows in parts.items() if rows}


def sign_test(wins, losses):
    """Test du signe bilatéral sur les cas discordants."""
    n, k = wins + losses, min(wins, losses)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0


def versus(readings, base):
    """Face à `base` (l'ancêtre), tâche par tâche : tâches aux décisions toutes justes gagnées et perdues, test du signe ;
    écart moyen de marge et son erreur type."""
    won = sum(right(r) and not right(b) for r, b in zip(readings, base, strict=True))
    lost = sum(right(b) and not right(r) for r, b in zip(readings, base, strict=True))
    gaps = [r["margin"] - b["margin"] for r, b in zip(readings, base)]
    spread = statistics.stdev(gaps) / math.sqrt(len(gaps)) if len(gaps) > 1 else 0.0
    return {
        "won": won,
        "lost": lost,
        "p": sign_test(won, lost),
        "margin_gap": statistics.fmean(gaps),
        "margin_gap_se": spread,
    }


def halves(readings, seed):
    """Fidélité du jeu de tâches : les tâches coupées en deux moitiés au hasard (graine `seed`), corrélation des rangs
    des modèles (Spearman, evolution.correlation) entre les moitiés, pour la marge moyenne et la part des décisions
    justes. 1 : même classement des modèles sur les deux moitiés ; 0 : sans rapport."""
    count = len(next(iter(readings.values())))
    order = random.Random(seed).sample(range(count), count)
    a, b = order[: count // 2], order[count // 2 :]
    out = {}
    for key, value in (("margin", lambda r: r["margin"]), ("right", right)):
        means = [
            [
                statistics.fmean(value(rows[i]) for i in part)
                for rows in readings.values()
            ]
            for part in (a, b)
        ]
        out[key] = correlation(*means)
    return out


def complementarity(readings, start):
    """Ce qu'une fusion pourrait gagner sur le point de départ `start` : tâches où il n'a pas toutes ses décisions justes
    et où un autre modèle (hors BROKEN) les a ; part de toutes les tâches ; et, pour chaque autre modèle, combien de ces
    tâches il a justes (qui répare quoi). go : part ≥ GO."""
    others = [k for k in readings if k != start and k not in BROKEN]
    gained = [
        i
        for i, r in enumerate(readings[start])
        if not right(r) and any(right(readings[k][i]) for k in others)
    ]
    share = len(gained) / len(readings[start])
    return {
        "start_right": sum(map(right, readings[start])),
        "others_only": len(gained),
        "share": share,
        "go": share >= GO,
        "by_model": {k: sum(right(readings[k][i]) for i in gained) for k in others},
    }


def metrics(report, duels, fidelity, complements=None):
    """Les mesures MLflow du diagnostic : par modèle et par partie, la marge, les pertes (nats) et les parts (en %) ; face
    à l'ancêtre, gagnées, perdues, p et écart de marge ; fidélité du jeu de tâches ; complémentarité par point de départ."""
    out, shares = {}, ("prefers_fix", "right", "name_right")
    for label, parts in report.items():
        for scope, marks in parts.items():
            out |= {
                f"{label}_{scope}_{key}": 100 * v if key in shares else v
                for key, v in marks.items()
            }
    for label, duel in duels.items():
        out |= {f"{label}_vs_ancetre_{key}": v for key, v in duel.items()}
    for start, c in (complements or {}).items():
        out |= {
            f"complementarity_{start}_{key}": float(c[key])
            for key in ("start_right", "others_only", "share", "go")
        }
    return out | {f"fidelity_{key}": v for key, v in fidelity.items()}


def line(label, marks, duel=None):
    """Une ligne du journal pour un modèle (summary de toutes ses tâches, et versus s'il n'est pas l'ancêtre)."""
    text = (
        f"{label} : marge {marks['margin']:+.2f} nats (0 : indifférent entre corriger et recopier le bogue ; plus haut = mieux), "
        f"préfère la correction sur {100 * marks['prefers_fix']:.1f} % des tâches, décisions toutes justes {100 * marks['right']:.1f} % (plus haut = mieux), "
        f"perte de la correction {marks['fix']:.2f} nats, de la réponse {marks['answer']:.3f} nats par token (plus bas = mieux)"
    )
    if "name_right" in marks:
        text += f", nom juste (marche 2) {100 * marks['name_right']:.1f} %"
    if duel:
        text += (
            f" ; face à l'ancêtre : décisions justes {duel['won']} gagnées, {duel['lost']} perdues (p = {duel['p']:.3f}), "
            f"marge {duel['margin_gap']:+.2f} ± {duel['margin_gap_se']:.2f} nats"
        )
    return text


def main(argv=None):
    from transformers import AutoTokenizer

    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    from trainer.eval_experts import load_weights

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "model", help="poids.pth@fiche.json de l'ancêtre, celui de la série des acquis"
    )
    parser.add_argument(
        "series",
        help="population.pt de la série des acquis (evolution.py : poids des lignées en float32, avec leur niche)",
    )
    parser.add_argument(
        "--fusion",
        default=os.path.join(ROOT, "out", "evolution", "fusion_s1.jsonl"),
        help="journal d'une série de fusion.py sur les mêmes acquis : son génome retenu (dernière ligne) est lu aussi ; vide : aucun",
    )
    parser.add_argument(
        "--tasks",
        default=os.path.join(ROOT, "dataset", "code", "voir", "taches_bogues.jsonl"),
        help="tâches « bogues » de corpus/bogues.py (défaut : la niche, fichiers 0-79 ; le banc dataset/bancs/bogues.jsonl reste aux verdicts)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="les premières tâches seulement ; 0 : toutes",
    )
    parser.add_argument(
        "--rope",
        default="",
        help=f"génome de genes_rope.py (.json) ou schéma connu (identite, pi, ntk, yarn) pour les énoncés de plus de {SHORT} tokens ; vide : tables d'origine pour tous",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=0,
        help=f"sans --rope : des énoncés de plus de {SHORT} tokens, le modèle ne lit que les N derniers ; 0 : l'énoncé entier",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="graine des deux moitiés de la fidélité"
    )
    parser.add_argument(
        "--mlflow_experiment",
        default="minimind-evolution",
        help="expérience MLflow (serveur MINIMIND_MLFLOW_URI), un run nommé --name ; vide : pas de suivi",
    )
    parser.add_argument("--out_dir", default=os.path.join(ROOT, "out", "evolution"))
    parser.add_argument(
        "--dtype",
        default="float32",
        choices=["float32", "bfloat16"],
        help="précision des calculs sur la carte (les poids restent en float32)",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--name", default="diagnostic_bogues")
    args = parser.parse_args(argv)
    path, _, fiche = args.model.partition("@")
    start = time.time()
    with open(fiche) as f:
        meta = json.load(f)
    tok = AutoTokenizer.from_pretrained(
        os.path.join(ROOT, "dataset", meta["tokenizer"])
    )
    with open(args.tasks, encoding="utf-8") as f:
        tasks = [json.loads(line) for line in f]
    tasks = tasks[: args.limit] if args.limit else tasks
    seen = seen_by_niches(tasks)
    found = [None if i in seen else decisions(t, tok) for i, t in enumerate(tasks)]
    lost = [i for i, it in enumerate(found) if it is None and i not in seen]
    rows = [i for i, it in enumerate(found) if it is not None]
    items = [found[i] for i in rows]
    assert len(items) >= 2, (
        "il faut deux tâches lues au moins (fidélité : deux moitiés)"
    )
    model = MiniMindForCausalLM(
        MiniMindConfig(vocab_size=len(tok), **meta.get("config", {}))
    )
    model.load_state_dict(load_weights(path))
    model = model.to(
        args.device
    ).eval()  # les poids gardent requires_grad : l'autocast met en cache leur conversion (fusion.py)
    params, dtype = list(model.parameters()), getattr(torch, args.dtype)
    ancestor = [
        p.detach().clone() for p in params
    ]  # sur l'appareil, en float32, à côté des acquis
    deltas, names = load_deltas(args.series, ancestor)
    groups = merge_groups(model)
    labels = [
        "ancetre",
        *(f"lignee{k}" for k in range(len(deltas))),
        "moyenne",
        "somme",
    ]
    genomes = dict(
        zip(
            labels,
            first_population(
                len(deltas) + 3, len(deltas), max(groups) + 1, 0.0, random.Random(0)
            ),
            strict=True,
        )
    )
    if args.fusion:
        with open(args.fusion, encoding="utf-8") as f:
            last = json.loads(f.read().splitlines()[-1])
        assert last["acquis"] == names, (
            "le génome de --fusion dose d'autres acquis que ceux de la série"
        )
        genomes["fusion"] = last["genome"]
    rope = load_genome(args.rope, model) if args.rope else None
    print(
        f"tâches : {len(items)} lues sur {len(tasks)} ({len(seen)} écartées, fonction vue par les niches ; {len(lost)} au bogue introuvable dans le fichier) ; "
        f"{sum(it['rung'] == 2 for it in items)} de marche 2 ; {sum(it['long'] for it in items)} énoncés de plus de {SHORT} tokens, lus "
        + (
            f"avec les tables {args.rope}"
            if args.rope
            else f"par la fenêtre des {args.window} derniers tokens"
            if args.window
            else "en entier, tables d’origine"
        )
        + " ; "
        f"modèles : {', '.join(genomes)} ; acquis : {', '.join(names)}",
        flush=True,
    )
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"{args.name}.json")
    stdout = os.path.realpath(
        "/proc/self/fd/1"
    )  # le journal texte, si la sortie est redirigée vers un fichier
    files = [os.path.relpath(p, ROOT) for p in (stdout,) if os.path.isfile(p)] + [
        os.path.relpath(out_path, ROOT)
    ]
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
    readings, parts = {}, scopes(items)
    for label, genome in genomes.items():
        compose(params, ancestor, deltas, genome, groups)
        readings[label] = read(model, items, args.device, dtype, rope, args.window)
        marks = summary(readings[label])
        duel = (
            versus(readings[label], readings["ancetre"]) if label != "ancetre" else None
        )
        niche = f" ({names[int(label[6:])]})" if label.startswith("lignee") else ""
        print(
            line(label + niche, marks, duel)
            + f" ; {(time.time() - start) / 60:.0f} min",
            flush=True,
        )
    report = {
        label: {scope: summary([r[i] for i in idx]) for scope, idx in parts.items()}
        for label, r in readings.items()
    }
    duels = {
        label: versus(r, readings["ancetre"])
        for label, r in readings.items()
        if label != "ancetre"
    }
    fidelity = halves(readings, args.seed)
    for scope in parts:
        print(
            f"{scope} ({len(parts[scope])} tâches), marge en nats / décisions toutes justes en % : "
            + ", ".join(
                f"{label} {marks[scope]['margin']:+.2f} / {100 * marks[scope]['right']:.1f}"
                for label, marks in report.items()
            ),
            flush=True,
        )
    print(
        f"fidélité du jeu de tâches : deux moitiés de {len(items) // 2} tâches tirées au hasard, corrélation des rangs des {len(readings)} modèles "
        f"(1 : même classement, 0 : sans rapport) : marge {fidelity['margin']:+.2f}, décisions justes {fidelity['right']:+.2f} ; {(time.time() - start) / 60:.0f} min",
        flush=True,
    )
    complements = {
        s: complementarity(readings, s) for s in ("fusion", "ancetre") if s in readings
    }
    for s, c in complements.items():
        print(
            f"complémentarité, point de départ {s} (décisions toutes justes sur {c['start_right']} tâches) : {c['others_only']} tâches "
            f"({100 * c['share']:.1f} %) qu'il manque et qu'un autre modèle réussit → {'go' if c['go'] else 'no-go'} (go : {100 * GO:.0f} % au moins) ; "
            + ", ".join(
                f"{k} {v}"
                for k, v in sorted(c["by_model"].items(), key=lambda kv: -kv[1])
            ),
            flush=True,
        )
    shown = [
        {
            "row": i,
            "rung": it["rung"],
            "tokens": len(it["prompt"]) - 1,
            "long": it["long"],
            "fix": tok.decode(it["answer"][it["first"] : it["stop"]]),
            "bug": tok.decode([it["bug"]]),
        }
        for i, it in zip(rows, items)
    ]
    with open(out_path, "w", encoding="utf-8") as f:
        result = {
            "tasks": args.tasks,
            "rope": rope,
            "acquis": names,
            "genomes": genomes,
            "items": shown,
            "readings": readings,
            "summary": report,
            "versus": duels,
            "fidelity": fidelity,
            "complementarity": complements,
            "window": args.window,
        }
        json.dump(
            result
            | {
                "seen": sorted(seen),
                "skipped": lost,
                "minutes": (time.time() - start) / 60,
            },
            f,
            ensure_ascii=False,
        )
    track(
        mlflow,
        "log_metrics",
        metrics(report, duels, fidelity, complements)
        | {
            "tasks_read": len(items),
            "tasks_seen": len(seen),
            "minutes": (time.time() - start) / 60,
        },
    )
    track(mlflow, "end_run")
    print(f"lectures tâche par tâche : {out_path}", flush=True)


if __name__ == "__main__":
    main()
