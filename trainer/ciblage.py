"""
Acquis ciblé : ne garder de l'acquis d'une lignée (δ = ses poids − ceux de l'ancêtre, population.pt d'evolution.py) que
la part qui sert sa tâche et pèse peu sur l'écriture ordinaire. Aucun gradient : des passes avant de l'ancêtre, des
masques, des évaluations. δ est lu par fusion.load_deltas, en bfloat16 (chaque δ à 0,4 % près).

  activité  valeur efficace de chaque composante de l'entrée de chaque couche linéaire (crochets), aux positions où
            l'ancêtre écrit : la réponse de référence de --sample problèmes de la tâche de la lignée, tirés parmi les
            problèmes vécus (l'énoncé est lu, sans être compté), puis les fonctions d'auteur entières de ces mêmes
            problèmes, l'écriture ordinaire : les deux sortes de textes qu'apprend une lignée (evolution.py).
  masques   par tableau de poids, à taux fixé (--rates : part des éléments de δ gardée, les mieux notés) :
              ciblé   |δ| × activité tâche ÷ activité code de la composante d'entrée : proche de la note de Wanda (Sun
                      et al. 2024, |poids| × activité de l'entrée), ici sur δ et avec le rapport de deux activités. Un
                      tableau qui n'est pas la matrice d'une couche linéaire (normalisations) est noté par |δ| seul ;
                      les plongements, partagés avec la sortie, le sont par l'entrée de la sortie ;
              taille  |δ| : l'élagage par la taille de TIES (Yadav et al. 2023) ;
              hasard  tirage uniforme : celui de DARE (Yu et al. 2024), sans sa remise à l'échelle.
            Variante = ancêtre + masque × δ. Repères, par le même chemin : l'ancêtre (taux 0) et la lignée (taux 1).
  mesures   chaque variante écrit en glouton les problèmes tenus à part (evolution.judge_notes ; même partage que la
            série des acquis : mêmes --problems, --held, --reserve, et sa graine en --split_seed), notés par tâche ; et
            lit en lecture forcée (loss par token de la suite, l'énoncé lu sans être compté) les fonctions d'auteur
            tenues à part et les solutions de référence de HumanEval+.
  fin       variantes gardées en float32 au format population.pt d'evolution.py, pour trainer/banc_code.py
            (« <nom>_population.pt#0 ») et pour fusion.py ; mesures dans out/evolution/<nom>.json et dans MLflow (un
            run par série, --mlflow_experiment, serveur MINIMIND_MLFLOW_URI).

Usage : cd trainer && python ciblage.py ancetre.pth@fiche.json ../out/evolution/niches_s1_population.pt 2 [--device cuda] …
"""

import argparse
import json
import math
import os
import random
import statistics
import sys
import time
from functools import partial

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from trainer.evolution import (
    ROOT,
    TASKS,
    judge_notes,
    load_problems,
    set_aside,
    track,
    tracker,
)
from trainer.fusion import flat, load_deltas, summary
from trainer.provenance import git_commit

HUMANEVAL = os.path.join(ROOT, "dataset", "bancs", "humanevalplus.jsonl")
# sortes de masque, et leur nom à l'affichage
KINDS = {"targeted": "ciblé", "size": "taille", "random": "hasard"}


def tokens(tok, prompt, body):
    """Les tokens de ce qui est lu (le début du document, puis `prompt`) et ceux de la suite (`body`)."""
    head = [tok.bos_token_id] + tok(prompt, add_special_tokens=False).input_ids
    return head, tok(body, add_special_tokens=False).input_ids


@torch.no_grad()
def activity(model, tok, pairs, device):
    """Activité de l'entrée de chaque couche linéaire du modèle sur des textes (lu, suite) : valeur efficace de chaque
    composante aux positions qui écrivent la suite (du dernier token lu à l'avant-dernier de la suite : celles que
    compte `reading`). Rend {rang de la matrice de la couche dans model.parameters() : activité de ses entrées}."""
    rank = {id(p): i for i, p in enumerate(model.parameters())}
    sums, count = {}, 0
    start = 0  # première position comptée du texte en cours, lue par les crochets

    def hook(i, module, inputs):
        x = inputs[0][0, start:-1].float()
        sums[i] = sums.get(i, 0) + x.pow(2).sum(0)

    hooks = [
        m.register_forward_pre_hook(partial(hook, rank[id(m.weight)]))
        for m in model.modules()
        if isinstance(m, torch.nn.Linear)
    ]
    for prompt, body in pairs:
        head, body = tokens(tok, prompt, body)
        start, count = len(head) - 1, count + len(body)
        model(torch.tensor([head + body], device=device))
    for h in hooks:
        h.remove()
    return {i: (s / count).sqrt() for i, s in sums.items()}


def mask(d, ratio, kind, rate, generator):
    """Masque d'un tableau `d` de l'acquis : ses round(rate × taille) éléments les mieux notés (compte exact). Note :
    |δ| (« size ») ; |δ| × `ratio` de la composante d'entrée (« targeted » ; |δ| seul si `ratio` est None, le tableau
    n'étant pas la matrice d'une couche linéaire) ; tirage uniforme de `generator` (« random »)."""
    if kind == "random":
        score = torch.rand(d.shape, generator=generator, device=d.device)
    else:
        score = d.float().abs()
        if kind == "targeted" and ratio is not None:
            score = score * ratio
    out = torch.zeros(d.numel(), dtype=torch.bool, device=d.device)
    out[score.flatten().topk(round(rate * d.numel())).indices] = True
    return out.view(d.shape)


@torch.no_grad()
def variants(params, ancestor, delta, ratios, plan, seed):
    """Chaque variante du plan [(sorte de masque, taux)], écrite à son tour dans `params`, qui est rendu (pour
    judge_notes d'evolution.py, comme fusion.composed) : ancêtre + masque × acquis, tableau par tableau. Taux 0 :
    l'ancêtre à l'identique ; taux 1 : la lignée. Le hasard repart de `seed` à chaque variante : comme ceux des deux
    autres sortes, ses masques s'emboîtent d'un taux à l'autre (les 10 % sont dans les 30 %)."""
    for kind, rate in plan:
        generator = torch.Generator(device=params[0].device).manual_seed(seed)
        for i, (p, a, d) in enumerate(zip(params, ancestor, delta, strict=True)):
            p.copy_(a).add_(d * mask(d, ratios.get(i), kind, rate, generator))
        yield params


@torch.no_grad()
def reading(model, tok, pairs, device):
    """Lecture forcée de textes (lu, suite) : loss moyenne par token de la suite, en nats (plus bas = mieux) ; ce qui
    est lu n'est pas compté."""
    total = count = 0
    for prompt, body in pairs:
        head, body = tokens(tok, prompt, body)
        x = torch.tensor([head + body], device=device)
        y = torch.tensor([[-100] * len(head) + body], device=device)
        total += model(x, labels=y).loss.item() * len(body)
        count += len(body)
    return total / count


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
        help="population.pt de la série des acquis (evolution.py --niches 1 : poids des lignées en float32, avec leur niche)",
    )
    parser.add_argument(
        "lineage",
        type=int,
        help="rang de la lignée dans la population : son acquis est ciblé sur sa niche",
    )
    parser.add_argument(
        "--rates",
        default="0.1,0.3",
        help="parts de chaque tableau de l'acquis gardées, séparées par des virgules",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=1024,
        help="problèmes vécus de la tâche lus par l'ancêtre pour l'activité : leur réponse de référence (5 tokens en médiane pour predire), puis leur fonction d'auteur",
    )
    parser.add_argument(
        "--problems",
        default=os.path.join(ROOT, "dataset", "code", "voir", "taches.jsonl"),
    )
    parser.add_argument(
        "--held",
        type=int,
        default=1024,
        help="problèmes tenus à part : notes et code lu en lecture forcée (même valeur que la série des acquis)",
    )
    parser.add_argument(
        "--reserve",
        type=int,
        default=4096,
        help="problèmes réservés au jugement, écartés ici (même valeur que la série des acquis)",
    )
    parser.add_argument(
        "--split_seed",
        type=int,
        default=0,
        help="graine du partage des problèmes : le --seed de la série des acquis (sinon, des problèmes vécus par la lignée passent à la note)",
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
        help="précision de l'écriture sur la carte (poids, activité et lecture forcée restent en float32)",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="graine du tirage des problèmes lus pour l'activité et des masques au hasard",
    )
    parser.add_argument("--name", default="ciblage")
    args = parser.parse_args(argv)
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
    # les poids gardent requires_grad, comme dans fusion.py (cache de l'autocast)
    model = model.to(args.device).eval()
    params = list(model.parameters())
    ancestor = [p.detach().clone() for p in params]
    (delta,), (name,) = load_deltas(args.series, ancestor, [args.lineage])
    task = name.split()[1]
    assert task in TASKS, "la lignée doit avoir une niche (evolution.py --niches 1)"
    problems = load_problems(args.problems, None, args.split_seed)
    held, rest = set_aside(problems, args.held)
    _, pool = set_aside(rest, args.reserve)
    lived = [p for p in pool if p.get("task", "ecrire") == task]
    lived = random.Random(args.seed).sample(lived, args.sample)
    # le code tenu à part : chaque fonction d'auteur une fois
    functions = {p["body"]: p["head"] + p["body"] for p in held}
    code = [("", text) for text in functions.values()]
    # comme au banc : l'énoncé sans ses blancs de fin, puis la solution
    with open(HUMANEVAL, encoding="utf-8") as f:
        solutions = [
            (p["prompt"].rstrip(), "\n" + p["canonical_solution"].strip("\n") + "\n")
            for p in map(json.loads, f)
        ]
    rates = [float(rate) for rate in args.rates.split(",")]
    plan = [("size", 0.0), ("size", 1.0)]  # l'ancêtre, la lignée
    plan += [(kind, rate) for rate in rates for kind in KINDS]
    labels = ["ancestor", "lineage"]
    labels += [f"{kind}{round(100 * rate)}" for kind, rate in plan[2:]]
    os.makedirs(args.out_dir, exist_ok=True)
    results_path = os.path.join(args.out_dir, f"{args.name}.json")
    population_path = os.path.join(args.out_dir, f"{args.name}_population.pt")
    # le journal texte, si la sortie est redirigée vers un fichier
    stdout = os.path.realpath("/proc/self/fd/1")
    files = [stdout] * os.path.isfile(stdout) + [results_path, population_path]
    ranks = " ; ".join(f"{k} {label}" for k, label in enumerate(labels[2:]))
    tags = {
        "git_commit": git_commit(),
        "ancestor": path,
        "acquis": args.series,
        "lignee": name,
        "fichiers": ", ".join(os.path.relpath(p, ROOT) for p in files),
        "variantes": ranks,
    }
    # pas d'artefact : chemins des fichiers en tag
    mlflow = tracker(args.mlflow_experiment, args.name, vars(args), tags)
    print(
        f"problèmes : {len(held)} tenus à part ({len(code)} fonctions), {len(pool)} vécus ; acquis : {name} ; "
        f"activité de l'ancêtre sur {len(lived)} problèmes vécus « {task} »",
        flush=True,
    )
    answers = [(p["prompt"], p["solution"]) for p in lived]
    ordinary = [("", p["head"] + p["body"]) for p in lived]
    on_task = activity(model, tok, answers, args.device)
    on_code = activity(model, tok, ordinary, args.device)
    # une entrée muette sur le code : pas de division par zéro
    ratios = {i: a / on_code[i].clamp_min(1e-20) for i, a in on_task.items()}
    readings, kept = [], []

    def measured():
        """Chaque variante dans le modèle, lue en lecture forcée, et gardée si elle est masquée, avant d'écrire."""
        each = variants(params, ancestor, delta, ratios, plan, args.seed)
        for label, weights in zip(labels, each, strict=True):
            code_loss = reading(model, tok, code, args.device)
            readings.append((code_loss, reading(model, tok, solutions, args.device)))
            if label not in ("ancestor", "lineage"):
                kept.append([w.detach().to("cpu", copy=True) for w in weights])
            yield weights

    dtype = getattr(torch, args.dtype)
    notes = judge_notes(
        model, tok, measured(), held, args.max_new, args.device, args.batch, dtype
    )
    results = {}
    for label, (kind, rate), n, (code_loss, bench_loss) in zip(
        labels, plan, notes, readings, strict=True
    ):
        results[label] = {"kind": kind, "rate": rate, **summary(held, n)}
        results[label] |= {"read_code": code_loss, "read_humaneval": bench_loss}
    with open(results_path, "w") as f:
        json.dump({"acquis": name, "results": results}, f)
    metrics = {}
    for label, r in results.items():
        metrics |= flat(f"held_{label}", r)
        metrics[f"read_code_{label}"] = r["read_code"]
        metrics[f"read_humaneval_{label}"] = r["read_humaneval"]
    track(mlflow, "log_metrics", metrics)
    individuals = [
        {"niche": task, "variant": label, "weights": weights}
        for label, weights in zip(labels[2:], kept, strict=True)
    ]
    torch.save({"individuals": individuals}, population_path)
    track(mlflow, "end_run")
    base = results["ancestor"]
    # écart type de la note moyenne de l'ancêtre sur ces problèmes
    spread = 100 * statistics.pstdev(notes[0]) / math.sqrt(len(held))
    lines = [
        (
            f"fin : {(time.time() - start) / 60:.0f} min ; acquis {name}. Sur les {len(held)} problèmes tenus à part, "
            f"part des appels réussis en % (plus haut = mieux ; [ ] = sa niche ; écart type de la note mêlée "
            f"±{spread:.1f} points) ; en lecture forcée, loss par token (plus bas = mieux) sur le code tenu à part "
            f"({len(code)} fonctions d'auteur) et sur les {len(solutions)} solutions de référence de HumanEval+. "
            "Repères : l'ancêtre (rien de l'acquis) et la lignée (tout l'acquis) ; taille et hasard : masques "
            "témoins, au même taux que le ciblé."
        )
    ]
    for label, r in results.items():
        shown = {"ancestor": "ancêtre", "lineage": "lignée"}.get(label)
        shown = shown or f"{KINDS[r['kind']]} {100 * r['rate']:.0f} %"
        by_task = " ".join(
            f"[{t} {100 * v:.1f}]" if t == task else f"{t} {100 * v:.1f}"
            for t, v in sorted(r["tasks"].items())
        )
        line = (
            f"  {shown:<11} : mêlé {100 * r['score']:.1f}, {by_task} ; "
            f"code {r['read_code']:.3f}, HumanEval+ {r['read_humaneval']:.3f}"
        )
        if label != "ancestor":
            line += (
                f" ; face à l'ancêtre : niche {100 * (r['tasks'][task] - base['tasks'][task]):+.1f} points, "
                f"code {r['read_code'] - base['read_code']:+.3f}, "
                f"HumanEval+ {r['read_humaneval'] - base['read_humaneval']:+.3f}"
            )
        lines.append(line)
    lines.append(
        f"  mesures : {results_path} ; variantes (float32, rang → {ranks}) : {population_path}"
    )
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
