"""
Gènes de RoPE (étude 60) : allonger le contexte de l'expert code sans réentraînement, à la manière de LongRoPE (Ding et
al. 2024). Un algorithme génétique cherche de combien ralentir chaque paire de la rotation des positions, sélectionné
sur la perte des noms lus loin (corpus/lire_loin.py). Aucun gradient, aucun poids ne change : seules les tables cos/sin
du modèle (model/rope.py) sont réécrites.

  génome      un facteur λ_i ≥ 1 par paire de la tête d'attention (64 pour les têtes de 128 dimensions) : à la position
              n, la paire i tourne de n·θ_i/λ_i au lieu de n·θ_i (θ_i = base^(−2i/d)), avec λ_i ≤ λ_(i+1) (les paires
              lentes sont les plus ralenties) ; une température : cos et sin sont multipliés par elle, les scores
              d'attention par son carré (YaRN : 0,1·ln s + 1). Pas de positions gardées (le n̂ de LongRoPE : les n̂
              premières positions gardent l'angle d'origine) : sans elles, les tables ne dépendent que de l'écart
              entre deux positions, et l'écriture par lots complétée à gauche (evolution.write) reste juste ; le BOS,
              en position 0, a de toute façon un angle nul.
  départ      les schémas connus pour allonger TARGET / WINDOW = 8 192 / 2 048 = 4 fois : identité (tables d'origine),
              PI (λ_i = 4), NTK (base × 4^(d/(d−2)), soit λ_i = 4^(2i/(d−2))), YaRN (paires gardées, puis une rampe,
              puis paires ralenties de 4 ; température 0,1·ln 4 + 1 ; la rampe de model/rope.py) ; puis des mutants de
              PI, NTK et YaRN tour à tour.
  génération  tous les génomes lisent le même lot de --judge extraits, tiré à neuf parmi ceux de la sélection (fichiers
              0-79) : [BOS] et les 8 191 tokens qui précèdent le dernier ; perte (nats par token) sur les noms lus loin
              des 1 024 derniers tokens, extrait par extrait. Référence sur le même lot : l'expert tel quel (tables
              d'origine) sur les 2 048 dernières positions seules, qui ne contiennent pas ces noms. Gain d'un génome
              sur un lot : perte de la référence − la sienne, en moyenne sur les extraits (plus haut = mieux) ; sa
              forme est la moyenne de ses gains sur tous les lots qu'il a lus. Les --elite mieux formés passent tels
              quels et sont rejugés au lot suivant ; le meilleur est le mieux formé des élites jugées sur deux lots au
              moins (fusion.py:proven_first). Chaque autre place reçoit l'enfant de deux parents tirés dans le meilleur
              quart : croisement uniforme, mutation dans l'espace des logarithmes (--sigma), facteurs bornés puis rangés
              par ordre croissant.
  fin         sur les extraits tenus à part (fichiers 80-89) : la référence courte, l'identité, PI, NTK, YaRN et le
              meilleur, perte sur les noms lus loin et sur les 1 024 derniers tokens, extrait par extrait ; les
              verdicts sont calculés à part (docs/etudes/scripts/60/bilan.py).
Écarts à LongRoPE : la température est un gène (LongRoPE garde celle du schéma) ; la sélection porte sur les noms lus
loin, pas sur la perplexité de tout le texte ; un lot neuf à chaque génération, élites rejugées (LongRoPE : 5 textes
fixes) ; facteurs de 1 à 64 (LongRoPE : 1 à 1,25 × l'allongement) ; tous les gènes mutent, et l'ordre des facteurs est
obtenu en les rangeant (LongRoPE écarte les candidats qui ne le respectent pas) ; pas de positions gardées ; pas de
réglage fin ensuite. Emploi : les tables du génome ne servent qu'aux textes plus longs que la fenêtre d'entraînement
(énoncés de plus de 1 792 tokens, corpus/bogues.py) ; en dessous, les tables d'origine (comme les facteurs « courts »
et « longs » de Phi-3) : rien ne change pour les textes courts.
Suivi : un run MLflow par série (--mlflow_experiment, serveur MINIMIND_MLFLOW_URI), une mesure par génération et la
mesure finale ; journal dans out/evolution/<nom>.jsonl ; meilleur génome, réécrit à chaque génération, dans
out/evolution/<nom>_meilleur.json (lu par trainer/verifier.py --rope) ; pertes finales, extrait par extrait, dans
out/evolution/<nom>_banc.json.

Usage : cd trainer && python genes_rope.py ../out/experts/expert-code-edu-s1_1024.pth@../out/experts/fiche_250m_code.json --device cuda --dtype bfloat16 …
"""

import argparse
import json
import math
import os
import random
import statistics
import sys
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from corpus.lire_loin import TAIL, WINDOW
from trainer.evolution import ROOT, track, tracker
from trainer.fusion import proven_first
from trainer.provenance import git_commit

TARGET = 8192  # contexte visé d'abord (accord du 7 décembre 2026) : la longueur des extraits « lire loin »
FACTORS = (1.0, 64.0)  # bornes des facteurs λ (1 : l'angle d'origine)
TEMPERATURES = (0.7, 1.5)  # bornes de la température


def genome(factors, temperature=1.0):
    return {"factors": [float(f) for f in factors], "temperature": float(temperature)}


def schemes(dim, base, scale, original):
    """Les schémas connus en génomes, pour allonger de `scale` fois un contexte appris sur `original` positions, dans cet
    ordre : identité (les tables d'origine), PI (Chen et al. 2023 : toutes les paires ralenties de `scale`), NTK (bloc97
    2023 : base multipliée par scale^(d/(d−2)), soit λ_i = scale^(2i/(d−2))), YaRN (Peng et al. 2023 : les paires qui
    font plus de 32 tours en `original` positions sont gardées, celles qui en font moins d'un sont ralenties de
    `scale`, une rampe entre les deux ; température 0,1·ln(scale) + 1 ; la rampe de model/rope.py)."""
    pairs = dim // 2
    pair = lambda turns: dim * math.log(original / (turns * 2 * math.pi)) / (2 * math.log(base))  # noqa: E731  (la paire qui fait ce nombre de tours)
    low, high = max(math.floor(pair(32)), 0), min(math.ceil(pair(1)), pairs - 1)
    ramp = [min(max((i - low) / max(high - low, 0.001), 0.0), 1.0) for i in range(pairs)]
    return {
        "identite": genome([1.0] * pairs),
        "pi": genome([scale] * pairs),
        "ntk": genome([scale ** (2 * i / (dim - 2)) for i in range(pairs)]),
        "yarn": genome([1 / (1 - r + r / scale) for r in ramp], 0.1 * math.log(scale) + 1),
    }


def tables(g, dim, base, length):
    """cos et sin [length, dim] d'un génome, au format de model/rope.py:precompute_freqs_cis (l'angle de chaque paire
    deux fois, à la suite) : à la position n, la paire i tourne de n·θ_i/λ_i ; cos et sin multipliés par la
    température. Le génome identité redonne les tables d'origine à l'identique."""
    inv = 1.0 / (base ** (torch.arange(0, dim, 2)[: dim // 2].float() / dim))
    angles = torch.outer(torch.arange(length), inv / torch.tensor(g["factors"]))
    cos, sin = torch.cos(angles), torch.sin(angles)
    return torch.cat([cos, cos], -1) * g["temperature"], torch.cat([sin, sin], -1) * g["temperature"]


@torch.no_grad()
def install(model, g):
    """Écrit les tables du génome à la place de celles du modèle (même longueur, même appareil) : toute lecture et
    toute écriture qui suivent s'en servent."""
    m = model.model
    cos, sin = tables(g, m.config.head_dim, m.config.rope_theta, len(m.freqs_cos))
    m.freqs_cos.copy_(cos)
    m.freqs_sin.copy_(sin)


def load_genome(spec, model):
    """Le génome d'un fichier .json (écrit par main) ou d'un schéma connu (identite, pi, ntk, yarn : allongement de
    TARGET / WINDOW fois), pour ce modèle."""
    config = model.model.config
    known = schemes(config.head_dim, config.rope_theta, TARGET / WINDOW, WINDOW)
    if spec in known:
        return known[spec]
    with open(spec, encoding="utf-8") as f:
        return json.load(f)


def repaired(factors, temperature):
    """Un génome valide : facteurs bornés (FACTORS), puis rangés par ordre croissant (la contrainte de LongRoPE,
    λ_i ≤ λ_(i+1) : ranger ne déplace pas leur moyenne, là où un maximum courant ferait monter les facteurs à chaque
    mutation) ; température bornée (TEMPERATURES)."""
    clip = lambda x, bounds: min(max(x, bounds[0]), bounds[1])  # noqa: E731
    return genome(sorted(clip(f, FACTORS) for f in factors), clip(temperature, TEMPERATURES))


def child(a, b, rng, sigma):
    """Enfant de deux génomes : chaque gène vient de l'un ou de l'autre à pile ou face (croisement uniforme) ; chaque
    facteur et la température sont multipliés par exp(σ·N(0, 1)) (mutation dans l'espace des logarithmes : σ = 0,1,
    environ 10 %) ; puis repaired."""
    factors = [rng.choice((x, y)) * math.exp(rng.gauss(0.0, sigma)) for x, y in zip(a["factors"], b["factors"], strict=True)]
    temperature = rng.choice((a["temperature"], b["temperature"])) * math.exp(rng.gauss(0.0, sigma))
    return repaired(factors, temperature)


def first_population(size, seeds, rng, sigma):
    """Génomes de départ, comme LongRoPE : les schémas connus (`seeds` : identité, PI, NTK, YaRN, dans cet ordre), puis
    des mutants de PI, NTK et YaRN tour à tour (enfants d'un schéma avec lui-même : seule la mutation joue)."""
    named = list(seeds.values())
    return named + [child(named[1 + i % 3], named[1 + i % 3], rng, sigma) for i in range(size - len(named))]


def next_generation(genomes, fitness, rng, elite, sigma):
    """Comme fusion.py:next_generation : les rangs des `elite` mieux formés (`fitness`, du meilleur au moins bon ; à
    égalité, le sort décide), qui passent tels quels, et un enfant (child) pour chaque autre place, de deux parents
    distincts tirés dans le meilleur quart."""
    order = sorted(range(len(genomes)), key=lambda i: (-fitness[i], rng.random()))
    quarter = order[: max(2, len(genomes) // 4)]
    children = []
    for _ in range(len(genomes) - elite):
        a, b = (genomes[i] for i in rng.sample(quarter, 2))
        children.append(child(a, b, rng, sigma))
    return order[:elite], children


@torch.no_grad()
def read(model, bos, extracts, length, batch, device, dtype=torch.float32):
    """Ce que coûte à lire chaque extrait (nats par token, plus bas = mieux) quand le modèle n'en lit que les `length`
    dernières positions : [BOS] puis les length − 1 tokens qui précèdent le dernier. Rend, dans l'ordre des extraits,
    (perte moyenne sur les noms lus loin, perte moyenne sur les TAIL derniers tokens). Par lots de `batch` extraits,
    tous de même longueur (au moins `length`)."""
    amp = torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32 and device.startswith("cuda"))
    out = []
    for start in range(0, len(extracts), batch):
        rows = extracts[start : start + batch]
        assert all(len(r["ids"]) >= length for r in rows), "un extrait plus court que la lecture demandée"
        x = torch.tensor([[bos] + r["ids"][len(r["ids"]) - length : -1] for r in rows], device=device)
        y = torch.tensor([r["ids"][-TAIL:] for r in rows], device=device)
        with amp:
            logits = model(x, logits_to_keep=TAIL).logits  # la position p prédit le token p + 1 : les TAIL derniers
        nll = -logits.float().log_softmax(-1).gather(-1, y[..., None])[..., 0]  # [lot, TAIL]
        for r, losses in zip(rows, nll.tolist()):
            first = len(r["ids"]) - TAIL  # rang, dans l'extrait, du premier token de la fin
            far = [losses[i - first] for i in r["scored"]]
            out.append((sum(far) / len(far), sum(losses) / len(losses)))
    return out


def judge(model, bos, genomes, extracts, length, batch, device, dtype=torch.float32):
    """Les pertes (read) de chaque génome sur les mêmes extraits ; le modèle garde les tables du dernier."""
    marks = []
    for g in genomes:
        install(model, g)
        marks.append(read(model, bos, extracts, length, batch, device, dtype))
    return marks


def means(marks):
    """Pertes moyennes sur les extraits (read) : noms lus loin (« far »), TAIL derniers tokens (« tail »)."""
    return {"far": statistics.fmean(m[0] for m in marks), "tail": statistics.fmean(m[1] for m in marks)}


def metrics(row):
    """Les mesures MLflow d'une génération, tirées de sa ligne du journal (pertes en nats par token, plus bas = mieux ;
    gains et formes : perte de la fenêtre courte − perte du génome, plus haut = mieux) : forme du meilleur et nombre de
    lots qu'il a lus ; sur le lot de la génération, pertes du meilleur, de la population (moyenne, plus basse, plus
    haute) et de la fenêtre courte, gain du meilleur ; dès la deuxième génération, gain du meilleur d'avant (le premier
    de la population) sur ce lot neuf, sans biais de sélection ; gènes du meilleur (température, moyenne
    géométrique des facteurs) ; diversité (écart type moyen du logarithme d'un facteur dans la population, 0 :
    tous pareils)."""
    everyone, best, short = row["individuals"], row["individuals"][row["best"]], row["short"]
    far = [ind["far"] for ind in everyone]
    logs = [[math.log(f) for f in ind["genome"]["factors"]] for ind in everyone]
    out = {
        "minutes": row["minutes"],
        "fitness_best": best["fitness"],
        "judgments_best": len(best["judged"]),
        "far_best": best["far"],
        "tail_best": best["tail"],
        "far_mean": statistics.fmean(far),
        "far_min": min(far),
        "far_max": max(far),
        "far_short": short["far"],
        "tail_short": short["tail"],
        "gain_best_lot": short["far"] - best["far"],
        "temperature_best": best["genome"]["temperature"],
        "factor_best_geomean": math.exp(statistics.fmean(logs[row["best"]])),
        "diversity": statistics.fmean(statistics.pstdev(gene) for gene in zip(*logs)),
    }
    if row["generation"]:
        out["gain_previous_best"] = short["far"] - everyone[0]["far"]
    return out


def main(argv=None):
    from transformers import AutoTokenizer

    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    from trainer.eval_experts import load_weights

    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="poids.pth@fiche.json du modèle dont on cherche les tables (l'expert code)")
    parser.add_argument("--selection", default=os.path.join(ROOT, "dataset", "code", "voir", "lire_loin.jsonl"), help="extraits « lire loin » de la sélection (fichiers 0-79)")
    parser.add_argument("--bench", default=os.path.join(ROOT, "dataset", "bancs", "lire_loin.jsonl"), help="extraits tenus à part (fichiers 80-89), lus à la fin seulement")
    parser.add_argument("--population", type=int, default=32, help="génomes par génération")
    parser.add_argument("--elite", type=int, default=8, help="mieux formés qui passent tels quels à la génération suivante, où ils sont rejugés")
    parser.add_argument("--sigma", type=float, default=0.1, help="écart type de la mutation dans l'espace des logarithmes (0,1 : environ 10 %%), facteurs et température")
    parser.add_argument("--judge", type=int, default=12, help="extraits du lot de jugement, tiré à neuf à chaque génération")
    parser.add_argument("--batch", type=int, default=4, help="extraits lus à la fois")
    parser.add_argument("--generations", type=int, default=0, help="générations au plus ; 0 : autant que la durée en permet")
    parser.add_argument("--hours", type=float, default=2.5, help="durée des générations ; la mesure finale vient en plus")
    parser.add_argument("--mlflow_experiment", default="minimind-evolution", help="expérience MLflow (serveur MINIMIND_MLFLOW_URI), un run par série nommé --name ; vide : pas de suivi")
    parser.add_argument("--out_dir", default=os.path.join(ROOT, "out", "evolution"))
    parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"], help="précision des calculs sur la carte")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0, help="graine de l'algorithme génétique et des lots")
    parser.add_argument("--name", default="genes_rope")
    args = parser.parse_args(argv)
    path, _, fiche = args.model.partition("@")
    start = time.time()
    with open(fiche) as f:
        meta = json.load(f)
    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "dataset", meta["tokenizer"]))
    model = MiniMindForCausalLM(MiniMindConfig(vocab_size=len(tok), **meta.get("config", {})))
    model.load_state_dict(load_weights(path))
    model = model.to(args.device).eval()
    dtype, bos, rng = getattr(torch, args.dtype), tok.bos_token_id, random.Random(args.seed)
    selection, bench = ([json.loads(line) for line in open(p, encoding="utf-8")] for p in (args.selection, args.bench))
    seeds = schemes(model.config.head_dim, model.config.rope_theta, TARGET / WINDOW, WINDOW)
    assert len(seeds) <= args.population and 1 <= args.elite < args.population, "la population de départ contient les quatre schémas ; il faut une élite et des places d'enfants"
    genomes = first_population(args.population, seeds, rng, args.sigma)
    judged = [[] for _ in genomes]  # gains de chaque génome, lot après lot ; sa forme en est la moyenne

    def losses(group, extracts, length=TARGET):
        return judge(model, bos, group, extracts, length, args.batch, args.device, dtype)

    print(
        f"extraits : {len(selection)} pour la sélection, {len(bench)} tenus à part ; lecture de {TARGET} positions, référence courte sur "
        f"{WINDOW} ; génome : {len(seeds['identite']['factors'])} facteurs et la température ; population {args.population}",
        flush=True,
    )
    os.makedirs(args.out_dir, exist_ok=True)
    best_path, bench_path = (os.path.join(args.out_dir, f"{args.name}_{suffix}.json") for suffix in ("meilleur", "banc"))
    with open(os.path.join(args.out_dir, f"{args.name}.jsonl"), "a") as log:
        stdout = os.path.realpath("/proc/self/fd/1")  # le journal texte, si la sortie est redirigée vers un fichier
        files = [os.path.relpath(p, ROOT) for p in (log.name, stdout) if os.path.isfile(p)] + [os.path.relpath(p, ROOT) for p in (best_path, bench_path)]
        tags = {"git_commit": git_commit(), "model": path, "fichiers": ", ".join(files)}
        mlflow = tracker(args.mlflow_experiment, args.name, vars(args), tags)  # pas d'artefact : chemins des fichiers en tag
        count, last = 0, 0.0
        # une génération de plus doit tenir dans la durée
        while (not args.generations or count < args.generations) and time.time() - start + last < args.hours * 3600:
            began, lot = time.time(), rng.sample(range(len(selection)), args.judge)
            extracts = [selection[i] for i in lot]
            (short,) = losses([seeds["identite"]], extracts, WINDOW)
            marks = losses(genomes, extracts)
            for history, m in zip(judged, marks, strict=True):
                history.append(statistics.fmean(s[0] - x[0] for s, x in zip(short, m)))  # gain sur la fenêtre courte, extrait par extrait
            fitness = [statistics.fmean(h) for h in judged]
            elites, children = next_generation(genomes, fitness, rng, args.elite, args.sigma)
            elites = proven_first(elites, judged)
            best = genomes[elites[0]]  # mieux formée des élites jugées sur deux lots au moins
            row = {
                "generation": count, "minutes": (time.time() - start) / 60, "best": elites[0], "lot": lot, "short": means(short),
                "individuals": [{"genome": g, "fitness": f, "judged": list(h), **means(m)} for g, f, h, m in zip(genomes, fitness, judged, marks)],
            }  # fmt: skip
            with open(best_path, "w", encoding="utf-8") as f:
                json.dump(best, f)
            logged = metrics(row)
            print(
                f"génération {count} : perte sur les noms lus loin, nats par token sur un lot de {len(lot)} extraits (plus bas = mieux) : "
                f"meilleur {logged['far_best']:.3f} (forme {logged['fitness_best']:+.3f} nats sur la fenêtre courte, sur {logged['judgments_best']} lot(s)), "
                f"population {logged['far_mean']:.3f} en moyenne (de {logged['far_min']:.3f} à {logged['far_max']:.3f}), fenêtre courte (l'expert tel quel, "
                f"{WINDOW} dernières positions) {logged['far_short']:.3f}"
                + (f" ; le meilleur d'avant sur ce lot neuf {logged['gain_previous_best']:+.3f} nats sur la fenêtre courte (sans biais de sélection)" if count else "")
                + f" ; diversité {logged['diversity']:.3f} (0 : tous pareils) ; {row['minutes']:.0f} min\n"
                f"  meilleur : température {best['temperature']:.3f} (1 : tables d'origine, YaRN ×4 : 1,139), "
                f"facteurs de {best['factors'][0]:.2f} à {best['factors'][-1]:.2f}, moyenne géométrique {logged['factor_best_geomean']:.2f} (PI ×4 : 4)",
                flush=True,
            )
            if count == 0:
                print("  repères sur le même lot : " + ", ".join(f"{label} {means(m)['far']:.3f}" for label, m in zip(seeds, marks)), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
            track(mlflow, "log_metrics", logged, step=count)
            count, last = count + 1, time.time() - began
            genomes = [genomes[i] for i in elites] + children
            judged = [judged[i] for i in elites] + [[] for _ in children]
        assert count, "aucune génération n'a tenu dans --hours"
        # mesure finale, sur les extraits tenus à part : la référence courte, l'identité, les schémas, le meilleur
        conditions = {"court": (seeds["identite"], WINDOW), **{label: (g, TARGET) for label, g in seeds.items()}, "meilleur": (best, TARGET)}
        final = {label: losses([g], bench, length)[0] for label, (g, length) in conditions.items()}
        with open(bench_path, "w", encoding="utf-8") as f:
            extracts = [{key: r.get(key) for key in ("repo_name", "path", "file", "row")} for r in bench]
            json.dump({"genome": best, "generations": count, "extraits": extracts, "pertes": final}, f)
        summary = {label: means(m) for label, m in final.items()}
        log.write(json.dumps({"final": summary, "genome": best, "generations": count}) + "\n")
        held = {f"held_{key}_{label}": v[key] for label, v in summary.items() for key in ("far", "tail")}
        held |= {f"held_gain_{label}": summary["court"]["far"] - v["far"] for label, v in summary.items()}
        track(mlflow, "log_metrics", held, step=count)
        track(mlflow, "end_run")
    beats = lambda other: sum(b[0] < o[0] for b, o in zip(final["meilleur"], final[other]))  # noqa: E731
    print(
        f"fin : {count} générations, {(time.time() - start) / 60:.0f} min ; sur les {len(bench)} extraits tenus à part, perte sur les noms lus loin / "
        f"sur les {TAIL} derniers tokens (nats par token, plus bas = mieux) :\n  "
        + " ; ".join(f"{label} {v['far']:.3f} / {v['tail']:.3f}" for label, v in summary.items())
        + f"\n  le meilleur fait mieux que la fenêtre courte sur {beats('court')} extraits sur {len(bench)}, que YaRN ×4 sur {beats('yarn')} "
        f"(verdicts : docs/etudes/scripts/60/bilan.py) ; génome : {best_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
