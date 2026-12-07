"""
Gènes de RoPE (étude 60) : allonger le contexte de l'expert code sans réentraînement, à la manière de LongRoPE (Ding et
al. 2024), avec CMA-ES (Hansen 2016, « The CMA Evolution Strategy: A Tutorial », arXiv:1604.00772 ; choix de
l'utilisateur du 7 décembre, après lecture de la littérature sur l'optimisation bruitée). Aucun gradient, aucun poids ne
change : seules les tables cos/sin du modèle (model/rope.py) sont réécrites.

  génome      un facteur λ_i ≥ 1 par paire de la tête d'attention (64 pour les têtes de 128 dimensions) : à la position
              n, la paire i tourne de n·θ_i/λ_i au lieu de n·θ_i (θ_i = base^(−2i/d)), avec λ_i ≤ λ_(i+1) (les paires
              lentes sont les plus ralenties) ; une température : cos et sin sont multipliés par elle, les scores
              d'attention par son carré (YaRN : 0,1·ln s + 1). Pas de positions gardées (le n̂ de LongRoPE) : sans
              elles, les tables ne dépendent que de l'écart entre deux positions, et l'écriture par lots complétée à
              gauche (evolution.write) reste juste ; le BOS, en position 0, a de toute façon un angle nul.
  coordonnées ce que CMA-ES fait évoluer, sans contrainte (encode, decode) : x_0 = ln λ_0, x_i = ln λ_i − ln λ_(i−1)
              (i = 1 à 63) ; ln λ_i = |x_0| + … + |x_i|, borné à ln 64 : des facteurs ≥ 1 et croissants pour tout x ;
              x_64 = ln(température), bornée à [0,7 ; 1,5]. Un point hors des bornes est noté borné, plus le carré de
              son écart aux bornes (penalty).
  départ      les schémas connus pour allonger TARGET / WINDOW = 8 192 / 2 048 = 4 fois (identité, PI, NTK, YaRN) sont
              notés sur les extraits de recherche ; la moyenne de CMA-ES part du meilleur, pas --sigma.
  génération  CMA-ES tire --popsize génomes (0 : son réglage par défaut, 4 + ⌊3 ln 65⌋ = 16) ; tous lisent les mêmes
              --search extraits de la sélection (fichiers 0-79), fixés pour toute la série : [BOS] et les 8 191 tokens
              qui précèdent le dernier ; note = perte (nats par token, plus bas = mieux) sur les noms lus loin des
              1 024 derniers tokens, moyenne sur les extraits. Référence : l'expert tel quel sur les 2 048 dernières
              positions des mêmes extraits (gain = sa perte − celle du génome, plus haut = mieux).
  choix       les --candidates meilleurs génomes notés pendant la série et la moyenne finale de CMA-ES relisent
              --validation autres extraits de la sélection ; le meilleur sur ces extraits est retenu. Vérification
              (lecture sans verdict, bilan.py) : le classement de la recherche tient-il sur ces extraits neufs ?
  fin         sur les extraits tenus à part (fichiers 80-89) : la référence courte, l'identité, PI, NTK, YaRN et le
              retenu, perte sur les noms lus loin et sur les 1 024 derniers tokens, extrait par extrait ; les verdicts
              sont calculés à part (docs/etudes/scripts/60/bilan.py).
Écarts à LongRoPE : CMA-ES au lieu de leur algorithme génétique ; la température est un gène ; note sur les noms lus
loin, pas sur la perplexité de tout le texte (LongRoPE2 ne note de même que l'« aiguille ») ; facteurs de 1 à 64 ; pas
de positions gardées ; pas de réglage fin ensuite. Écarts à Akiba et al. 2024 (CMA-ES d'Optuna, notes sur un jeu fixe,
1 000 essais) : notre propre CMA-ES (le paquet cmaes n'est pas installé), une perte plutôt qu'une précision, une durée
plutôt qu'un nombre d'essais, choix final sur d'autres extraits. Emploi : les tables du génome ne servent qu'aux textes
plus longs que la fenêtre d'entraînement (énoncés de plus de 1 792 tokens, corpus/bogues.py) ; en dessous, les tables
d'origine (comme les facteurs « courts » et « longs » de Phi-3) : rien ne change pour les textes courts.
Suivi : un run MLflow par série (--mlflow_experiment, serveur MINIMIND_MLFLOW_URI) ; journal dans
out/evolution/<nom>.jsonl (le départ, une ligne par génération, la validation, la note finale) ; génome retenu dans
out/evolution/<nom>_meilleur.json (le meilleur noté jusque-là pendant la série, le choix validé à la fin ; lu par
trainer/verifier.py --rope) ; pertes finales, extrait par extrait, dans out/evolution/<nom>_banc.json.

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

import numpy as np
import torch

from corpus.lire_loin import TAIL, WINDOW
from trainer.evolution import ROOT, track, tracker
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


def encode(g):
    """Les coordonnées de CMA-ES d'un génome (voir l'en-tête) : écarts successifs des ln λ, puis ln(température)."""
    logs = [math.log(f) for f in g["factors"]]
    return [logs[0]] + [b - a for a, b in zip(logs, logs[1:])] + [math.log(g["temperature"])]


def decode(x):
    """Le génome de coordonnées x, quelles qu'elles soient (encode à l'envers) : facteurs ≥ 1, croissants, bornés à
    FACTORS[1] ; température bornée à TEMPERATURES."""
    logs, total = [], 0.0
    for step in x[:-1]:
        total += abs(step)
        logs.append(min(total, math.log(FACTORS[1])))
    low, high = (math.log(t) for t in TEMPERATURES)
    return genome([math.exp(v) for v in logs], math.exp(min(max(x[-1], low), high)))


def penalty(x):
    """Carré de l'écart aux bornes, en nats ajoutés à la note (le dernier facteur au-delà de ln 64, la température hors
    de TEMPERATURES) : il ramène CMA-ES dans les bornes, où il ne verrait sinon qu'un plateau."""
    over = sum(abs(step) for step in x[:-1]) - math.log(FACTORS[1])
    low, high = (math.log(t) for t in TEMPERATURES)
    return max(over, 0.0) ** 2 + (x[-1] - min(max(x[-1], low), high)) ** 2


class CMA:
    """CMA-ES (μ/μ_w, λ) avec les réglages par défaut du tutoriel de Hansen (2016) : λ = 4 + ⌊3 ln n⌋ points tirés
    autour de la moyenne ; la moyenne va vers la moyenne pondérée des μ = ⌊λ/2⌋ meilleurs ; le pas σ suit la longueur
    du chemin d'évolution (CSA) ; la covariance apprend les directions utiles (mises à jour de rang un et de rang μ).
    Minimise : ask() rend λ points, tell() reçoit leurs notes dans le même ordre."""

    def __init__(self, mean, sigma, popsize=0, seed=0):
        n = len(mean)
        self.n, self.lam = n, popsize or 4 + int(3 * math.log(n))
        self.mu = self.lam // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1 / float((self.w**2).sum())
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0.0, math.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.chin = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))  # longueur moyenne d'un vecteur N(0, I)
        self.mean, self.sigma = np.array(mean, dtype=float), float(sigma)
        self.pc, self.ps = np.zeros(n), np.zeros(n)
        self.C, self.B, self.D = np.eye(n), np.eye(n), np.ones(n)
        self.rng, self.count = np.random.default_rng(seed), 0

    def ask(self):
        z = self.rng.standard_normal((self.lam, self.n))
        return self.mean + self.sigma * (z * self.D) @ self.B.T  # m + σ·B·D·z

    def tell(self, xs, fs):
        y = (np.asarray(xs, dtype=float)[np.argsort(fs, kind="stable")[: self.mu]] - self.mean) / self.sigma
        yw = self.w @ y
        self.mean = self.mean + self.sigma * yw
        self.count += 1
        whiten = self.B @ np.diag(1 / self.D) @ self.B.T  # C^(−1/2)
        self.ps = (1 - self.cs) * self.ps + math.sqrt(self.cs * (2 - self.cs) * self.mueff) * (whiten @ yw)
        norm = float(np.linalg.norm(self.ps))
        hsig = float(norm / math.sqrt(1 - (1 - self.cs) ** (2 * self.count)) / self.chin < 1.4 + 2 / (self.n + 1))
        self.pc = (1 - self.cc) * self.pc + hsig * math.sqrt(self.cc * (2 - self.cc) * self.mueff) * yw
        rank_mu = (y.T * self.w) @ y  # Σ w_i y_i y_iᵀ
        self.C = (1 - self.c1 - self.cmu) * self.C + self.c1 * (np.outer(self.pc, self.pc) + (1 - hsig) * self.cc * (2 - self.cc) * self.C) + self.cmu * rank_mu
        self.sigma *= math.exp(self.cs / self.damps * (norm / self.chin - 1))
        self.C = (self.C + self.C.T) / 2
        d2, self.B = np.linalg.eigh(self.C)
        self.D = np.sqrt(np.maximum(d2, 1e-20))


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
    """Les mesures MLflow d'une génération, tirées de sa ligne du journal (pertes en nats par token sur les extraits
    de recherche, plus bas = mieux ; gains : perte de la fenêtre courte − perte du génome, plus haut = mieux) : pertes
    de la génération (plus basse, moyenne, plus haute), meilleure depuis le début et son gain ; pas σ et rapport des
    axes de la covariance (1 : ronde) ; gènes de la moyenne de CMA-ES (température, moyenne géométrique des
    facteurs)."""
    far = [ind["far"] for ind in row["individuals"]]
    center, short = row["center"], row["short"]["far"]
    return {
        "minutes": row["minutes"],
        "far_min": min(far),
        "far_mean": statistics.fmean(far),
        "far_max": max(far),
        "far_short": short,
        "gain_generation": short - min(far),
        "far_best_ever": row["best"]["far"],
        "gain_best_ever": short - row["best"]["far"],
        "sigma": row["sigma"],
        "axis_ratio": row["axis_ratio"],
        "temperature_center": center["temperature"],
        "factor_center_geomean": math.exp(statistics.fmean(math.log(f) for f in center["factors"])),
    }


def main(argv=None):
    from transformers import AutoTokenizer

    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    from trainer.eval_experts import load_weights

    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="poids.pth@fiche.json du modèle dont on cherche les tables (l'expert code)")
    parser.add_argument("--selection", default=os.path.join(ROOT, "dataset", "code", "voir", "lire_loin.jsonl"), help="extraits « lire loin » de la sélection (fichiers 0-79)")
    parser.add_argument("--bench", default=os.path.join(ROOT, "dataset", "bancs", "lire_loin.jsonl"), help="extraits tenus à part (fichiers 80-89), lus à la fin seulement")
    parser.add_argument("--search", type=int, default=24, help="extraits de la sélection qui notent tous les génomes, fixés pour toute la série")
    parser.add_argument("--validation", type=int, default=96, help="autres extraits de la sélection, lus à la fin par les candidats au choix")
    parser.add_argument("--candidates", type=int, default=8, help="meilleurs génomes de la série relus sur la validation, avec la moyenne finale de CMA-ES")
    parser.add_argument("--popsize", type=int, default=0, help="génomes par génération ; 0 : réglage par défaut de CMA-ES (4 + ⌊3 ln 65⌋ = 16)")
    parser.add_argument("--sigma", type=float, default=0.1, help="pas de départ de CMA-ES, en coordonnées (écarts de ln λ, ln de la température)")
    parser.add_argument("--batch", type=int, default=4, help="extraits lus à la fois")
    parser.add_argument("--generations", type=int, default=0, help="générations au plus ; 0 : autant que la durée en permet")
    parser.add_argument("--hours", type=float, default=2.5, help="durée des générations ; la validation et la mesure finale viennent en plus")
    parser.add_argument("--mlflow_experiment", default="minimind-evolution", help="expérience MLflow (serveur MINIMIND_MLFLOW_URI), un run par série nommé --name ; vide : pas de suivi")
    parser.add_argument("--out_dir", default=os.path.join(ROOT, "out", "evolution"))
    parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"], help="précision des calculs sur la carte")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0, help="graine du partage des extraits et de CMA-ES")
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
    dtype, bos = getattr(torch, args.dtype), tok.bos_token_id
    selection, bench = ([json.loads(line) for line in open(p, encoding="utf-8")] for p in (args.selection, args.bench))
    order = random.Random(args.seed).sample(range(len(selection)), args.search + args.validation)
    search, valid = [selection[i] for i in order[: args.search]], [selection[i] for i in order[args.search :]]
    seeds = schemes(model.config.head_dim, model.config.rope_theta, TARGET / WINDOW, WINDOW)

    def losses(group, extracts, length=TARGET):
        return judge(model, bos, group, extracts, length, args.batch, args.device, dtype)

    print(
        f"extraits : {len(search)} de recherche et {len(valid)} de validation, pris dans les {len(selection)} de la sélection ; {len(bench)} tenus à "
        f"part ; lecture de {TARGET} positions, référence courte sur {WINDOW} ; génome : {len(seeds['identite']['factors'])} facteurs et la température",
        flush=True,
    )
    os.makedirs(args.out_dir, exist_ok=True)
    best_path, bench_path = (os.path.join(args.out_dir, f"{args.name}_{suffix}.json") for suffix in ("meilleur", "banc"))
    with open(os.path.join(args.out_dir, f"{args.name}.jsonl"), "a") as log:
        stdout = os.path.realpath("/proc/self/fd/1")  # le journal texte, si la sortie est redirigée vers un fichier
        files = [os.path.relpath(p, ROOT) for p in (log.name, stdout) if os.path.isfile(p)] + [os.path.relpath(p, ROOT) for p in (best_path, bench_path)]
        tags = {"git_commit": git_commit(), "model": path, "fichiers": ", ".join(files), "methode": "CMA-ES"}
        mlflow = tracker(args.mlflow_experiment, args.name, vars(args), tags)  # pas d'artefact : chemins des fichiers en tag
        (short,) = losses([seeds["identite"]], search, WINDOW)
        reference = means(short)
        started = {label: means(m) for label, m in zip(seeds, losses(list(seeds.values()), search))}
        first = min(started, key=lambda label: started[label]["far"])
        evaluated = [(started[label]["far"], seeds[label]) for label in seeds]  # (perte, génome) de chaque génome noté
        log.write(json.dumps({"start": {"short": reference, "schemes": started, "from": first, "search": order[: args.search], "validation": order[args.search :]}}) + "\n")
        print(
            f"départ, perte sur les noms lus loin (nats par token, plus bas = mieux) : fenêtre courte {reference['far']:.3f} ; "
            + ", ".join(f"{label} {v['far']:.3f}" for label, v in started.items())
            + f" ; CMA-ES part de {first}",
            flush=True,
        )
        es = CMA(encode(seeds[first]), args.sigma, args.popsize, args.seed)
        count, last = 0, 0.0
        # une génération de plus doit tenir dans la durée
        while (not args.generations or count < args.generations) and time.time() - start + last < args.hours * 3600:
            began = time.time()
            xs = es.ask()
            genomes = [decode(x) for x in xs]
            got = [means(m) for m in losses(genomes, search)]
            es.tell(xs, [g["far"] + penalty(x) for g, x in zip(got, xs)])
            evaluated += [(g["far"], genome) for g, genome in zip(got, genomes)]
            best_far, best = min(evaluated, key=lambda e: e[0])
            with open(best_path, "w", encoding="utf-8") as f:  # le meilleur noté jusqu'ici ; à la fin, le choix validé
                json.dump(best, f)
            row = {
                "generation": count, "minutes": (time.time() - start) / 60, "sigma": es.sigma, "axis_ratio": float(es.D.max() / es.D.min()),
                "short": reference, "individuals": [{"genome": g, **m} for g, m in zip(genomes, got)], "center": decode(es.mean),
                "best": {"far": best_far, "genome": best},
            }  # fmt: skip
            logged = metrics(row)
            center = row["center"]
            print(
                f"génération {count} : perte sur les noms lus loin, nats par token sur les {len(search)} extraits de recherche (plus bas = mieux) : "
                f"génération de {logged['far_min']:.3f} à {logged['far_max']:.3f} (moyenne {logged['far_mean']:.3f}), meilleure depuis le départ "
                f"{best_far:.3f} (gain {logged['gain_best_ever']:+.3f} sur la fenêtre courte, {reference['far']:.3f}) ; pas σ {es.sigma:.3f}, "
                f"rapport des axes {logged['axis_ratio']:.1f} (1 : covariance ronde) ; moyenne de CMA-ES : température {center['temperature']:.3f}, "
                f"facteurs de {center['factors'][0]:.2f} à {center['factors'][-1]:.2f} ; {row['minutes']:.0f} min",
                flush=True,
            )
            log.write(json.dumps(row) + "\n")
            log.flush()
            track(mlflow, "log_metrics", logged, step=count)
            count, last = count + 1, time.time() - began
        assert count, "aucune génération n'a tenu dans --hours"
        # choix : les --candidates meilleurs génomes distincts de la série et la moyenne finale relisent la validation
        ranked, seen = [], set()
        for far, g in sorted(evaluated, key=lambda e: e[0]):
            if json.dumps(g) not in seen and len(ranked) < args.candidates:
                seen.add(json.dumps(g))
                ranked.append((far, g))
        center = decode(es.mean)
        candidates = ranked + [(means(losses([center], search)[0])["far"], center)]
        checked = [means(m)["far"] for m in losses([g for _, g in candidates], valid)]
        (short_valid,) = losses([seeds["identite"]], valid, WINDOW)
        chosen = min(range(len(candidates)), key=checked.__getitem__)
        best = candidates[chosen][1]
        with open(best_path, "w", encoding="utf-8") as f:
            json.dump(best, f)
        validation = {
            "short": means(short_valid), "chosen": chosen,
            "candidates": [{"genome": g, "search": s, "validation": v, "center": i == len(candidates) - 1} for i, ((s, g), v) in enumerate(zip(candidates, checked))],
        }  # fmt: skip
        log.write(json.dumps({"validation": validation}) + "\n")
        log.flush()
        gain = validation["short"]["far"] - checked[chosen]
        print(
            f"choix : {len(candidates)} candidats relisent {len(valid)} extraits de validation ; retenu le candidat {chosen} "
            f"({'moyenne finale de CMA-ES' if chosen == len(candidates) - 1 else 'génome noté pendant la série'}) : perte {checked[chosen]:.3f} "
            f"(recherche {candidates[chosen][0]:.3f}), fenêtre courte {validation['short']['far']:.3f}, gain {gain:+.3f} (plus haut = mieux)",
            flush=True,
        )
        track(mlflow, "log_metrics", {"validation_far_chosen": checked[chosen], "validation_far_short": validation["short"]["far"], "validation_gain_chosen": gain}, step=count)
        # mesure finale, sur les extraits tenus à part : la référence courte, l'identité, les schémas, le retenu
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
        + f"\n  le retenu fait mieux que la fenêtre courte sur {beats('court')} extraits sur {len(bench)}, que YaRN ×4 sur {beats('yarn')} "
        f"(verdicts : docs/etudes/scripts/60/bilan.py, sans les 2 premiers extraits) ; génome : {best_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
