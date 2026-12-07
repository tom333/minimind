"""
Évolution appliquée au modèle : il écrit des fonctions, Python les exécute et les note (part des exemples reproduits).
Seule compte la valeur rendue par le code écrit.

Problèmes : les fonctions réelles de corpus/voir.py (dataset/code/voir/fonctions.jsonl). L'énoncé donne la signature,
la docstring d'origine et deux exemples ; la note porte sur tous les appels connus de la fonction (les deux montrés et
ceux qui ne le sont pas). Les bancs publics n'y figurent pas (écartés par corpus/voir.py). Ou des tâches variées
autour des mêmes fonctions (corpus/taches.py, dataset/code/voir/taches.jsonl) : écrire (un seul exemple montré),
compléter, corriger un bogue injecté, prédire la valeur rendue (la première ligne écrite, évaluée).

  signal      avant d'évoluer : la note d'un mutant se retrouve-t-elle sur des problèmes neufs ? Un mutant est le parent
              plus un bruit tiré d'une graine (aucune copie de poids à garder). Des mutants de plusieurs tailles de
              bruit sont notés sur deux lots disjoints ; on lit la corrélation de leurs notes entre les lots.
              L'écriture est gloutonne, donc toute différence de note vient du mutant.
  population  algorithme génétique dont les individus apprennent pendant leur vie. Tous partent du même modèle,
              l'ancêtre. À chaque génération, chacun :
                vit        --k essais tirés au hasard par problème, notés par Python ;
                apprend    pas de gradient AdamW sur ses propres essais entièrement justes, la loss ne portant que sur
                           le corps écrit ; son taux d'apprentissage est un gène ;
                est jugé   écriture gloutonne sur un lot commun à tous, que personne n'apprend jamais.
              Puis les --deaths moins bien jugés meurent, remplacés par des enfants de deux survivants : chaque tableau
              de poids vient en entier de l'un ou de l'autre, plus un bruit de --sigma, et le taux d'apprentissage de
              l'un des deux, un peu modifié. Un enfant hérite donc de ce que ses parents ont appris (proche de
              l'entraînement par population, Jaderberg et al. 2017, qui copie le meilleur sans croiser ni bruiter les
              poids). Les lignées témoins vivent, apprennent et sont jugées de même, mais ne meurent ni ne se
              reproduisent : elles disent ce que donne l'apprentissage sans la sélection. Le lot du jugement est tiré
              à neuf à chaque génération dans une réserve séparée des problèmes vécus (la note d'un lot ne se retrouve
              qu'en partie sur un autre : voir signal) ; l'ancêtre, jugé sur le même lot, en donne le repère.
              Mécanismes ajoutés après la série du 5 décembre (population_s1), chacun désactivable (entre parenthèses,
              la valeur qui le retire ; toutes ensemble, avec les problèmes de fonctions.jsonl, elles redonnent
              l'algorithme de cette série) :
                --frontier          n'apprendre que là où l'individu hésite (des essais justes, pas tous), chaque
                                    corps juste distinct une fois (0) ;
                --curriculum        part de chaque lot tirée parmi les problèmes à la frontière : réussis parfois,
                                    pas toujours, la dernière fois qu'ils ont été vécus (0) ;
                --temperature_gene  la température des essais est un gène (0) ;
                --sigma_groups      le bruit d'un enfant est un gène par groupe de couches (0) ;
                --alpha             mutation guidée (guided evolution strategies, Maheswaranathan et al. 2019) : la
                                    part α du bruit reste du bruit pur, le reste suit ce que le parent a appris dans
                                    sa dernière vie (1). σ et α s'auto-adaptent : l'enfant est bruité selon ses
                                    propres gènes, déjà modifiés, et les transmet s'il vit ;
                --flash             jugement en deux temps : un lot éclair en tête du lot de jugement, pour tous,
                                    puis le reste (0) ;
                --cut               coupe en cours de vie : qui fait au lot éclair --cut points de moins que
                                    l'ancêtre meurt sans second temps (0) ;
                --embryos           embryons par place libre, notés au lot éclair ; seul le meilleur vit (1) ;
                --clean             essais appris sans leurs blancs de fin, suivis de la fin du document (EOS) : le
                                    modèle apprend à s'arrêter (0) ;
                --replay            des fonctions d'auteur entières (tête et corps) de son lot, apprises avec ses
                                    essais : du code ordinaire pour ancrer le style (0) ;
                --guard_every       garde : banc MBPP+ moitié B de l'ancêtre au départ, puis du meilleur évolué et du
                                    meilleur témoin toutes les --guard_every générations ; la série s'arrête si le
                                    meilleur évolué est 3 points ou plus sous l'ancêtre deux contrôles de suite (0) ;
                --niches            chaque individu vit dans une seule tâche, TASKS tour à tour selon sa place (avec
                                    les tâches de corpus/taches.py) ; le jugement reste mêlé, avec la note par tâche de
                                    chacun : progrès dans sa niche et transfert aux autres. Avec --evolving 0,
                                    apprentissage seul : les poids de chaque lignée, gardés avec sa niche, sont ses
                                    acquis, qu'une session suivante pourra fusionner (0).
              Suivi : un run MLflow par série (--mlflow_experiment, serveur MINIMIND_MLFLOW_URI), une mesure par
              génération ; le suivi n'interrompt jamais la série (track).

Usage : cd trainer && python evolution.py signal|population poids.pth@fiche.json [--device cuda] [--lot 256] …
"""

import argparse
import ast
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from model.attention import StaticKV
from trainer.bac_a_sable import run_outputs, run_programs
from trainer.eval_humaneval import STOPS, cut
from trainer.provenance import git_commit
from trainer.verifier import EQ

ROOT = os.path.join(os.path.dirname(__file__), "..")
CONTAINERS = 6  # conteneurs du bac à sable lancés en parallèle pour noter (--containers)
PREDICT = 48  # tokens écrits pour prédire une valeur (tâche « predire ») ; --max_new pour les autres tâches
GUARD_DROP = 0.03  # garde : un contrôle compte quand le meilleur évolué est au moins 3 points sous l'ancêtre au banc
TASKS = ("ecrire", "completer", "corriger", "predire")  # tâches de corpus/taches.py, dans l'ordre des niches (--niches)
# Exécuté dans le bac à sable après la fonction écrite : chaque appel a une demi-seconde ; une erreur ou un dépassement
# vaut un échec de cet appel (c'est la mesure, pas une erreur à remonter).
CHECK = '''
import json, signal


def _stop(*_):
    raise TimeoutError


signal.signal(signal.SIGALRM, _stop)
ok = []
for call, want in TESTS:
    signal.setitimer(signal.ITIMER_REAL, 0.5)
    try:
        ok.append(bool(_eq(eval(call), eval(want))))
    except BaseException:
        ok.append(False)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
print("\\n" + json.dumps(ok))  # sur sa propre ligne, même si la fonction a affiché du texte sans saut de ligne
'''


def docstring(f):
    """La docstring d'origine d'une fonction du corpus (vide si elle n'en a pas)."""
    return ast.get_docstring(ast.parse(f["head"] + "\n    pass").body[-1]) or ""


def statement(f, shown=2):
    """L'énoncé d'une fonction du corpus : signature, docstring d'origine et ses `shown` premiers appels connus façon
    doctest ; None si elle ne fait pas un problème (moins de deux lignes de corps ou de quatre appels connus, docstring
    avec une contre-oblique ou des triples guillemets)."""
    doc = docstring(f)
    if len(f["body"]) < 2 or len(f["samples"]) < 4 or "\\" in doc or '"""' in doc:
        return None
    lines = f["head"].split("\n")
    sign = next(i for i, text in enumerate(lines) if text.startswith("def "))
    examples = "".join(f">>> {s['call']}\n{s['value']}\n" for s in f["samples"][:shown])
    doc = "\n".join("    " + text if text else "" for text in ((doc + "\n\n" if doc else "") + examples).rstrip().split("\n"))
    return "\n".join(lines[: sign + 1]) + '\n    """' + doc.lstrip() + '\n    """'


def load_problems(path, count, seed):
    """`count` problèmes (tous si None) tirés au hasard par fonction entière : les problèmes d'une même fonction se
    suivent, set_aside met donc à part des fonctions entières. Deux formats :
      - les tâches de corpus/taches.py (une ligne par problème, avec sa tâche : ecrire, completer, corriger, predire),
        prises telles quelles ;
      - les fonctions de corpus/voir.py, un problème « écrire » chacune : celles de plus d'une ligne à quatre appels
        connus, avec l'énoncé de `statement` (deux exemples).
    Un problème : le nom, l'énoncé (« prompt »), les tests (appel, valeur attendue), la réponse de référence
    (« solution » : elle doit obtenir 1), la tête et le corps écrits par l'auteur (« head », « body » : le corps est
    l'identité de la fonction)."""
    functions = {}  # fonction → ses problèmes, dans l'ordre du fichier
    for i, line in enumerate(open(path, encoding="utf-8")):
        f = json.loads(line)
        if "task" in f:
            functions.setdefault((f["name"], f["body"]), []).append(f)
        elif (prompt := statement(f)) is not None:
            body = "\n" + "\n".join(f["body"]) + "\n"
            functions[i] = [{"name": f["name"], "prompt": prompt, "tests": [(s["call"], s["value"]) for s in f["samples"]], "solution": body, "head": f["head"], "body": body}]
    functions = list(functions.values())
    return [p for group in random.Random(seed).sample(functions, len(functions) if count is None else count) for p in group][:count]


def finished(text):
    """La fonction est écrite (marque d'arrêt) ou le modèle tourne en rond (la même ligne quatre fois)."""
    lines = [line for line in text.split("\n") if line.strip()]
    return any(s in text for s in STOPS) or any(lines.count(line) >= 4 for line in set(lines[-4:]))


@torch.no_grad()
def write(model, tok, prompts, max_new, device, batch, dtype=torch.float32, temperature=0.0, top_p=0.95):
    """La suite de chaque énoncé, coupée aux marques d'arrêt : gloutonne, ou tirée au hasard si `temperature` > 0, parmi
    les tokens les plus probables de masse totale `top_p` (réglages des candidats de trainer/verifier.py) ; un énoncé
    donné plusieurs fois reçoit alors autant d'essais. Par lots d'énoncés de longueurs voisines, complétés à gauche
    (masque d'attention) : les positions relatives des vrais tokens ne changent pas. Une écriture finie quitte le lot,
    le reste coûte d'autant moins. `dtype` : précision des calculs sur la carte (les poids, eux, restent en float32 pour
    porter de petites mutations)."""
    ids = [[tok.bos_token_id] + tok(p, add_special_tokens=False).input_ids for p in prompts]
    order, texts = sorted(range(len(ids)), key=lambda i: len(ids[i])), [None] * len(ids)
    amp = torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32 and device.startswith("cuda"))
    start = 0
    while start < len(order):
        # Lot réduit pour les longues invites : le cache K/V tient lot × (longueur + max_new) tokens (les scores
        # d'attention ne sont plus gardés, model/attention.py:static_attention). Au plus `batch` invites de 256 tokens,
        # autant de tokens au-delà.
        longest = len(ids[order[min(start + batch, len(order)) - 1]])
        rows = order[start : start + max(1, min(batch, batch * (256 + max_new) // (longest + max_new)))]
        start += len(rows)
        width = max(len(ids[i]) for i in rows)
        x = torch.tensor([[0] * (width - len(ids[i])) + ids[i] for i in rows], device=device)
        mask = torch.tensor([[0] * (width - len(ids[i])) + [1] * len(ids[i]) for i in rows], device=device)
        past = [StaticKV(width + max_new) for _ in model.model.layers]  # écrit sur place : le passé n'est pas recopié
        out, alive = [[] for _ in rows], list(range(len(rows)))  # alive : écritures en cours, dans l'ordre du cache
        with amp:  # un seul contexte : les poids convertis en demi-précision le sont une fois par lot, pas à chaque token
            res = model(x, attention_mask=mask, past_key_values=past, use_cache=True, logits_to_keep=1)
            for step in range(max_new):
                nxt, keep = res.logits[:, -1].argmax(-1), []
                if temperature:
                    probs, tokens = (res.logits[:, -1].float() / temperature).softmax(-1).sort(-1, descending=True)
                    probs[probs.cumsum(-1) - probs > top_p] = 0  # top-p : le plus petit ensemble de tokens de masse top_p
                    nxt = tokens.gather(-1, probs.multinomial(1))[:, 0]
                for at, (row, t) in enumerate(zip(alive, nxt.tolist())):
                    if t != tok.eos_token_id:
                        out[row].append(t)
                        if step % 8 != 7 or not finished(tok.decode(out[row])):
                            keep.append(at)
                if not keep:
                    break
                if len(keep) < len(alive):
                    at = torch.tensor(keep, device=device)
                    for cache in past:
                        cache.keep(at)
                    mask, nxt, alive = mask[at], nxt[at], [alive[i] for i in keep]
                mask = torch.cat([mask, mask.new_ones(len(alive), 1)], -1)
                res = model(nxt[:, None], attention_mask=mask, past_key_values=past, use_cache=True, logits_to_keep=1)
        for i, o in zip(rows, out):
            texts[i] = cut(tok.decode(o))
    return texts


def write_problems(model, tok, problems, max_new, device, batch, dtype=torch.float32, temperature=0.0):
    """Ce qu'écrit le modèle pour chaque problème (write), dans l'ordre des problèmes : `max_new` tokens, PREDICT pour
    une valeur à prédire, coupée à sa première ligne (la suite n'est ni notée ni apprise). Un appel à write par
    longueur d'écriture."""
    sizes, texts = [PREDICT if p.get("task") == "predire" else max_new for p in problems], [None] * len(problems)
    for size in dict.fromkeys(sizes):
        rows = [i for i, s in enumerate(sizes) if s == size]
        for i, text in zip(rows, write(model, tok, [problems[i]["prompt"] for i in rows], size, device, batch, dtype, temperature)):
            texts[i] = text.split("\n")[0] if problems[i].get("task") == "predire" else text
    return texts


def grade(problems, texts):
    """Note de chaque fonction écrite : part des appels du problème dont elle rend la valeur attendue (0 si le programme
    ne se charge pas ou dépasse le délai). Une valeur à prédire (tâche « predire » : la première ligne écrite, voir
    write_problems) est évaluée et comparée à la valeur rendue, sans la fonction dans le programme : recopier l'appel ne
    rapporte rien. Exécution dans le bac à sable, par paquets en parallèle (CONTAINERS)."""
    programs = [
        EQ + f"\nTESTS = {[(t, want) for _, want in p['tests']]!r}\n" + CHECK
        if p.get("task") == "predire"
        else p["prompt"] + t + "\n\n" + EQ + f"\nTESTS = {p['tests']!r}\n" + CHECK
        for p, t in zip(problems, texts)
    ]
    size = max(32, -(-len(programs) // CONTAINERS))
    chunks = [programs[i : i + size] for i in range(0, len(programs), size)]
    with ThreadPoolExecutor(CONTAINERS) as pool:
        outs = [o for part in pool.map(lambda ch: run_outputs(ch, timeout=3), chunks) for o in part]
    scores = []
    for p, o in zip(problems, outs):
        try:
            scores.append(sum(json.loads(o)) / len(p["tests"]) if o else 0.0)
        except (json.JSONDecodeError, TypeError):  # la fonction écrite a détourné la sortie du programme : échec
            scores.append(0.0)
    return scores


class Mutants:
    """Les poids du parent, gardés à part, et de quoi écrire un mutant dans le modèle à partir d'une graine. Le bruit
    de chaque tableau de poids est proportionnel à sa valeur efficace (une mutation relative, pas absolue)."""

    def __init__(self, model):
        self.params = list(model.parameters())
        self.parent = [p.detach().clone() for p in self.params]
        self.scale = [float(p.pow(2).mean().sqrt()) for p in self.parent]

    def noises(self, seed):
        """Le bruit de la graine, tableau par tableau (toujours dans le même ordre)."""
        g = torch.Generator(device=self.params[0].device).manual_seed(seed)
        for p in self.params:
            yield torch.randn(p.shape, generator=g, device=p.device)

    @torch.no_grad()
    def mutate(self, seed, sigma, sign):
        for p, c, s, noise in zip(self.params, self.parent, self.scale, self.noises(seed)):
            p.copy_(c).add_(noise, alpha=sign * sigma * s)

    @torch.no_grad()
    def restore(self):
        for p, c in zip(self.params, self.parent):
            p.copy_(c)


def ranks(values):
    """Rangs centrés entre −0,5 et 0,5 (les ex æquo partagent leur rang moyen)."""
    order = sorted(range(len(values)), key=values.__getitem__)
    out, i = [0.0] * len(values), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in order[i : j + 1]:
            out[k] = (i + j) / 2 / max(len(values) - 1, 1) - 0.5
        i = j + 1
    return out


def correlation(a, b):
    """Corrélation des rangs (Spearman) ; 0 si l'une des deux séries est constante ou s'il y a moins de trois points."""
    if len(a) < 3:
        return 0.0
    ra, rb = ranks(a), ranks(b)
    var = (sum(x * x for x in ra) * sum(y * y for y in rb)) ** 0.5
    return sum(x * y for x, y in zip(ra, rb)) / var if var else 0.0


def learn(model, tok, pairs, lr, device, tokens, dtype=torch.float32, eos=False):
    """Une passe de pas de gradient AdamW sur des fonctions (énoncé, corps) : l'énoncé est lu, la loss ne porte que sur
    les tokens du corps, suivis de la fin du document (EOS) si `eos` : le modèle apprend à s'arrêter. Par lots de
    longueurs voisines, complétés à droite (rien n'y est compté), d'au plus `tokens` positions : la mémoire d'un pas
    est bornée, quel que soit l'énoncé le plus long. L'optimiseur est neuf à chaque appel : d'une génération à
    l'autre, seuls les poids restent. Rend la loss moyenne des lots, chacune mesurée avant son pas (None s'il n'y a
    rien à apprendre)."""
    ids = [([tok.bos_token_id] + tok(p, add_special_tokens=False).input_ids, tok(b, add_special_tokens=False).input_ids) for p, b in pairs]
    ids = sorted(((head + body + [tok.eos_token_id] * eos, len(head)) for head, body in ids if body), key=lambda row: len(row[0]))  # corps vide : rien à apprendre
    opt, losses, start = torch.optim.AdamW(model.parameters(), lr=lr), [], 0
    amp = torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32 and device.startswith("cuda"))
    while start < len(ids):
        stop = start + 1
        while stop < len(ids) and (stop + 1 - start) * len(ids[stop][0]) <= tokens:  # un lot a la largeur de sa dernière ligne, la plus longue
            stop += 1
        rows, start = ids[start:stop], stop
        width = len(rows[-1][0])
        x = torch.tensor([seq + [0] * (width - len(seq)) for seq, _ in rows], device=device)
        y = torch.tensor([[-100] * head + seq[head:] + [-100] * (width - len(seq)) for seq, head in rows], device=device)
        with amp:
            loss = model(x, labels=y).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
    return sum(losses) / len(losses) if losses else None


def set_aside(problems, count):
    """Les `count` premiers problèmes, réservés au jugement, et les autres, qui seront vécus. Le corpus contient des
    fonctions reprises d'un dépôt à l'autre : les homonymes et les copies (même corps d'auteur, « body ») d'un problème
    réservé sont retirés des problèmes vécus, et avec eux les autres tâches de sa fonction, pour que rien de ce qui
    juge n'ait pu être appris (pas même en lisant la fonction pour prédire une valeur)."""
    reserve, rest = problems[:count], problems[count:]
    known = {p[key] for p in reserve for key in ("name", "body")}
    return reserve, [p for p in rest if p["name"] not in known and p["body"] not in known]


def tracker(experiment, name, params, tags):
    """Le module mlflow avec un run ouvert au nom `name` dans `experiment` (serveur MINIMIND_MLFLOW_URI), ou None :
    sans expérience, ou si le serveur ne répond pas au démarrage (l'erreur est affichée, le calcul continue, non
    suivi). Requêtes bornées comme dans trainer/train_pretrain.py : 2 reprises, 20 s."""
    if not experiment:
        return None
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "20")
    import mlflow

    try:
        mlflow.set_tracking_uri(os.environ.get("MINIMIND_MLFLOW_URI", "https://mlflow.tgu.ovh"))
        mlflow.set_experiment(experiment)
        mlflow.start_run(run_name=name)
        mlflow.set_tags(tags)
        mlflow.log_params(params)
    except Exception as e:  # le suivi ne doit jamais arrêter le calcul : l'erreur est dite, rien d'autre
        print(f"MLflow indisponible au démarrage ({type(e).__name__} : {e}) : run non suivi, le calcul continue", flush=True)
        return None
    return mlflow


def track(mlflow, method, *args, **kwargs):
    """Écrit dans MLflow sans jamais interrompre le calcul (motif de trainer/train_pretrain.py) : si le serveur ne
    répond pas, la mesure est perdue et signalée ; le journal texte et le .jsonl gardent tout."""
    if not mlflow:
        return
    try:
        getattr(mlflow, method)(*args, **kwargs)
    except Exception as e:
        print(f"MLflow indisponible ({method} : {type(e).__name__} : {e}) : mesure non enregistrée, le calcul continue", flush=True)


def row_metrics(row):
    """Les mesures MLflow d'une génération, tirées de sa ligne du journal (.jsonl), notes en % et noms de
    population_s1 : evolved_mean (min, max), controls_mean, ancestor, gap_evolved_controls, right_share_evolved et
    _controls, learn_loss_evolved_mean, minutes, births, et par place k : score_slot{k}, lr_slot{k}, right_slot{k},
    learn_loss_slot{k} ; plus la note par tâche (score_slot{k}_{tâche}, ancestor_{tâche}), les gènes
    (temperature_slot{k}, alpha_slot{k}, sigma_slot{k}_g{groupe}), les essais appris (learned_slot{k}) et la garde
    MBPP+ B (guard_ancestor, guard_best, guard_control ; en niches, guard_{tâche})."""
    everyone = row["individuals"]
    evolved, controls = [i for i in everyone if not i["control"]], [i for i in everyone if i["control"]]
    pct = lambda group, key: 100 * sum(i[key] for i in group) / len(group)
    out = {"ancestor": 100 * row["ancestor"], "minutes": row["minutes"], "births": len(row.get("births", []))}
    out.update({f"ancestor_{task}": 100 * v for task, v in row.get("ancestor_tasks", {}).items()})
    if evolved:
        out.update(evolved_mean=pct(evolved, "score"), evolved_min=100 * min(i["score"] for i in evolved), evolved_max=100 * max(i["score"] for i in evolved), right_share_evolved=pct(evolved, "right"))
        losses = [i["loss"] for i in evolved if i["loss"] is not None]
        if losses:
            out["learn_loss_evolved_mean"] = sum(losses) / len(losses)
    if controls:
        out.update(controls_mean=pct(controls, "score"), right_share_controls=pct(controls, "right"))
    if evolved and controls:
        out["gap_evolved_controls"] = out["evolved_mean"] - out["controls_mean"]
    for k, i in enumerate(everyone):
        out.update({f"score_slot{k}": 100 * i["score"], f"lr_slot{k}": i["lr"], f"right_slot{k}": 100 * i["right"], f"learned_slot{k}": i["learned"], f"temperature_slot{k}": i["temperature"], f"alpha_slot{k}": i["alpha"]})
        out.update({f"sigma_slot{k}_g{g}": sigma for g, sigma in enumerate(i["sigmas"])})
        out.update({f"score_slot{k}_{task}": 100 * v for task, v in (i.get("tasks") or {}).items()})
        if i["loss"] is not None:
            out[f"learn_loss_slot{k}"] = i["loss"]
    guard = row.get("guard", {})
    out.update({f"guard_{key}": 100 * v for key, v in {**guard, **guard.get("niches", {})}.items() if key != "niches"})
    return out


def niche(place, on):
    """La tâche où vit l'individu de cette place en mode niches (les tâches tour à tour) ; None sinon."""
    return TASKS[place % len(TASKS)] if on else None


def draw_lot(pool, size, curriculum, share, rng, task=None):
    """Les problèmes que vivra un individu : une part `share` tirée parmi ceux du curriculum (énoncé → problème : à la
    frontière, réussis parfois mais pas toujours la dernière fois qu'ils ont été vécus), le reste au hasard dans
    `pool`, sans doublon. Sans frontière connue, ou à part nulle, c'est le tirage au hasard d'avant. Si `task` (sa
    niche), le lot et sa part de frontière ne viennent que des problèmes de cette tâche."""
    if task is not None:
        pool = [p for p in pool if p.get("task", "ecrire") == task]
        curriculum = {key: p for key, p in curriculum.items() if p.get("task", "ecrire") == task}
    edge = rng.sample(list(curriculum.values()), min(len(curriculum), int(share * size)))
    taken = {p["prompt"] for p in edge}
    return edge + rng.sample([p for p in pool if p["prompt"] not in taken], size - len(edge))


@torch.no_grad()
def copy(src, dst):
    """Recopie des poids tableau par tableau, sur place : d'un individu vers le modèle, ou l'inverse."""
    for s, d in zip(src, dst):
        d.copy_(s)


def child(a, b, sigma, seed, alpha=1.0, guides=(None, None)):
    """Enfant de deux parents (listes de tableaux de poids) : chaque tableau vient en entier de l'un ou de l'autre, à
    pile ou face, puis reçoit un bruit proportionnel à sa valeur efficace (`sigma` = 0.01 : 1 % ; un nombre, ou un par
    tableau). Si `alpha` < 1, mutation guidée (guided evolution strategies, Maheswaranathan et al. 2019) : la part
    `alpha` de la variance du bruit reste du bruit pur, le reste est tiré le long de ce qu'a appris dans sa dernière vie
    le parent qui donne le tableau (`guides` : ses tableaux de changement, ou None), d'un sens et d'une longueur au
    hasard ; la taille attendue du bruit ne change pas. Une graine, un enfant."""
    g, out = torch.Generator().manual_seed(seed), []
    sigmas = sigma if isinstance(sigma, list) else [sigma] * len(a)
    for x, y, s, dx, dy in zip(a, b, sigmas, guides[0] or [None] * len(a), guides[1] or [None] * len(a)):
        w, d = (x, dx) if torch.rand((), generator=g) < 0.5 else (y, dy)
        w, noise = w.clone(), torch.randn(w.shape, generator=g)
        if alpha < 1 and d is not None and d.any():
            d = d.float()
            noise.mul_(alpha**0.5).add_(d, alpha=float(torch.randn((), generator=g)) * (1 - alpha) ** 0.5 / float(d.pow(2).mean().sqrt()))
        out.append(w.add_(noise, alpha=s * float(w.pow(2).mean().sqrt())))
    return out


def layer_groups(model, count):
    """Groupe de chaque tableau de poids (dans l'ordre de model.parameters()) : les blocs en `count` tranches de
    profondeur égale ; un tableau hors des blocs rejoint le groupe de celui qui le précède (les plongements, le
    premier)."""
    out, depth = [], len(model.model.layers)
    for name, _ in model.named_parameters():
        found = re.search(r"layers\.(\d+)\.", name)
        out.append(int(found.group(1)) * count // depth if found else out[-1] if out else 0)
    return out


def inherit(parent, mutable, rng):
    """Gènes d'un enfant, pris d'un parent : chacun de ceux de `mutable` multiplié par 0,8 ou 1,25 (l'exploration de
    l'entraînement par population ; un facteur par groupe de couches pour les σ), α (part de bruit pur) plafonné à 1."""
    genes = {key: parent[key] for key in ("lr", "temperature", "sigmas", "alpha")}
    for key in mutable:
        genes[key] = [s * rng.choice((0.8, 1.25)) for s in genes[key]] if key == "sigmas" else genes[key] * rng.choice((0.8, 1.25))
    genes["alpha"] = min(genes["alpha"], 1.0)
    return genes


def reproduce(individuals, deaths, rng, mutable=("lr",), groups=None, embryos=1, trial=None):
    """Sélection : parmi les individus qui évoluent, ceux coupés en cours de vie meurent, puis les moins bien jugés
    jusqu'à `deaths` morts (à égalité, le sort décide ; il reste toujours deux survivants). Chaque place libre reçoit
    `embryos` embryons, chacun l'enfant de deux survivants tirés au hasard, avec les gènes de l'un des deux (inherit) ;
    son bruit de naissance suit ses propres gènes, σ par groupe de couches (`groups` : groupe de chaque tableau) et α,
    le reste guidé par ce que ses parents ont appris (« moved ») : un bon réglage se transmet avec l'enfant qu'il a
    réussi (auto-adaptation). S'il y en a plusieurs, `trial` note les embryons d'un coup (le lot éclair ; ils lui sont
    faits un à un, depuis leur graine) et seul le meilleur de chaque place vit ; il prend la niche de sa place (mode
    niches). Les lignées témoins ne meurent ni ne se reproduisent. Rend les naissances : [(place, parent, parent)]."""
    ranked = sorted((i for i, ind in enumerate(individuals) if not ind["control"]), key=lambda i: (not individuals[i].get("cut"), individuals[i]["score"], rng.random()))
    dead = min(max(deaths, sum(bool(individuals[i].get("cut")) for i in ranked)), len(ranked) - 2)
    groups = groups or [0] * len(individuals[ranked[0]]["weights"])
    plans = []  # (place, parent, parent, gènes, graine)
    for place in ranked[:dead]:
        for _ in range(embryos):
            a, b = rng.sample(ranked[dead:], 2)
            seed = rng.getrandbits(32)  # avant les gènes : mécanismes coupés, le hasard est tiré comme avant
            plans.append((place, a, b, inherit(individuals[rng.choice((a, b))], mutable, rng), seed))

    def make(plan):
        _, a, b, genes, seed = plan
        guides = (individuals[a].get("moved"), individuals[b].get("moved"))
        return child(individuals[a]["weights"], individuals[b]["weights"], [genes["sigmas"][i] for i in groups], seed, genes["alpha"], guides)

    notes = trial(make(plan) for plan in plans) if embryos > 1 else [0.0] * len(plans)
    births = []
    for start in range(0, len(plans), embryos):  # le meilleur embryon de chaque place vit
        best = plans[max(range(start, start + embryos), key=notes.__getitem__)]
        individuals[best[0]] = {"control": False, "niche": individuals[best[0]].get("niche"), **best[3], "weights": make(best)}
        births.append(best[:3])
    return births


def judge_notes(model, tok, weights, problems, max_new, device, batch, dtype=torch.float32):
    """Notes de chaque jeu de poids sur les mêmes problèmes, problème par problème (écriture gloutonne) ; tout est
    noté en un passage dans le bac à sable. Les jeux de poids peuvent venir d'un générateur (embryons : un seul en
    mémoire à la fois). Le modèle garde les derniers poids écrits."""
    params, written = list(model.parameters()), []
    for w in weights:
        copy(w, params)
        written += write_problems(model, tok, problems, max_new, device, batch, dtype)
    notes = grade(problems * (len(written) // len(problems)), written)
    return [notes[i : i + len(problems)] for i in range(0, len(notes), len(problems))]


def judge_all(model, tok, weights, problems, max_new, device, batch, dtype=torch.float32):
    """Note moyenne de chaque jeu de poids sur les mêmes problèmes (judge_notes)."""
    return [sum(notes) / len(problems) for notes in judge_notes(model, tok, weights, problems, max_new, device, batch, dtype)]


def by_task(problems, notes):
    """Note moyenne par tâche (« ecrire » pour les problèmes sans tâche), des notes d'un jeu de poids, problème par
    problème."""
    tasks = {}
    for p, note in zip(problems, notes):
        tasks.setdefault(p.get("task", "ecrire"), []).append(note)
    return {task: sum(values) / len(values) for task, values in tasks.items()}


def bench(model, tok, weights, items, device, batch, dtype=torch.float32):
    """Banc de garde : part des problèmes `items` (MBPP+ au format de HumanEval+, trainer/reecriture.py:practice) que
    réussit chaque jeu de poids, en écriture gloutonne de 384 tokens (le budget des bancs publics), avec les programmes
    de trainer/banc_code.py ; tout est noté en un passage dans le bac à sable. Le modèle garde les derniers poids
    écrits."""
    params, programs = list(model.parameters()), []
    for w in weights:
        copy(w, params)
        texts = write(model, tok, [it["prompt"].rstrip() for it in items], 384, device, batch, dtype)
        programs += [it["head"] + it["prompt"].rstrip() + t + "\n\n" + it["test"] for it, t in zip(items, texts)]
    ok = run_programs(programs)
    return [sum(ok[i : i + len(items)]) / len(items) for i in range(0, len(ok), len(items))]


def generation(model, tok, individuals, ancestor, lots, judge, k, max_new, device, batch, tokens, dtype=torch.float32, frontier=False, curriculum=None, flash=0, cut=0, guided=False, clean=False, replay=0, rng=None):
    """La vie d'une génération, avant la sélection. Chaque individu, écrit dans le modèle : vit ses propres problèmes
    (`k` essais par problème de son lot dans `lots`, tirés à sa température, notés dans le bac à sable), apprend de ses
    essais entièrement justes (ce qu'il apprend reste dans ses poids ; si `frontier`, seulement des problèmes où il
    hésite, réussis par une partie de ses essais, chaque corps juste distinct une fois), puis tous sont jugés (écriture
    gloutonne des mêmes problèmes, `judge`). `curriculum` (énoncé → problème), s'il est donné, suit la frontière : un
    problème y entre quand un individu le réussit parfois, en sort quand il le réussit toujours ou jamais. Si `guided`,
    ceux qui évoluent gardent ce que leur apprentissage a changé (« moved », en bfloat16) pour guider les mutations de
    leurs enfants. Jugement en deux temps si `flash` : les `flash` premiers problèmes pour tous (« flash »), puis le
    reste ; un individu qui évolue et fait au premier temps `cut` points de moins que l'ancêtre meurt sans second
    temps (« cut » ; sa note est celle du lot éclair). Si `clean`, les essais appris perdent leurs blancs de fin et la
    fin du document (EOS) est apprise après eux. Si `replay`, `replay` fonctions d'auteur entières (tête et corps) par
    essai appris, tirées par `rng` parmi celles de son lot, sont apprises avec ses essais (loss sur toute la fonction) :
    du code ordinaire, pour ancrer le style. Inscrit pour chacun « right » (part de ses essais entièrement justes),
    « learned » (essais appris), « loss » (celle de son apprentissage), « score » (sa note moyenne au jugement) et
    « tasks » (sa note par tâche, sur le lot éclair seul pour un coupé) ; rend la note de l'ancêtre sur le même lot,
    et sa note par tâche."""
    params = list(model.parameters())
    for ind, lot in zip(individuals, lots):
        lived = [p for p in lot for _ in range(k)]
        copy(ind["weights"], params)
        tries = write_problems(model, tok, lived, max_new, device, batch, dtype, ind["temperature"])
        notes, right = grade(lived, tries), []
        for i, p in enumerate(lot):  # les k essais d'un problème se suivent
            won = [t.rstrip() if clean else t for t, note in zip(tries[i * k : i * k + k], notes[i * k : i * k + k]) if note == 1]
            if curriculum is not None:
                if 0 < len(won) < k:
                    curriculum[p["prompt"]] = p
                else:
                    curriculum.pop(p["prompt"], None)
            if frontier:
                won = list(dict.fromkeys(won)) if len(won) < k else []
            right += [(p["prompt"], t) for t in won]
        ind["right"], ind["learned"] = sum(note == 1 for note in notes) / len(lived), len(right)
        if replay:  # fonctions d'auteur entières de son lot, une fois chacune, lues depuis le début du document
            functions = list({p["body"]: p["head"] + p["body"] for p in lot}.values())
            right += [("", text) for text in rng.sample(functions, min(len(functions), round(replay * len(right))))]
        ind["loss"] = learn(model, tok, right, ind["lr"], device, tokens, dtype, clean)
        keep = guided and not ind["control"] and ind["loss"] is not None
        ind["moved"] = [(x.detach().cpu() - w).bfloat16() for x, w in zip(params, ind["weights"])] if keep else None
        ind["flash"], ind["cut"] = None, False
        copy(params, ind["weights"])
    alive, base, early = individuals, None, {}  # early : notes au lot éclair, problème par problème
    if flash:  # premier temps, le lot éclair, pour tous
        *firsts, base = judge_notes(model, tok, [ind["weights"] for ind in individuals] + [ancestor], judge[:flash], max_new, device, batch, dtype)
        early["ancestor"], base = base, sum(base) / flash
        for ind, notes in zip(individuals, firsts):
            early[id(ind)], note = notes, sum(notes) / flash
            ind["flash"] = ind["score"] = note
            ind["cut"] = bool(cut) and not ind["control"] and note < base - cut / 100
            ind["tasks"] = by_task(judge[:flash], notes)
        alive = [ind for ind in individuals if not ind["cut"]]
    *scores, reference = judge_notes(model, tok, [ind["weights"] for ind in alive] + [ancestor], judge[flash:], max_new, device, batch, dtype)
    whole = lambda first, rest: (flash * first + (len(judge) - flash) * rest) / len(judge) if flash else rest  # note sur tout le lot
    for ind, notes in zip(alive, scores):
        ind["score"] = whole(ind["flash"], sum(notes) / (len(judge) - flash))
        ind["tasks"] = by_task(judge, early.get(id(ind), []) + notes)
    return whole(base, sum(reference) / (len(judge) - flash)), by_task(judge, early.get("ancestor", []) + reference)


if __name__ == "__main__":
    from transformers import AutoTokenizer

    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    from trainer.eval_experts import load_weights
    from trainer.reecriture import practice

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["signal", "population"])
    parser.add_argument("model", help="poids.pth@fiche.json du parent (signal) ou de l'ancêtre (population)")
    parser.add_argument("--problems", default=os.path.join(ROOT, "dataset", "code", "voir", "fonctions.jsonl"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--lot", type=int, default=256, help="problèmes par lot (population : problèmes vécus par chaque individu à chaque génération)")
    parser.add_argument("--population", type=int, default=32, help="signal : mutants par taille de bruit (par paires : +bruit, −bruit)")
    parser.add_argument("--sigmas", default="0.003,0.01,0.03", help="signal : tailles de bruit essayées (relatives aux poids)")
    parser.add_argument("--evolving", type=int, default=6, help="population : individus qui évoluent")
    parser.add_argument("--controls", type=int, default=2, help="population : lignées témoins (apprennent, ne meurent ni ne se reproduisent)")
    parser.add_argument("--deaths", type=int, default=2, help="population : individus remplacés par des enfants à chaque génération")
    parser.add_argument("--k", type=int, default=6, help="population : essais tirés par problème vécu")
    parser.add_argument("--temperature", type=float, default=0.8, help="population : température du tirage des essais (témoins ; départ de ceux qui évoluent, voir --temperature_gene)")
    parser.add_argument("--lr", type=float, default=5e-6, help="population : taux d'apprentissage des témoins ; ceux qui évoluent partent échelonnés de ÷4 à ×4 (étalonnage : 5e-6 et 1e-5 font mieux que 2e-5 dès deux générations)")
    parser.add_argument("--tokens", type=int, default=2048, help="population : tokens par pas de gradient au plus (borne la mémoire de l'apprentissage)")
    parser.add_argument("--judge", type=int, default=512, help="population : problèmes du lot de jugement")
    parser.add_argument("--held", type=int, default=1024, help="population : problèmes tenus à part, jamais vécus ni jugés : note finale")
    parser.add_argument("--reserve", type=int, default=4096, help="population : problèmes réservés au jugement, jamais vécus ni appris")
    parser.add_argument("--sigma", type=float, default=0.01, help="population : bruit ajouté aux poids d'un enfant (relatif à chaque tableau ; départ du gène, voir --sigma_groups)")
    parser.add_argument("--frontier", type=int, default=1, help="population : n'apprendre que des problèmes où l'individu hésite (des essais justes, pas tous), chaque corps juste distinct une fois ; 0 : tous ses essais justes")
    parser.add_argument("--curriculum", type=float, default=0.5, help="population : part de chaque lot tirée parmi les problèmes à la frontière (réussis parfois, pas toujours, la dernière fois qu'ils ont été vécus) ; 0 : lots au hasard")
    parser.add_argument("--temperature_gene", type=int, default=1, help="population : la température des essais est un gène, au départ tiré entre --temperature ÷ 1,5 et × 1,5 ; 0 : --temperature pour tous")
    parser.add_argument("--sigma_groups", type=int, default=3, help="population : le bruit d'un enfant est un gène auto-adapté par groupe de couches (blocs en tranches de profondeur égale) ; 0 : --sigma fixe")
    parser.add_argument("--alpha", type=float, default=0.5, help="population : mutation guidée, part du bruit qui reste du bruit pur (gène auto-adapté), le reste le long de ce que le parent a appris dans sa dernière vie ; 1 : bruit pur seul")
    parser.add_argument("--flash", type=int, default=128, help="population : lot éclair, en tête du lot de jugement : premier temps du jugement, coupe en cours de vie, tri des embryons ; 0 : jugement d'un seul temps")
    parser.add_argument("--cut", type=float, default=5.0, help="population : meurt sans second temps l'individu qui évolue et fait au lot éclair ce nombre de points de moins que l'ancêtre ; 0 : pas de coupe")
    parser.add_argument("--embryos", type=int, default=3, help="population : embryons par place libre, notés au lot éclair, seul le meilleur vit ; 1 : un enfant par place, sans test")
    parser.add_argument("--clean", type=int, default=1, help="population : essais appris sans leurs blancs de fin, suivis de la fin du document (EOS) : le modèle apprend à s'arrêter ; 0 : appris tels qu'écrits")
    parser.add_argument("--replay", type=float, default=1.0, help="population : fonctions d'auteur entières (tête et corps, tirées dans son lot) apprises par essai appris, avec ses essais : du code ordinaire pour ancrer le style ; 0 : rien")
    parser.add_argument("--guard_every", type=int, default=3, help="population : garde, banc MBPP+ moitié B de l'ancêtre au départ puis, toutes ces générations, du meilleur évolué et du meilleur témoin ; arrêt si le meilleur évolué est 3 points ou plus sous l'ancêtre deux contrôles de suite ; 0 : pas de garde")
    parser.add_argument("--niches", type=int, default=0, help="population : chaque individu vit dans une seule tâche (TASKS tour à tour selon sa place ; problèmes de corpus/taches.py), jugé sur le lot mêlé avec sa note par tâche ; garde : la première lignée de chaque niche, au journal seulement ; 0 : toutes les tâches pour tous")
    parser.add_argument("--mlflow_experiment", default="minimind-evolution", help="population : expérience MLflow (serveur MINIMIND_MLFLOW_URI, défaut https://mlflow.tgu.ovh), un run par série nommé --name ; vide : pas de suivi")
    parser.add_argument("--hours", type=float, default=4.0, help="population : durée")
    parser.add_argument("--max_new", type=int, default=128)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"], help="précision des calculs sur la carte")
    parser.add_argument("--containers", type=int, default=6, help="conteneurs du bac à sable lancés en parallèle pour noter")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", default="evolution")
    args = parser.parse_args()
    CONTAINERS = args.containers
    path, _, fiche = args.model.partition("@")
    meta, start = json.load(open(fiche)), time.time()
    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "dataset", meta["tokenizer"]))
    model = MiniMindForCausalLM(MiniMindConfig(vocab_size=len(tok), **meta.get("config", {})))
    model.load_state_dict(load_weights(path))
    model = model.to(args.device).eval()
    out_dir = os.path.join(ROOT, "out", "evolution")
    os.makedirs(out_dir, exist_ok=True)

    def texts(problems):
        """Ce qu'écrit le modèle tel qu'il est (parent ou mutant) pour ces problèmes."""
        return write_problems(model, tok, problems, args.max_new, args.device, args.batch, getattr(torch, args.dtype))

    def notes(problems):
        return grade(problems, texts(problems))

    if args.mode == "signal":
        mutants = Mutants(model)
        pool = load_problems(args.problems, 2 * args.lot, args.seed)
        mean = lambda scores: (sum(scores[: args.lot]) / args.lot, sum(scores[args.lot :]) / args.lot)
        parent, again = mean(notes(pool)), mean(notes(pool))
        print(f"parent : lot A {100 * parent[0]:.1f} %, lot B {100 * parent[1]:.1f} % ; noté deux fois, écart {100 * abs(parent[0] - again[0]):.2f} point (attendu 0)", flush=True)
        rows = []
        for sigma in map(float, args.sigmas.split(",")):
            found = {}  # (graine, signe) → (note lot A, note lot B)
            for seed in range(args.population // 2):
                for sign in (1, -1):
                    mutants.mutate(args.seed * 100003 + seed, sigma, sign)
                    found[seed, sign] = mean(notes(pool))
            mutants.restore()
            a, b = [v[0] for v in found.values()], [v[1] for v in found.values()]
            pairs = [[found[s, 1][lot] - found[s, -1][lot] for s in range(args.population // 2)] for lot in (0, 1)]
            best = max(found, key=lambda k: found[k][0])
            rows.append({"sigma": sigma, "parent": parent, "mutants": {f"{s}:{sign}": v for (s, sign), v in found.items()}})
            print(
                f"bruit {sigma} : mutants lot A {100 * sum(a) / len(a):.1f} % en moyenne (de {100 * min(a):.1f} à {100 * max(a):.1f}), "
                f"{sum(v > parent[0] for v in a)}/{len(a)} au-dessus du parent ; lot B {100 * sum(b) / len(b):.1f} % "
                f"(de {100 * min(b):.1f} à {100 * max(b):.1f}), {sum(v > parent[1] for v in b)}/{len(b)} au-dessus\n"
                f"  corrélation des notes entre les lots : {correlation(a, b):+.2f} ; des écarts +bruit/−bruit : {correlation(*pairs):+.2f} "
                f"(0 = hasard, 1 = même classement) ; le meilleur du lot A fait {100 * (found[best][1] - parent[1]):+.1f} points "
                f"sur le lot B face au parent ; {(time.time() - start) / 60:.0f} min",
                flush=True,
            )
        json.dump(rows, open(os.path.join(out_dir, f"{args.name}_signal.json"), "w"))
    else:
        assert args.evolving == 0 or args.evolving >= args.deaths + 2, "il faut deux survivants pour faire un enfant"
        assert not args.evolving or (args.flash < args.judge and (args.flash or (not args.cut and args.embryos == 1))), "la coupe et les embryons se notent au lot éclair, pris dans le lot de jugement"
        flash = args.flash if args.evolving else 0  # sans individu qui évolue : ni coupe, ni embryon, donc pas de lot éclair
        torch.manual_seed(args.seed)
        rng, params = random.Random(args.seed), list(model.parameters())
        held, rest = set_aside(load_problems(args.problems, None, args.seed), args.held)
        reserve, pool = set_aside(rest, args.reserve)
        print(f"problèmes : {len(held)} tenus à part, {len(reserve)} pour le jugement, {len(pool)} à vivre", flush=True)
        assert not args.niches or all(sum(p.get("task", "ecrire") == task for p in pool) >= args.lot for task in TASKS), "niches : il faut les tâches de corpus/taches.py, et au moins --lot problèmes à vivre par tâche"
        ancestor = [p.detach().cpu().clone() for p in params]
        # gènes de départ : taux échelonnés de --lr ÷ 4 à --lr × 4 pour ceux qui évoluent, --lr pour les témoins ;
        # température tirée entre --temperature ÷ 1,5 et × 1,5 pour ceux qui évoluent si c'est un gène ; σ et α communs
        rates = [args.lr * 4 ** (2 * i / (args.evolving - 1) - 1) for i in range(args.evolving)] + [args.lr] * args.controls
        heats = [args.temperature * 1.5 ** rng.uniform(-1, 1) if args.temperature_gene and i < args.evolving else args.temperature for i in range(len(rates))]
        individuals = [
            {"control": i >= args.evolving, "niche": niche(i, args.niches), "lr": lr, "temperature": heat, "sigmas": [args.sigma] * max(args.sigma_groups, 1), "alpha": args.alpha, "weights": [w.clone() for w in ancestor]}
            for i, (lr, heat) in enumerate(zip(rates, heats))
        ]
        groups = layer_groups(model, max(args.sigma_groups, 1))
        mutable = [gene for gene, on in (("lr", True), ("temperature", args.temperature_gene), ("sigmas", args.sigma_groups), ("alpha", args.alpha < 1)) if on]
        log, count, last, curriculum = open(os.path.join(out_dir, f"{args.name}.jsonl"), "a"), 0, 0.0, {}
        stdout = os.path.realpath("/proc/self/fd/1")  # le journal texte, si la sortie est redirigée vers un fichier
        files = [os.path.relpath(p, ROOT) for p in (log.name, stdout) if os.path.isfile(p)]
        tags = {"git_commit": git_commit(), "ancestor": path, "fichiers": ", ".join(files), "slots": " ; ".join(f"{k} {'témoin' if ind['control'] else 'évolue'}" + (f" {ind['niche']}" if ind["niche"] else "") for k, ind in enumerate(individuals))}
        mlflow = tracker(args.mlflow_experiment, args.name, vars(args), tags)  # pas d'artefact : chemins des fichiers en tag
        guard, strikes = practice("B") if args.guard_every else [], 0  # banc de garde, jamais vécu ni jugé ; contrôles ratés de suite
        if guard:
            (guarded,) = bench(model, tok, [ancestor], guard, args.device, args.batch, getattr(torch, args.dtype))
            print(f"garde : ancêtre {100 * guarded:.1f} % sur les {len(guard)} problèmes MBPP+ B (plus haut = mieux)", flush=True)
            track(mlflow, "log_metric", "guard_ancestor", 100 * guarded, step=0)
        while time.time() - start + last < args.hours * 3600:  # une génération de plus doit tenir dans la durée
            began = time.time()
            lots, judge = [draw_lot(pool, args.lot, curriculum, args.curriculum, rng, ind["niche"]) for ind in individuals], rng.sample(reserve, args.judge)
            reference, reference_tasks = generation(
                model, tok, individuals, ancestor, lots, judge, args.k, args.max_new, args.device, args.batch, args.tokens, getattr(torch, args.dtype),
                frontier=bool(args.frontier), curriculum=curriculum, flash=flash, cut=args.cut, guided=args.alpha < 1,
                clean=bool(args.clean), replay=args.replay, rng=rng,
            )
            evolving, controls = ([ind for ind in individuals if ind["control"] is flag] for flag in (False, True))
            # poids du mieux jugé et des témoins, pour les bancs : récrits à chaque génération (rien n'est perdu si la suite échoue)
            for label, ind in [*([("meilleur", max(evolving, key=lambda ind: ind["score"]))] if evolving else []), *((f"temoin{i}", ind) for i, ind in enumerate(controls))]:
                copy(ind["weights"], params)
                torch.save({k: v.half().cpu() for k, v in model.state_dict().items()}, os.path.join(out_dir, f"{args.name}_{label}_{model.config.hidden_size}.pth"))
            row = {"generation": count, "minutes": (time.time() - start) / 60, "ancestor": reference, "ancestor_tasks": reference_tasks}
            row["individuals"] = [{key: ind[key] for key in ("control", "niche", "lr", "temperature", "sigmas", "alpha", "score", "tasks", "flash", "cut", "right", "learned", "loss")} for ind in individuals]
            scores, marks = [ind["score"] for ind in evolving], " et ".join(f"{100 * ind['score']:.1f}" for ind in controls)
            head = f"évolués {100 * sum(scores) / len(scores):.1f} % en moyenne (de {100 * min(scores):.1f} à {100 * max(scores):.1f}), " if scores else ""
            print(
                f"génération {count} : {head}"
                f"témoins {marks} %, ancêtre {100 * reference:.1f} % sur le même lot (plus haut = mieux) ; "
                f"essais entièrement justes {100 * sum(ind['right'] for ind in individuals) / len(individuals):.1f} % ; coupés en cours de vie "
                f"{sum(ind['cut'] for ind in individuals)} ; problèmes à la frontière {len(curriculum)} ; {(time.time() - start) / 60:.0f} min",
                flush=True,
            )
            if args.niches:  # progrès dans sa niche, transfert aux autres tâches
                print(
                    "  note par tâche (plus haut = mieux ; [ ] = sa niche) : "
                    + " ; ".join(f"{i} " + " ".join(f"[{t} {100 * v:.1f}]" if t == ind["niche"] else f"{t} {100 * v:.1f}" for t, v in sorted(ind["tasks"].items())) for i, ind in enumerate(individuals))
                    + " ; ancêtre " + " ".join(f"{t} {100 * v:.1f}" for t, v in sorted(reference_tasks.items())),
                    flush=True,
                )
            if guard and (count + 1) % args.guard_every == 0 and args.niches:  # la première lignée de chaque niche, au journal seulement
                firsts = {}  # niche → sa première lignée
                for ind in individuals:
                    firsts.setdefault(ind["niche"], ind)
                row["guard"] = {"ancestor": guarded, "niches": dict(zip(firsts, bench(model, tok, [ind["weights"] for ind in firsts.values()], guard, args.device, args.batch, getattr(torch, args.dtype))))}
                print(
                    "garde (MBPP+ B, plus haut = mieux) : " + ", ".join(f"{t} {100 * v:.1f} %" for t, v in row["guard"]["niches"].items()) + f" ; ancêtre {100 * guarded:.1f} %",
                    flush=True,
                )
            elif guard and (count + 1) % args.guard_every == 0:  # le meilleur évolué et le meilleur témoin au banc de garde
                marked = [(label, max(group, key=lambda ind: ind["score"])) for label, group in (("best", evolving), ("control", controls)) if group]
                row["guard"] = {"ancestor": guarded, **dict(zip([label for label, _ in marked], bench(model, tok, [ind["weights"] for _, ind in marked], guard, args.device, args.batch, getattr(torch, args.dtype))))}
                if evolving:  # l'arrêt ne vaut que s'il y a des individus qui évoluent
                    strikes = strikes + 1 if guarded - row["guard"]["best"] >= GUARD_DROP else 0
                print(
                    f"garde (MBPP+ B, plus haut = mieux) : meilleur évolué {100 * row['guard'].get('best', float('nan')):.1f} %, meilleur témoin "
                    f"{100 * row['guard'].get('control', float('nan')):.1f} %, ancêtre {100 * guarded:.1f} % ; contrôles de suite à "
                    f"{100 * GUARD_DROP:.0f} points ou plus sous l'ancêtre : {strikes} (arrêt à 2)",
                    flush=True,
                )

            def trial(weights):
                """Notes des embryons au lot éclair de la génération, gardées dans le journal."""
                row["embryos"] = judge_all(model, tok, weights, judge[: args.flash], args.max_new, args.device, args.batch, getattr(torch, args.dtype))
                return row["embryos"]

            # (place, parent, parent) ; les nouveau-nés n'ont pas encore de note
            row["births"] = reproduce(individuals, args.deaths, rng, mutable, groups, args.embryos, trial) if evolving else []
            log.write(json.dumps(row) + "\n")
            log.flush()
            track(mlflow, "log_metrics", row_metrics(row), step=count)
            count, last = count + 1, time.time() - began
            if strikes == 2:
                print("garde : le meilleur évolué régresse au banc deux contrôles de suite, la série s'arrête", flush=True)
                break
        # note finale sur les problèmes tenus à part ; la population entière est gardée (float32, sans « moved ») pour une session suivante
        *notes, reference = judge_notes(model, tok, [ind["weights"] for ind in individuals] + [ancestor], held, args.max_new, args.device, args.batch, getattr(torch, args.dtype))
        final, tasks, reference, reference_tasks = [sum(n) / len(held) for n in notes], [by_task(held, n) for n in notes], sum(reference) / len(held), by_task(held, reference)
        evolved = [score for ind, score in zip(individuals, final) if not ind["control"]]
        controls = [score for ind, score in zip(individuals, final) if ind["control"]]
        genes = {gene: [ind[gene] for ind in individuals] for gene in ("lr", "temperature", "sigmas", "alpha", "niche")}
        log.write(json.dumps({"final": final, "ancestor": reference, "final_tasks": tasks, "ancestor_tasks": reference_tasks, "controls": [ind["control"] for ind in individuals], **genes}) + "\n")
        log.flush()
        held_metrics = {f"held_slot{k}": 100 * v for k, v in enumerate(final)} | {"held_ancestor": 100 * reference}
        held_metrics |= {f"held_slot{k}_{task}": 100 * v for k, scores in enumerate(tasks) for task, v in scores.items()}
        held_metrics |= {f"held_ancestor_{task}": 100 * v for task, v in reference_tasks.items()}
        held_metrics |= {"held_evolved_mean": 100 * sum(evolved) / len(evolved)} if evolved else {}
        held_metrics |= {"held_controls_mean": 100 * sum(controls) / len(controls)} if controls else {}
        track(mlflow, "log_metrics", held_metrics, step=count)
        track(mlflow, "end_run")
        population = [{key: value for key, value in ind.items() if key != "moved"} for ind in individuals]
        torch.save({"generation": count, "individuals": population}, os.path.join(out_dir, f"{args.name}_population.pt"))
        head = f"évolués {100 * sum(evolved) / len(evolved):.1f} % en moyenne (de {100 * min(evolved):.1f} à {100 * max(evolved):.1f}), " if evolved else ""
        print(
            f"fin : {count} générations ; sur les {len(held)} problèmes tenus à part (plus haut = mieux) : {head}"
            f"témoins {' et '.join(f'{100 * c:.1f}' for c in controls)} %, "
            f"ancêtre {100 * reference:.1f} % ; {(time.time() - start) / 60:.0f} min ; poids : {out_dir}/{args.name}_*",
            flush=True,
        )
        if args.niches:
            print(
                "  note par tâche (plus haut = mieux ; [ ] = sa niche) : "
                + " ; ".join(f"{i} " + " ".join(f"[{t} {100 * v:.1f}]" if t == ind["niche"] else f"{t} {100 * v:.1f}" for t, v in sorted(task.items())) for i, (ind, task) in enumerate(zip(individuals, tasks)))
                + " ; ancêtre " + " ".join(f"{t} {100 * v:.1f}" for t, v in sorted(reference_tasks.items())),
                flush=True,
            )
