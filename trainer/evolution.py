"""
Évolution appliquée au modèle : il écrit des fonctions, Python les exécute et les note (part des exemples reproduits).
Seule compte la valeur rendue par le code écrit.

Problèmes : les fonctions réelles de corpus/voir.py (dataset/code/voir/fonctions.jsonl). L'énoncé donne la signature,
la docstring d'origine et deux exemples ; la note porte sur tous les appels connus de la fonction (les deux montrés et
ceux qui ne le sont pas). Les bancs publics n'y figurent pas (écartés par corpus/voir.py).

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

Usage : cd trainer && python evolution.py signal|population poids.pth@fiche.json [--device cuda] [--lot 256] …
"""

import argparse
import ast
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from model.attention import StaticKV
from trainer.bac_a_sable import run_outputs
from trainer.eval_humaneval import STOPS, cut
from trainer.verifier import EQ

ROOT = os.path.join(os.path.dirname(__file__), "..")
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


def load_problems(path, count, seed):
    """`count` problèmes (tous si None) tirés au hasard parmi les fonctions de plus d'une ligne à quatre appels connus : le nom,
    l'énoncé (signature, docstring d'origine, deux exemples façon doctest), les tests (appel, valeur attendue) et le
    corps écrit par l'auteur (pour vérifier la notation : il doit obtenir 1)."""
    out = []
    for line in open(path, encoding="utf-8"):
        f = json.loads(line)
        doc = ast.get_docstring(ast.parse(f["head"] + "\n    pass").body[-1]) or ""
        if len(f["body"]) < 2 or len(f["samples"]) < 4 or "\\" in doc or '"""' in doc:
            continue
        lines = f["head"].split("\n")
        sign = next(i for i, text in enumerate(lines) if text.startswith("def "))
        shown = "".join(f">>> {s['call']}\n{s['value']}\n" for s in f["samples"][:2])
        doc = "\n".join("    " + text if text else "" for text in ((doc + "\n\n" if doc else "") + shown).rstrip().split("\n"))
        prompt = "\n".join(lines[: sign + 1]) + '\n    """' + doc.lstrip() + '\n    """'
        out.append({"name": f["name"], "prompt": prompt, "tests": [(s["call"], s["value"]) for s in f["samples"]], "solution": "\n" + "\n".join(f["body"]) + "\n"})
    return random.Random(seed).sample(out, len(out) if count is None else count)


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
    for start in range(0, len(order), batch):
        rows = order[start : start + batch]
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


def grade(problems, texts):
    """Note de chaque fonction écrite : part des appels du problème dont elle rend la valeur attendue (0 si le programme
    ne se charge pas ou dépasse le délai). Exécution dans le bac à sable, par paquets en parallèle."""
    programs = [p["prompt"] + t + "\n\n" + EQ + f"\nTESTS = {p['tests']!r}\n" + CHECK for p, t in zip(problems, texts)]
    size = max(32, -(-len(programs) // 6))  # six conteneurs en parallèle
    chunks = [programs[i : i + size] for i in range(0, len(programs), size)]
    with ThreadPoolExecutor(6) as pool:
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


def learn(model, tok, pairs, lr, device, tokens, dtype=torch.float32):
    """Une passe de pas de gradient AdamW sur des fonctions (énoncé, corps) : l'énoncé est lu, la loss ne porte que sur
    les tokens du corps. Par lots de longueurs voisines, complétés à droite (rien n'y est compté), d'au plus `tokens`
    positions : la mémoire d'un pas est bornée, quel que soit l'énoncé le plus long. L'optimiseur est neuf à chaque
    appel : d'une génération à l'autre, seuls les poids restent. Rend la loss moyenne des lots, chacune mesurée avant
    son pas (None s'il n'y a rien à apprendre)."""
    ids = [([tok.bos_token_id] + tok(p, add_special_tokens=False).input_ids, tok(b, add_special_tokens=False).input_ids) for p, b in pairs]
    ids = sorted(((head + body, len(head)) for head, body in ids if body), key=lambda row: len(row[0]))  # corps vide : rien à apprendre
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
    fonctions reprises d'un dépôt à l'autre : les homonymes et les copies (même corps d'auteur) d'un problème réservé
    sont retirés des problèmes vécus, pour que rien de ce qui juge n'ait pu être appris."""
    reserve, rest = problems[:count], problems[count:]
    known = {p[key] for p in reserve for key in ("name", "solution")}
    return reserve, [p for p in rest if p["name"] not in known and p["solution"] not in known]


@torch.no_grad()
def copy(src, dst):
    """Recopie des poids tableau par tableau, sur place : d'un individu vers le modèle, ou l'inverse."""
    for s, d in zip(src, dst):
        d.copy_(s)


def child(a, b, sigma, seed):
    """Enfant de deux parents (listes de tableaux de poids) : chaque tableau vient en entier de l'un ou de l'autre, à
    pile ou face, puis reçoit un bruit proportionnel à sa valeur efficace (`sigma` = 0.01 : 1 %). Une graine, un enfant."""
    g, out = torch.Generator().manual_seed(seed), []
    for x, y in zip(a, b):
        w = (x if torch.rand((), generator=g) < 0.5 else y).clone()
        out.append(w.add_(torch.randn(w.shape, generator=g), alpha=sigma * float(w.pow(2).mean().sqrt())))
    return out


def reproduce(individuals, deaths, sigma, rng):
    """Sélection : parmi les individus qui évoluent, les `deaths` moins bien jugés meurent (à égalité, le sort décide) ;
    chacun est remplacé par l'enfant de deux survivants tirés au hasard, qui reçoit le taux d'apprentissage de l'un des
    deux multiplié par 0,8 ou 1,25 (l'exploration de l'entraînement par population). Les lignées témoins ne meurent ni
    ne se reproduisent. Rend les naissances : [(place, parent, parent)]."""
    ranked = sorted((i for i, ind in enumerate(individuals) if not ind["control"]), key=lambda i: (individuals[i]["score"], rng.random()))
    births = []
    for place in ranked[:deaths]:
        a, b = rng.sample(ranked[deaths:], 2)
        weights = child(individuals[a]["weights"], individuals[b]["weights"], sigma, rng.getrandbits(32))
        individuals[place] = {"control": False, "lr": individuals[rng.choice((a, b))]["lr"] * rng.choice((0.8, 1.25)), "weights": weights}
        births.append((place, a, b))
    return births


def judge_all(model, tok, weights, problems, max_new, device, batch, dtype=torch.float32):
    """Note moyenne de chaque jeu de poids sur les mêmes problèmes (écriture gloutonne) ; tout est noté en un passage
    dans le bac à sable. Le modèle garde les derniers poids écrits."""
    params, written = list(model.parameters()), []
    for w in weights:
        copy(w, params)
        written += write(model, tok, [p["prompt"] for p in problems], max_new, device, batch, dtype)
    notes = grade(problems * len(weights), written)
    return [sum(notes[i : i + len(problems)]) / len(problems) for i in range(0, len(notes), len(problems))]


def generation(model, tok, individuals, ancestor, lots, judge, k, temperature, max_new, device, batch, tokens, dtype=torch.float32):
    """La vie d'une génération, avant la sélection. Chaque individu, écrit dans le modèle : vit ses propres problèmes
    (`k` essais tirés par problème de son lot dans `lots`, notés dans le bac à sable), apprend de ses essais entièrement
    justes (ce qu'il apprend reste dans ses poids), puis tous sont jugés (écriture gloutonne des mêmes problèmes,
    `judge`). Inscrit pour chacun « right » (part de ses essais entièrement justes), « loss » (celle de son
    apprentissage) et « score » (sa note moyenne au jugement) ; rend la note de l'ancêtre sur le même lot."""
    params = list(model.parameters())
    for ind, lot in zip(individuals, lots):
        lived = [p for p in lot for _ in range(k)]
        copy(ind["weights"], params)
        tries = write(model, tok, [p["prompt"] for p in lived], max_new, device, batch, dtype, temperature)
        right = [(p["prompt"], t) for p, t, score in zip(lived, tries, grade(lived, tries)) if score == 1]
        ind["right"], ind["loss"] = len(right) / len(lived), learn(model, tok, right, ind["lr"], device, tokens, dtype)
        copy(params, ind["weights"])
    *scores, reference = judge_all(model, tok, [ind["weights"] for ind in individuals] + [ancestor], judge, max_new, device, batch, dtype)
    for ind, score in zip(individuals, scores):
        ind["score"] = score
    return reference


if __name__ == "__main__":
    from transformers import AutoTokenizer

    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    from trainer.eval_experts import load_weights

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
    parser.add_argument("--temperature", type=float, default=0.8, help="population : température du tirage des essais")
    parser.add_argument("--lr", type=float, default=5e-6, help="population : taux d'apprentissage des témoins ; ceux qui évoluent partent échelonnés de ÷4 à ×4 (étalonnage : 5e-6 et 1e-5 font mieux que 2e-5 dès deux générations)")
    parser.add_argument("--tokens", type=int, default=2048, help="population : tokens par pas de gradient au plus (borne la mémoire de l'apprentissage)")
    parser.add_argument("--judge", type=int, default=512, help="population : problèmes du lot de jugement")
    parser.add_argument("--held", type=int, default=1024, help="population : problèmes tenus à part, jamais vécus ni jugés : note finale")
    parser.add_argument("--reserve", type=int, default=4096, help="population : problèmes réservés au jugement, jamais vécus ni appris")
    parser.add_argument("--sigma", type=float, default=0.01, help="population : bruit ajouté aux poids d'un enfant (relatif à chaque tableau)")
    parser.add_argument("--hours", type=float, default=4.0, help="population : durée")
    parser.add_argument("--max_new", type=int, default=128)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"], help="précision des calculs sur la carte")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", default="evolution")
    args = parser.parse_args()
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
        return write(model, tok, [p["prompt"] for p in problems], args.max_new, args.device, args.batch, getattr(torch, args.dtype))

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
        assert args.evolving >= args.deaths + 2, "il faut deux survivants pour faire un enfant"
        torch.manual_seed(args.seed)
        rng, params = random.Random(args.seed), list(model.parameters())
        held, rest = set_aside(load_problems(args.problems, None, args.seed), args.held)
        reserve, pool = set_aside(rest, args.reserve)
        print(f"problèmes : {len(held)} tenus à part, {len(reserve)} pour le jugement, {len(pool)} à vivre", flush=True)
        ancestor = [p.detach().cpu().clone() for p in params]
        # gène de départ : taux échelonnés de --lr ÷ 4 à --lr × 4 pour ceux qui évoluent, --lr pour les témoins
        rates = [args.lr * 4 ** (2 * i / (args.evolving - 1) - 1) for i in range(args.evolving)] + [args.lr] * args.controls
        individuals = [{"control": i >= args.evolving, "lr": lr, "weights": [w.clone() for w in ancestor]} for i, lr in enumerate(rates)]
        log, count, last = open(os.path.join(out_dir, f"{args.name}.jsonl"), "a"), 0, 0.0
        while time.time() - start + last < args.hours * 3600:  # une génération de plus doit tenir dans la durée
            began = time.time()
            lots, judge = [rng.sample(pool, args.lot) for _ in individuals], rng.sample(reserve, args.judge)
            reference = generation(model, tok, individuals, ancestor, lots, judge, args.k, args.temperature, args.max_new, args.device, args.batch, args.tokens, getattr(torch, args.dtype))
            evolving, controls = ([ind for ind in individuals if ind["control"] is flag] for flag in (False, True))
            # poids du mieux jugé et des témoins, pour les bancs : récrits à chaque génération (rien n'est perdu si la suite échoue)
            for label, ind in [("meilleur", max(evolving, key=lambda ind: ind["score"])), *((f"temoin{i}", ind) for i, ind in enumerate(controls))]:
                copy(ind["weights"], params)
                torch.save({k: v.half().cpu() for k, v in model.state_dict().items()}, os.path.join(out_dir, f"{args.name}_{label}_{model.config.hidden_size}.pth"))
            row = {"generation": count, "minutes": (time.time() - start) / 60, "ancestor": reference}
            row["individuals"] = [{key: ind[key] for key in ("control", "lr", "score", "right", "loss")} for ind in individuals]
            scores, marks = [ind["score"] for ind in evolving], " et ".join(f"{100 * ind['score']:.1f}" for ind in controls)
            print(
                f"génération {count} : évolués {100 * sum(scores) / len(scores):.1f} % en moyenne (de {100 * min(scores):.1f} à {100 * max(scores):.1f}), "
                f"témoins {marks} %, ancêtre {100 * reference:.1f} % sur le même lot (plus haut = mieux) ; "
                f"essais entièrement justes {100 * sum(ind['right'] for ind in individuals) / len(individuals):.1f} % ; {(time.time() - start) / 60:.0f} min",
                flush=True,
            )
            row["births"] = reproduce(individuals, args.deaths, args.sigma, rng)  # (place, parent, parent) ; les nouveau-nés n'ont pas encore de note
            log.write(json.dumps(row) + "\n")
            log.flush()
            count, last = count + 1, time.time() - began
        # note finale sur les problèmes tenus à part ; la population entière est gardée (float32) pour une session suivante
        *final, reference = judge_all(model, tok, [ind["weights"] for ind in individuals] + [ancestor], held, args.max_new, args.device, args.batch, getattr(torch, args.dtype))
        evolved = [score for ind, score in zip(individuals, final) if not ind["control"]]
        controls = [score for ind, score in zip(individuals, final) if ind["control"]]
        log.write(json.dumps({"final": final, "ancestor": reference, "controls": [ind["control"] for ind in individuals], "lr": [ind["lr"] for ind in individuals]}) + "\n")
        log.flush()
        torch.save({"generation": count, "individuals": individuals}, os.path.join(out_dir, f"{args.name}_population.pt"))
        print(
            f"fin : {count} générations ; sur les {len(held)} problèmes tenus à part (plus haut = mieux) : évolués {100 * sum(evolved) / len(evolved):.1f} % "
            f"en moyenne (de {100 * min(evolved):.1f} à {100 * max(evolved):.1f}), témoins {' et '.join(f'{100 * c:.1f}' for c in controls)} %, "
            f"ancêtre {100 * reference:.1f} % ; {(time.time() - start) / 60:.0f} min ; poids : {out_dir}/{args.name}_*",
            flush=True,
        )
