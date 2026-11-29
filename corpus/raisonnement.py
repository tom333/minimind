"""
Problèmes de raisonnement à plusieurs étapes, générés par programme avec leur solution détaillée, en français et en
anglais. Aucun modèle enseignant : tout vient du programme, et la réponse est exacte.

Un problème décrit des quantités liées entre elles (« Tom a 3 billes de plus que Léa »), dans un ordre mélangé et avec
des phrases inutiles, puis en demande une. La solution calcule dans l'ordre les seules quantités nécessaires, une par
ligne : le nombre d'étapes est le nombre de ces calculs. Inspiré du jeu iGSM (Physics of Language Models 2.1,
Ye et al. 2024), en plus simple : nombres de 1 à 99, quatre relations (plus, moins, fois, somme).

Les prénoms de l'entraînement et ceux du test sont distincts : aucun problème de test ne peut figurer mot pour mot dans
les données d'entraînement.

Usage : python -m corpus.raisonnement [--tokens 180e6]
        → ajoute des problèmes (1 à 6 étapes, 65 % en français) au cache d'entraînement du corpus fr65, dans un nouveau
          corpus pretrain_fr65r (même validation, mêmes bornes de parties, plus la partie « raisonnement »).
"""

import argparse
import json
import os
import random
import re

LANGS = {
    "fr": dict(
        train_names="Léa Tom Paul Emma Hugo Chloé Lucas Manon Louis Camille Nathan Sarah Jules Inès Théo Jade Arthur Lina "
        "Victor Clara Adam Alice Gabriel Rose Raphaël Anna Noé Louise Sacha Margaux Maël Lou Simon Agathe Robin Zoé Axel "
        "Elsa Martin Julie".split(),
        test_names="Bastien Coralie Firmin Gisèle Honoré Ludivine Marius Odile Prosper Rosalie Séverin Yvette Anatole "
        "Bérénice Clotaire Domitille Eustache Félicie Gaspard Hortense Isidore Joséphine Léandre Mathurine".split(),
        objects="billes pommes livres timbres cartes crayons coquillages pièces bonbons autocollants".split(),
        given=["{a} a {v} {o}.", "{a} possède {v} {o}."],
        plus=["{a} a {k} {o} de plus que {b}.", "{a} possède {k} {o} de plus que {b}."],
        minus=[
            "{a} a {k} {o} de moins que {b}.",
            "{a} possède {k} {o} de moins que {b}.",
        ],
        times=[
            "{a} a {m} fois plus de {o} que {b}.",
            "{a} possède {m} fois plus de {o} que {b}.",
        ],
        sum=[
            "{a} a autant de {o} que {b} et {c} réunis.",
            "{a} possède autant de {o} que {b} et {c} ensemble.",
        ],
        words={2: "deux", 3: "trois"},
        question="Combien de {o} a {a} ?",
        head="Problème : ",
        solution="Solution :",
        answer="Réponse : ",
        line="{a} : {expr} = {v}.",
    ),
    "en": dict(
        train_names="Liam Olivia Noah Emma Oliver Ava James Sophia William Mia Henry Amelia Lucas Harper Benjamin Evelyn "
        "Jack Abigail Daniel Emily Samuel Ella Joseph Grace David Chloe Owen Lily Ryan Zoe Nathan Hannah Leo Nora Isaac "
        "Ruby Adam Alice Ethan Clara".split(),
        test_names="Barnaby Cordelia Desmond Fenella Gideon Henrietta Ignatius Lavinia Mortimer Octavia Percival "
        "Winifred Ambrose Beatrix Cornelius Drusilla Ebenezer Florentine Horatio Imogen Jasper Leopold Marigold "
        "Rupert".split(),
        objects="marbles apples books stamps cards pencils shells coins candies stickers".split(),
        given=["{a} has {v} {o}.", "{a} owns {v} {o}."],
        plus=["{a} has {k} more {o} than {b}.", "{a} owns {k} more {o} than {b}."],
        minus=["{a} has {k} fewer {o} than {b}.", "{a} owns {k} fewer {o} than {b}."],
        times=["{a} has {m} as many {o} as {b}.", "{a} owns {m} as many {o} as {b}."],
        sum=[
            "{a} has as many {o} as {b} and {c} combined.",
            "{a} owns as many {o} as {b} and {c} together.",
        ],
        words={2: "twice", 3: "three times"},
        question="How many {o} does {a} have?",
        head="Problem: ",
        solution="Solution:",
        answer="Answer: ",
        line="{a}: {expr} = {v}.",
    ),
}


def _relation(rng, b, c, t):
    """Une relation de la quantité nouvelle aux quantités b (et c pour une somme), valeurs dans [1, 99] :
    (gabarit, arguments, expression de la ligne de solution, valeur), ou None si aucune ne tient."""
    vb, vc = b[1], c[1] if c else None
    choices = []
    m = rng.choice([2, 3])
    if m * vb <= 99:
        choices.append(("times", {"m": t["words"][m]}, f"{m} × {vb}", m * vb))
    if vb >= 3:
        k = rng.randint(2, min(vb - 1, 20))
        choices.append(("minus", {"k": k}, f"{vb} − {k}", vb - k))
    k = rng.randint(2, 20)
    if vb + k <= 99:
        choices.append(("plus", {"k": k}, f"{vb} + {k}", vb + k))
    if c and vb + vc <= 99:
        choices += [("sum", {"c": c[0]}, f"{vb} + {vc}", vb + vc)] * 2
    return rng.choice(choices) if choices else None


SYLLABLES = "ba be bo da de do fa fe fo ga go ka ke ko la le li lo ma me mi mo na ne no pa pe po ra re ri ro sa se so ta te to va ve vo za zo lan len lor mar mel nor ril sel tan val ven".split()


def invented_names(rng, lang, count):
    """`count` prénoms inventés distincts (deux ou trois syllabes), jamais pris parmi les prénoms de test."""
    banned, names = set(LANGS[lang]["test_names"]), []
    while len(names) < count:
        name = "".join(rng.choice(SYLLABLES) for _ in range(rng.choice((2, 2, 3)))).capitalize()
        if name not in banned and name not in names:
            names.append(name)
    return names


def make_problem(rng, steps, lang, split="train"):
    """Un problème à `steps` étapes : (énoncé avec la question, solution détaillée, réponse)."""
    t = LANGS[lang]
    while True:
        o = rng.choice(t["objects"])
        # entraînement : prénoms inventés, en nombre illimité (avec 40 prénoms, le modèle apprenait la liste au lieu de
        # recopier l'énoncé, fiche 33) ; test : prénoms réels jamais vus à l'entraînement
        names = invented_names(rng, lang, 12) if split == "train" else t["test_names"]
        pool = iter(rng.sample(names, len(names)))  # une personne par quantité
        first = (next(pool), rng.randint(2, 20))
        statements = [rng.choice(t["given"]).format(a=first[0], v=first[1], o=o)]
        given, chain, lines = [first], [first], []
        ok = True
        for _ in range(
            steps
        ):  # chaque étape dépend de la précédente : toutes sont nécessaires
            c = None
            if (
                rng.random() < 0.3
            ):  # somme avec une donnée de l'énoncé, qui ne coûte pas d'étape
                c = (next(pool), rng.randint(2, 20))
                given.append(c)
                statements.append(rng.choice(t["given"]).format(a=c[0], v=c[1], o=o))
            rel = _relation(rng, chain[-1], c, t)
            if rel is None:
                ok = False
                break
            kind, extra, expr, v = rel  # sans somme, la donnée tirée reste dans l'énoncé comme distraction
            a = next(pool)
            statements.append(
                rng.choice(t[kind]).format(a=a, b=chain[-1][0], o=o, **extra)
            )
            chain.append((a, v))
            lines.append(t["line"].format(a=a, expr=expr, v=v))
        if not ok:
            continue
        for _ in range(1):  # une quantité inutile, tirée d'une quantité de l'énoncé
            base = rng.choice(chain + given)
            rel = _relation(rng, base, None, t)
            if rel:
                kind, extra, _, v = rel
                statements.append(
                    rng.choice(t[kind]).format(a=next(pool), b=base[0], o=o, **extra)
                )
        rng.shuffle(statements)
        if lang == "fr":  # élision : « qu'Anatole », « qu'Honoré »
            statements = [re.sub(r"\bque ([AEIOUYHÉÈÊÂÎÔ])", r"qu'\1", x) for x in statements]
        target = chain[-1]
        problem = (
            t["head"]
            + " ".join(statements)
            + " "
            + t["question"].format(o=o, a=target[0])
        )
        solution = (
            t["solution"]
            + "\n"
            + "\n".join(lines)
            + "\n"
            + t["answer"]
            + str(target[1])
        )
        return problem, solution, target[1]


def test_problems(lang, steps, count, seed=0):
    """Problèmes de test : prénoms jamais vus à l'entraînement, tirage reproductible."""
    rng = random.Random(f"test-{lang}-{steps}-{seed}")
    return [make_problem(rng, steps, lang, split="test") for _ in range(count)]


if __name__ == "__main__":
    import numpy as np
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tokens", type=float, default=180e6, help="tokens de problèmes à ajouter"
    )
    parser.add_argument("--max_steps", type=int, default=6, help="le banc teste jusqu'à 8 étapes")
    parser.add_argument("--fr_share", type=float, default=0.655)
    parser.add_argument("--data", default="dataset/fr_en/pretrain_fr65.jsonl")
    parser.add_argument("--out", default="dataset/fr_en/pretrain_fr65r.jsonl")
    parser.add_argument("--tokenizer", default="dataset/fr_en/tokenizer_fr65_16k")
    parser.add_argument("--seed", default="train", help="tirage des problèmes (un autre tirage donne d'autres problèmes)")
    parser.add_argument("--alone", action="store_true", help="problèmes seuls, sans le corpus naturel")
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    rng = random.Random(args.seed)
    chunks, total, count = [], 0, 0
    while total < args.tokens:
        lang = "fr" if rng.random() < args.fr_share else "en"
        texts = []
        for _ in range(10_000):
            problem, solution, _ = make_problem(
                rng, rng.randint(1, args.max_steps), lang
            )
            texts.append(problem + "\n" + solution)
        ids = tok(texts, add_special_tokens=False).input_ids
        flat = np.concatenate(
            [
                np.array([tok.bos_token_id] + x + [tok.eos_token_id], dtype=np.uint16)
                for x in ids
            ]
        )
        chunks.append(flat)
        total += len(flat)
        count += len(texts)
    reasoning = np.concatenate(chunks)
    natural = np.load(f"{args.data}.train_rand2000.npy", mmap_mode="r")[: 0 if args.alone else None]
    np.save(f"{args.out}.train_rand2000.npy", np.concatenate([natural, reasoning]))
    for suffix in ("val_rand2000.npy", "val_rand2000.langs.json"):
        if os.path.exists(f"{args.out}.{suffix}"):
            os.remove(f"{args.out}.{suffix}")
        os.link(f"{args.data}.{suffix}", f"{args.out}.{suffix}")
    parts = {} if args.alone else json.load(open(f"{args.data}.parts.json"))
    parts["raisonnement"] = [len(natural), len(natural) + len(reasoning)]
    json.dump(parts, open(f"{args.out}.parts.json", "w"), indent=1)
    share = len(reasoning) / (len(natural) + len(reasoning))
    print(
        f"{count} problèmes, {len(reasoning) / 1e6:.1f}M tokens ({share:.1%} du nouveau cache) → {args.out}"
    )
