"""
Banc de raisonnement pour un modèle pré-entraîné (sans format de conversation) : problèmes de corpus/raisonnement.py à
1 à 8 étapes, en français et en anglais, avec des prénoms jamais vus à l'entraînement. L'entraînement en contient de
1 à 6 étapes : 7 et 8 mesurent si l'enchaînement se prolonge au-delà de ce qui a été vu. Le modèle reçoit l'énoncé
suivi de « Solution : » et écrit la suite (décodage glouton) ; seule la réponse finale est notée. Repère : un modèle
qui n'a jamais vu ces problèmes.

Usage : cd trainer && python eval_raisonnement.py nom=poids.pth[@fiche.json] … [--count 50] [--passes 1,2,4]
        (--passes : nombres de passages essayés pour un modèle en boucle ; fiche = {"tokenizer": …, "config": {…}})
"""

import argparse
import json
import os
import re
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from corpus.raisonnement import LANGS, test_problems
from trainer.eval_cross import SEQ

ANSWER = re.compile(r"(?:Réponse|Answer)\s*:\s*(\d+)")


def cases(tok, lang, steps, count):
    """`count` problèmes de test qui tiennent dans le contexte d'entraînement : (ids de l'énoncé, longueur de la
    solution en tokens, réponse). L'énoncé s'arrête au dernier token qui finit avant la solution."""
    out, seed = [], 0
    while len(out) < count:
        for problem, solution, answer in test_problems(lang, steps, count, seed):
            text = problem + "\n" + solution
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            if len(enc.input_ids) + 1 > SEQ:
                continue
            cut = len(problem) + 1 + len(LANGS[lang]["solution"])
            n = sum(end <= cut for _, end in enc.offset_mapping)
            out.append(
                ([tok.bos_token_id] + enc.input_ids[:n], len(enc.input_ids) - n, answer)
            )
        seed += 1
    return out[:count]


@torch.no_grad()
def solve(model, prompts, max_new, device, pad=0):
    """Décodage glouton par lot, sans cache : à chaque pas, le lot entier est relu (complété à droite, ce que
    l'attention causale ignore) et chaque problème reçoit le token le plus probable après son dernier token."""
    pos = torch.tensor([len(p) for p in prompts], device=device)
    batch = torch.full(
        (len(prompts), int(pos.max()) + max_new), pad, dtype=torch.long, device=device
    )
    for i, p in enumerate(prompts):
        batch[i, : len(p)] = torch.tensor(p)
    rows = torch.arange(len(prompts), device=device)
    for _ in range(max_new):
        with torch.autocast(device, dtype=torch.bfloat16):
            hidden = model.model(batch[:, : int(pos.max())])[0]
            nxt = model.lm_head(hidden[rows, pos - 1]).argmax(-1)
        batch[rows, pos] = nxt
        pos += 1
    return [batch[i, len(p) : len(p) + max_new].tolist() for i, p in enumerate(prompts)]


def score(model, tok, langs, max_steps, count, device):
    """{(langue, étapes): (bonnes réponses, réponses lisibles)}, et un exemple de solution écrite par langue."""
    results, examples = {}, {}
    for lang in langs:
        for steps in range(1, max_steps + 1):
            items = cases(tok, lang, steps, count)
            outputs = solve(
                model,
                [p for p, _, _ in items],
                max(n for _, n, _ in items) + 12,
                device,
            )
            good = readable = 0
            for (prompt, _, answer), out in zip(items, outputs):
                found = ANSWER.search(tok.decode(out))
                readable += bool(found)
                good += bool(found) and int(found.group(1)) == answer
            results[lang, steps] = (good / count, readable / count)
            if steps == 3:
                examples[lang] = (
                    tok.decode(items[0][0][1:])
                    + tok.decode(outputs[0]).split("\n\n")[0]
                )
    return results, examples


if __name__ == "__main__":
    from transformers import AutoTokenizer

    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    from trainer.eval_experts import load_weights

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "models", nargs="+", help="nom=poids.pth ou nom=poids.pth@fiche.json"
    )
    parser.add_argument(
        "--count",
        type=int,
        default=50,
        help="problèmes par case (une case vaut à ±7 points près)",
    )
    parser.add_argument("--max_steps", type=int, default=8)
    parser.add_argument("--langs", default="fr,en")
    parser.add_argument(
        "--passes",
        default="",
        help="nombres de passages à essayer pour un modèle en boucle, ex. 1,2,4",
    )
    parser.add_argument(
        "--tokenizer_path", default="../dataset/fr_en/tokenizer_fr65_16k"
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer_path)
    langs = args.langs.split(",")
    head = "".join(
        f"{lang} {s:<5}" for lang in langs for s in range(1, args.max_steps + 1)
    )
    print(f"{'modèle (bonnes réponses, %)':34}{head}  {'moy. 1-6':>9}{'moy. 7-8':>9}")
    for spec in args.models:
        name, path = spec.split("=", 1)
        path, _, fiche = path.partition("@")
        config = json.load(open(fiche)).get("config", {}) if fiche else {}
        model = MiniMindForCausalLM(MiniMindConfig(vocab_size=len(tok), **config))
        model.load_state_dict(load_weights(path))
        model = model.to(args.device).eval()
        for passes in (
            [int(p) for p in args.passes.split(",")]
            if args.passes and model.model.loop
            else [None]
        ):
            model.model.loop_passes = passes
            results, examples = score(
                model, tok, langs, args.max_steps, args.count, args.device
            )
            label = name + (f", {passes} passage(s)" if passes else "")
            cells = "".join(
                f"{100 * results[lang, s][0]:5.0f}   "
                for lang in langs
                for s in range(1, args.max_steps + 1)
            )
            seen = [
                results[lang, s][0]
                for lang in langs
                for s in range(1, min(6, args.max_steps) + 1)
            ]
            beyond = [
                results[lang, s][0]
                for lang in langs
                for s in range(7, args.max_steps + 1)
            ]
            mean = lambda v: f"{100 * sum(v) / len(v):9.1f}" if v else f"{'—':>9}"
            print(f"{label:34}{cells}{mean(seen)}{mean(beyond)}", flush=True)
            unreadable = [
                f"{lang} {s}"
                for lang in langs
                for s in range(1, args.max_steps + 1)
                if results[lang, s][1] < 0.9
            ]
            if unreadable:
                print(
                    f"{'':34}réponse illisible dans plus de 10 % des cas : {', '.join(unreadable)}"
                )
            for lang, text in examples.items():
                print(
                    f"   exemple {lang}, 3 étapes :\n      "
                    + text.replace("\n", "\n      ")
                )
