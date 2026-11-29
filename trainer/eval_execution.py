"""
Banc de l'expert « exécution » : des programmes Python générés et tenus à part (corpus/execution.py), que le modèle
doit exécuter de tête. Il reçoit le programme et l'appel (« # exécution de f(...) »), écrit la trace ligne à ligne
(décodage glouton), et seule la valeur rendue (« # retour : ... ») est notée. Les programmes sont classés par nombre
d'étapes de leur trace ; l'entraînement en contient 40 au plus : au-delà, le banc mesure si la simulation se prolonge.

Usage : cd trainer && python eval_execution.py nom=poids.pth@fiche.json … [--count 100]
"""

import argparse
import json
import os
import re
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from trainer.eval_raisonnement import solve

BUCKETS = [(1, 5), (6, 10), (11, 20), (21, 40), (41, 80)]
RETURN = re.compile(r"# retour : (.*)")
TEST = os.path.join(
    os.path.dirname(__file__), "..", "dataset", "code", "execution", "test.jsonl"
)


def score(model, tok, count, device, batch=32):
    """{(min, max): (bonnes réponses, réponses lisibles, programmes)} et un exemple de trace écrite (6 à 10 étapes)."""
    items = [json.loads(line) for line in open(TEST, encoding="utf-8")]
    results, example = {}, None
    for lo, hi in BUCKETS:
        chosen = [it for it in items if lo <= it["steps"] <= hi][:count]
        good = readable = 0
        for i in range(0, len(chosen), batch):
            part = chosen[i : i + batch]
            prompts = [
                [tok.bos_token_id]
                + tok(it["prompt"], add_special_tokens=False).input_ids
                for it in part
            ]
            longest = max(
                len(tok(it["text"], add_special_tokens=False).input_ids) - len(p) + 1
                for it, p in zip(part, prompts)
            )
            for it, out in zip(
                part, solve(model, prompts, min(longest + 16, 1024), device)
            ):
                found = RETURN.search(tok.decode(out))
                readable += bool(found)
                good += bool(found) and found.group(1).strip() == it["value"]
                if example is None and lo == 6:
                    example = it["prompt"] + tok.decode(out).split("\n\n")[0]
        results[lo, hi] = (good, readable, len(chosen))
    return results, example



def sampled(model, tok, count, device, k, temperature):
    """Avec k traces tirées au hasard par programme : {(min, max): (vote juste, au moins une juste, programmes)}.
    Le vote prend la valeur rendue la plus fréquente parmi les traces lisibles."""
    from collections import Counter

    from trainer.grpo import cut, sample, value

    items = [json.loads(line) for line in open(TEST, encoding="utf-8")]
    results = {}
    for lo, hi in BUCKETS:
        chosen = [it for it in items if lo <= it["steps"] <= hi][:count]
        vote = anyone = 0
        for it in chosen:
            prompt = [tok.bos_token_id] + tok(it["prompt"], add_special_tokens=False).input_ids
            budget = min(len(tok(it["text"], add_special_tokens=False).input_ids) - len(prompt) + 24, 1024)
            outs = sample(model, prompt, k, budget, temperature, device, tok.eos_token_id)
            values = [v for v in (value(tok, cut(o, tok.eos_token_id)) for o in outs) if v is not None]
            vote += bool(values) and Counter(values).most_common(1)[0][0] == it["value"]
            anyone += it["value"] in values
        results[lo, hi] = (vote, anyone, len(chosen))
    return results

if __name__ == "__main__":
    from transformers import AutoTokenizer

    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    from trainer.eval_experts import load_weights

    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", help="nom=poids.pth@fiche.json")
    parser.add_argument(
        "--count", type=int, default=100, help="programmes par case (±5 points à 50 %)"
    )
    parser.add_argument("--samples", type=int, default=0, help="k traces tirées par programme : vote et « au moins une juste »")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    data_dir = os.path.join(os.path.dirname(__file__), "..", "dataset")
    print(
        f"{'modèle (valeur rendue exacte, %)':36}"
        + "".join(f"{f'{lo}-{hi} étapes':>14}" for lo, hi in BUCKETS)
    )
    for spec in args.models:
        name, path = spec.split("=", 1)
        path, _, fiche = path.partition("@")
        meta = json.load(open(fiche))
        tok = AutoTokenizer.from_pretrained(os.path.join(data_dir, meta["tokenizer"]))
        model = MiniMindForCausalLM(
            MiniMindConfig(vocab_size=len(tok), **meta.get("config", {}))
        )
        model.load_state_dict(load_weights(path))
        model = model.to(args.device).eval()
        results, example = score(model, tok, args.count, args.device)
        cells = "".join(
            f"{100 * g / max(n, 1):10.0f} ({n})" for g, _, n in results.values()
        )
        print(f"{name:36}{cells}", flush=True)
        unreadable = [
            f"{lo}-{hi}" for (lo, hi), (_, r, n) in results.items() if n and r < 0.9 * n
        ]
        if unreadable:
            print(
                f"{'':36}valeur rendue illisible dans plus de 10 % des cas : {', '.join(unreadable)}"
            )
        if args.samples:
            extra = sampled(model, tok, args.count, args.device, args.samples, args.temperature)
            print(f"{'  vote sur ' + str(args.samples) + ' traces':36}" + "".join(f"{100 * v / max(n, 1):10.0f} ({n})" for v, _, n in extra.values()))
            print(f"{'  au moins une juste sur ' + str(args.samples):36}" + "".join(f"{100 * a / max(n, 1):10.0f} ({n})" for _, a, n in extra.values()), flush=True)
        if example:
            print(
                "   exemple, 6 à 10 étapes :\n      "
                + example.replace("\n", "\n      ")
            )
        del model
        torch.cuda.empty_cache()
