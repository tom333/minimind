"""
Banc des demandes de fonctions en français (corpus/appel_code.py, jeu de test) : le modèle (ou l'assemblage) répond en
décodage glouton ; la première fonction de la réponse est extraite et exécutée dans le bac à sable (trainer/bac_a_sable.py)
sur cinq cas de test cachés. Note : part des fonctions qui réussissent tous leurs cas, pour les familles de tâches vues à
l'entraînement et pour huit familles jamais vues.

Usage : cd trainer && python eval_appel_code.py pivot.pth@fiche.json [--experts nom=p@f,… --mix mix.pth]
        bascule (l'expert code, premier de --experts, écrit seul le corps) : … --experts code=p@f --switch
"""

import argparse
import json
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from trainer.bac_a_sable import run
from trainer.discuter import answer, answer_mix, answer_switch

TEST = os.path.join(
    os.path.dirname(__file__), "..", "dataset", "code", "appel_code_test.jsonl"
)


def first_function(text):
    """Le bloc de la première fonction (ligne `def` et lignes indentées ou vides qui suivent), ou None."""
    lines = [
        line for line in text.replace("```python", "").replace("```", "").split("\n")
    ]
    start = next((i for i, line in enumerate(lines) if line.startswith("def ")), None)
    if start is None:
        return None
    end = start + 1
    while end < len(lines) and (
        not lines[end].strip() or lines[end].startswith((" ", "\t"))
    ):
        end += 1
    return "\n".join(lines[start:end]).rstrip() + "\n"


if __name__ == "__main__":
    from transformers import AutoTokenizer

    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    from trainer.eval_experts import load_weights

    parser = argparse.ArgumentParser()
    parser.add_argument("weights", help="pivot : poids.pth@fiche.json")
    parser.add_argument("--experts", default="")
    parser.add_argument("--mix", default="")
    parser.add_argument(
        "--switch",
        action="store_true",
        help="bascule : le premier expert écrit seul le corps des fonctions",
    )
    parser.add_argument("--max_new", type=int, default=220)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    def load(spec):
        p, _, f = spec.partition("@")
        meta = json.load(open(f))
        tok = AutoTokenizer.from_pretrained(
            os.path.join(os.path.dirname(__file__), "..", "dataset", meta["tokenizer"])
        )
        m = MiniMindForCausalLM(
            MiniMindConfig(vocab_size=len(tok), **meta.get("config", {}))
        )
        m.load_state_dict(load_weights(p))
        return m.to(args.device).eval(), tok

    pivot, tok = load(args.weights)
    models, mix = [pivot], None
    if args.experts:
        models += [load(s.split("=", 1)[1])[0] for s in args.experts.split(",")]
    if args.mix:
        state = torch.load(args.mix, map_location="cpu")
        mix = torch.nn.Linear(
            state["mix.weight"].size(1), state["mix.weight"].size(0)
        ).to(args.device)
        mix.load_state_dict({"weight": state["mix.weight"], "bias": state["mix.bias"]})
    items = [json.loads(line) for line in open(TEST, encoding="utf-8")]
    codes, shares = [], []
    for i, it in enumerate(items):
        if args.switch:
            text, share = answer_switch(
                pivot, models[1], tok, it["question"], args.max_new, args.device
            )
            shares.append(share)
        elif mix is None:
            text = answer(pivot, tok, it["question"], args.max_new, args.device)
        else:
            text = answer_mix(
                models, mix, tok, it["question"], args.max_new, args.device
            )[0]
        codes.append(first_function(text))
        if i in (0, len(items) - 1):
            print(f"--- {it['question']}\n{text}\n", flush=True)
    ok = run([{"code": c, "cases": it["cases"]} for c, it in zip(codes, items) if c])
    passed = iter(ok)
    results = {}
    for c, it in zip(codes, items):
        good = next(passed) if c else False
        g, n = results.get(it["split"], (0, 0))
        results[it["split"]] = (g + good, n + 1)
    print(
        "fonctions qui passent leurs tests : "
        + " ; ".join(
            f"familles {k} {100 * g / n:.0f} % ({g}/{n})"
            for k, (g, n) in results.items()
        )
        + f" ; sans fonction lisible : {sum(c is None for c in codes)}"
        + (
            f" ; tokens écrits par l'expert : {100 * sum(shares) / len(shares):.0f} %"
            if shares
            else ""
        ),
        flush=True,
    )
