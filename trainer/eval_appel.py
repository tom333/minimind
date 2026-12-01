"""
Banc des questions d'exécution posées en français (corpus/appel_execution.py, jeu de test) : « que renvoie f(3) si … »,
ou un programme donné dans la question. Le modèle (ou l'assemblage) répond en décodage glouton ; la valeur retenue est
celle de la dernière phrase « … renvoie X. », à défaut la dernière ligne « # retour : X ». Note : valeur exacte.

Usage : cd trainer && python eval_appel.py pivot.pth@fiche.json [--experts nom=p@f,… --mix mix.pth] [--count 50]
"""

import argparse
import json
import os
import re
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from trainer.discuter import answer, answer_mix

SENTENCE = re.compile(r"renvoie (.+?)\.\s*$", re.M)
RETURN = re.compile(r"# retour : (.*)")
TEST = os.path.join(
    os.path.dirname(__file__), "..", "dataset", "code", "appel_test.jsonl"
)


def found_value(text):
    """Valeur donnée par la réponse : dernière phrase « renvoie X. », sinon dernière ligne « # retour : X »."""
    for pattern in (SENTENCE, RETURN):
        values = pattern.findall(text)
        if values:
            return values[-1].strip()
    return None


if __name__ == "__main__":
    from transformers import AutoTokenizer

    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    from trainer.eval_experts import load_weights

    parser = argparse.ArgumentParser()
    parser.add_argument("weights", help="pivot : poids.pth@fiche.json")
    parser.add_argument("--experts", default="")
    parser.add_argument("--mix", default="")
    parser.add_argument(
        "--count", type=int, default=50, help="questions par sorte (formule, programme)"
    )
    parser.add_argument("--max_new", type=int, default=400)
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
        state = torch.load(args.mix, map_location="cpu")
        mix = torch.nn.Linear(
            state["mix.weight"].size(1), state["mix.weight"].size(0)
        ).to(args.device)
        mix.load_state_dict({"weight": state["mix.weight"], "bias": state["mix.bias"]})
    items = [json.loads(line) for line in open(TEST, encoding="utf-8")]
    results, shown = {}, 0
    for kind in ("formule", "programme"):
        chosen = [it for it in items if it["kind"] == kind][: args.count]
        good = 0
        for it in chosen:
            if mix is None:
                text = answer(pivot, tok, it["question"], args.max_new, args.device)
            else:
                text, _ = answer_mix(
                    models, mix, tok, it["question"], args.max_new, args.device
                )
            good += found_value(text) == it["value"]
            if shown < 2 and kind == "formule":
                print(
                    f"--- {it['question']}\n{text}\n(attendu : {it['value']})",
                    flush=True,
                )
                shown += 1
        results[kind] = (good, len(chosen))
    print(
        "bonnes réponses : "
        + " ; ".join(
            f"{k} {100 * g / n:.0f} % ({g}/{n})" for k, (g, n) in results.items()
        ),
        flush=True,
    )
