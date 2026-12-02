"""
HumanEval+ (EvalPlus : 164 fonctions à compléter, tests renforcés), le banc public de référence pour situer un modèle
de code. Le modèle reçoit la signature et la docstring, écrit le corps en décodage glouton, coupé aux marques habituelles
(nouvelle fonction, classe, code de premier niveau) ; le programme complété et ses tests s'exécutent dans le bac à sable
(trainer/bac_a_sable.py). Le prompt est donné sans ses blancs finaux (convention de bigcode-evaluation-harness) : un saut
de ligne final isolé, rare pour un tokenizer BPE qui le colle d'habitude à l'indentation, fait conclure le document. Note : pass@1, part des problèmes dont tous les tests passent. Plus haut = mieux.

Usage : cd trainer && python eval_humaneval.py nom=poids.pth@fiche.json nom2=hf:dépôt … [--device cpu] [--limit 0]
        assemblage (fiche 36) : python eval_humaneval.py nom=pivot.pth@fiche.json --experts code=p@f,exec=p@f --mix mix.pth
"""

import argparse
import json
import os
import sys
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from trainer.bac_a_sable import run_programs

DATA = os.path.join(
    os.path.dirname(__file__), "..", "dataset", "bancs", "humanevalplus.jsonl"
)
STOPS = [
    "\ndef ",
    "\nclass ",
    "\nif __name__",
    "\nprint(",
    "\n#",
    "\n@",
    "\n```",
    "\nassert ",
]


def cut(text):
    """La complétion jusqu'à la première marque d'arrêt (le corps de la fonction seulement)."""
    ends = [text.find(s) for s in STOPS if s in text]
    return text[: min(ends)] if ends else text


@torch.no_grad()
def complete(model, tok, prompt, max_new, device, bos=True):
    """Complétion gloutonne avec cache, arrêtée dès qu'une marque d'arrêt apparaît."""
    ids = ([tok.bos_token_id] if bos and tok.bos_token_id is not None else []) + tok(
        prompt, add_special_tokens=False
    ).input_ids
    res, out = model(torch.tensor([ids], device=device), use_cache=True), []
    for i in range(max_new):
        nxt = int(res.logits[0, -1].argmax())
        if nxt == tok.eos_token_id:
            break
        out.append(nxt)
        if i % 8 == 7 and any(s in tok.decode(out) for s in STOPS):
            break
        res = model(
            torch.tensor([[nxt]], device=device),
            past_key_values=res.past_key_values,
            use_cache=True,
        )
    return cut(tok.decode(out))


@torch.no_grad()
def complete_mix(models, mix, tok, prompt, max_new, device):
    """Même complétion pour l'assemblage : chaque modèle lit le texte avec son cache, la porte (qui lit l'état final du
    pivot, premier modèle) mêle leurs distributions token par token (trainer/discuter.py:answer_mix, sans pénalité)."""
    ids = [tok.bos_token_id] + tok(prompt, add_special_tokens=False).input_ids
    x, out, caches = torch.tensor([ids], device=device), [], [None] * len(models)
    for i in range(max_new):
        logps, hub = [], None
        for k, m in enumerate(models):
            h, caches[k], _ = m.model(x, past_key_values=caches[k], use_cache=True)
            hub = h[:, -1] if k == 0 else hub
            logps.append(m.lm_head(h[:, -1]).float().log_softmax(-1))
        g = mix(hub).float().log_softmax(-1)
        nxt = int(
            torch.logsumexp(torch.stack(logps, -1) + g.unsqueeze(-2), -1)[0].argmax()
        )
        if nxt == tok.eos_token_id:
            break
        out.append(nxt)
        if i % 8 == 7 and any(s in tok.decode(out) for s in STOPS):
            break
        x = torch.tensor([[nxt]], device=device)
    return cut(tok.decode(out))


if __name__ == "__main__":
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    from trainer.eval_experts import load_weights

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "models", nargs="+", help="nom=poids.pth@fiche.json ou nom=hf:dépôt"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max_new", type=int, default=384)
    parser.add_argument(
        "--limit", type=int, default=0, help="nombre de problèmes (0 = les 164)"
    )
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="réécrire les réponses même si elles existent déjà",
    )
    parser.add_argument(
        "--experts",
        default="",
        help="assemblage : nom=poids.pth@fiche.json,… (le modèle donné est le pivot)",
    )
    parser.add_argument(
        "--mix",
        default="",
        help="paramètres appris de l'assemblage (trainer/couture.py --save)",
    )
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    problems = [json.loads(line) for line in open(DATA)]
    problems = problems[: args.limit] if args.limit else problems
    for spec in args.models:
        name, path = spec.split("=", 1)
        start = time.time()
        if path.startswith("hf:"):
            tok = AutoTokenizer.from_pretrained(path[3:])
            model = (
                AutoModelForCausalLM.from_pretrained(path[3:], dtype=torch.float32)
                .to(args.device)
                .eval()
            )
            bos = False
        else:
            path, _, fiche = path.partition("@")
            meta = json.load(open(fiche))
            tok = AutoTokenizer.from_pretrained(
                os.path.join(
                    os.path.dirname(__file__), "..", "dataset", meta["tokenizer"]
                )
            )
            model = MiniMindForCausalLM(
                MiniMindConfig(vocab_size=len(tok), **meta.get("config", {}))
            )
            model.load_state_dict(load_weights(path))
            model = model.to(args.device).eval()
            bos = True
            if args.mix:  # assemblage : le pivot, puis les experts dans l'ordre de l'entraînement de la porte
                models = [model]
                for expert in args.experts.split(","):
                    p, _, f = expert.split("=", 1)[1].partition("@")
                    m = MiniMindForCausalLM(
                        MiniMindConfig(
                            vocab_size=len(tok), **json.load(open(f)).get("config", {})
                        )
                    )
                    m.load_state_dict(load_weights(p))
                    models.append(m.to(args.device).eval())
                state = torch.load(args.mix, map_location="cpu")
                mix = torch.nn.Linear(
                    state["mix.weight"].size(1), state["mix.weight"].size(0)
                ).to(args.device)
                mix.load_state_dict(
                    {"weight": state["mix.weight"], "bias": state["mix.bias"]}
                )
        out = os.path.join(
            os.path.dirname(__file__),
            "..",
            "out",
            "evals",
            f"humanevalplus_{name}.jsonl",
        )
        if (
            os.path.exists(out) and not args.regenerate
        ):  # réponses déjà écrites : seule l'exécution est refaite
            completions = [
                json.loads(line)["completion"] for line in open(out, encoding="utf-8")
            ][: len(problems)]
        else:
            completions = [
                complete_mix(
                    models, mix, tok, p["prompt"].rstrip(), args.max_new, args.device
                )
                if args.mix
                else complete(
                    model, tok, p["prompt"].rstrip(), args.max_new, args.device, bos
                )
                for p in problems
            ]
            with open(
                out, "w", encoding="utf-8"
            ) as f:  # enregistrées avant l'exécution : rien n'est perdu si elle échoue
                for p, c in zip(problems, completions):
                    f.write(
                        json.dumps(
                            {"task_id": p["task_id"], "completion": c},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
        programs = [
            p["prompt"].rstrip()
            + c
            + "\n\n"
            + p["test"]
            + f"\ncheck({p['entry_point']})\n"
            for p, c in zip(problems, completions)
        ]
        passed = run_programs(programs)
        out = os.path.join(
            os.path.dirname(__file__),
            "..",
            "out",
            "evals",
            f"humanevalplus_{name}.jsonl",
        )
        with open(out, "w", encoding="utf-8") as f:
            for p, c, ok in zip(problems, completions, passed):
                f.write(
                    json.dumps(
                        {"task_id": p["task_id"], "completion": c, "passed": ok},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        print(
            f"{name} : HumanEval+ pass@1 {100 * sum(passed) / len(passed):.1f} % ({sum(passed)}/{len(passed)}) "
            f"en {(time.time() - start) / 60:.0f} min",
            flush=True,
        )
        del model
