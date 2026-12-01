"""
Poser des questions à un modèle ajusté à la conversation (gabarit de conversation, décodage glouton avec pénalité de
répétition 1,2 retenue à la fiche 23). Sur processeur par défaut : pratique quand la carte est prise.

Usage : cd trainer && python discuter.py poids.pth@fiche.json "question 1" "question 2" … [--max_new 160] [--device cpu]
"""

import argparse
import json
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch


@torch.no_grad()
def answer(model, tok, question, max_new, device, penalty=1.2):
    """Réponse du modèle à une question (un seul tour, sans message système)."""
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = tok(prompt, add_special_tokens=False).input_ids
    x, out = torch.tensor([ids], device=device), []
    res = model(x, use_cache=True, logits_to_keep=1)
    for _ in range(max_new):
        logits = res.logits[0, -1].float()
        seen = torch.tensor(sorted(set(ids + out)), device=device)
        logits[seen] = torch.where(
            logits[seen] > 0, logits[seen] / penalty, logits[seen] * penalty
        )
        nxt = int(logits.argmax())
        if nxt == tok.eos_token_id:
            break
        out.append(nxt)
        res = model(
            torch.tensor([[nxt]], device=device),
            past_key_values=res.past_key_values,
            use_cache=True,
            logits_to_keep=1,
        )
    return tok.decode(out)


if __name__ == "__main__":
    from transformers import AutoTokenizer

    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    from trainer.eval_experts import load_weights

    parser = argparse.ArgumentParser()
    parser.add_argument("weights", help="poids.pth@fiche.json")
    parser.add_argument("questions", nargs="+")
    parser.add_argument("--max_new", type=int, default=160)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    path, _, fiche = args.weights.partition("@")
    meta = json.load(open(fiche))
    tok = AutoTokenizer.from_pretrained(
        os.path.join(os.path.dirname(__file__), "..", "dataset", meta["tokenizer"])
    )
    model = MiniMindForCausalLM(
        MiniMindConfig(vocab_size=len(tok), **meta.get("config", {}))
    )
    model.load_state_dict(load_weights(path))
    model = model.to(args.device).eval()
    for q in args.questions:
        print(
            f"\n### {q}\n{answer(model, tok, q, args.max_new, args.device)}", flush=True
        )
