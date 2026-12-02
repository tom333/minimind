"""
Poser des questions à un modèle ajusté à la conversation (gabarit de conversation, décodage glouton avec pénalité de
répétition 1,2 retenue à la fiche 23). Sur processeur par défaut : pratique quand la carte est prise.

Usage : cd trainer && python discuter.py poids.pth@fiche.json "question 1" "question 2" … [--max_new 160] [--device cpu]
"""

import argparse
import json
import os
import re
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


@torch.no_grad()
def answer_mix(models, mix, tok, question, max_new, device, penalty=1.2):
    """Réponse de l'assemblage (fiche 36, mélange des sorties) : chaque modèle lit le texte avec son propre cache, et
    la porte, qui lit l'état final du pivot (premier modèle), mêle leurs distributions token par token. Rend aussi la
    part des tokens écrits principalement par chaque modèle."""
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = tok(prompt, add_special_tokens=False).input_ids
    x, out, caches, writers = (
        torch.tensor([ids], device=device),
        [],
        [None] * len(models),
        [],
    )
    for _ in range(max_new):
        logps, hub = [], None
        for i, m in enumerate(models):
            h, caches[i], _ = m.model(x, past_key_values=caches[i], use_cache=True)
            hub = h[:, -1] if i == 0 else hub
            logps.append(m.lm_head(h[:, -1]).float().log_softmax(-1))
        g = mix(hub).float().log_softmax(-1)
        logits = torch.logsumexp(torch.stack(logps, -1) + g.unsqueeze(-2), -1)[0]
        seen = torch.tensor(sorted(set(ids + out)), device=device)
        logits[seen] = torch.where(
            logits[seen] > 0, logits[seen] / penalty, logits[seen] * penalty
        )
        nxt = int(logits.argmax())
        if nxt == tok.eos_token_id:
            break
        out.append(nxt)
        writers.append(int(g.argmax()))
        x = torch.tensor([[nxt]], device=device)
    return tok.decode(out), [
        writers.count(i) / max(len(writers), 1) for i in range(len(models))
    ]


# fin de la docstring d'une fonction : le moment où le pivot passe la main à l'expert code
DOCSTRING_END = re.compile(r"def \w+\(.*\).*:\n[ \t]+(\"\"\"|''')[\s\S]*?\1[^\n]*\n")


@torch.no_grad()
def greedy(model, tok, ids, max_new, device, penalty=1.0, stop=None):
    """Tokens écrits par un modèle seul à la suite de ids (glouton, avec cache), jusqu'à EOS ou stop(texte écrit)."""
    out, res = (
        [],
        model(torch.tensor([ids], device=device), use_cache=True, logits_to_keep=1),
    )
    for _ in range(max_new):
        logits = res.logits[0, -1].float()
        if penalty != 1.0:
            seen = torch.tensor(sorted(set(ids + out)), device=device)
            logits[seen] = torch.where(
                logits[seen] > 0, logits[seen] / penalty, logits[seen] * penalty
            )
        nxt = int(logits.argmax())
        if nxt == tok.eos_token_id:
            break
        out.append(nxt)
        if stop and stop(tok.decode(out)):
            break
        res = model(
            torch.tensor([[nxt]], device=device),
            past_key_values=res.past_key_values,
            use_cache=True,
            logits_to_keep=1,
        )
    return out


def answer_switch(
    pivot,
    expert,
    tok,
    question,
    max_new,
    device,
    penalty=1.2,
    body_max=256,
    tail_max=80,
):
    """Passage de main par bascule (plutôt que mélange) : le pivot écrit seul ; dès qu'il a fermé la docstring d'une
    fonction, l'expert code écrit seul le corps en ne lisant que le code (étiquette, en-tête, docstring : son format
    d'entraînement), sans pénalité de répétition, jusqu'à la fin de la fonction ; le pivot reprend ensuite la main sur
    toute la réponse. Rend le texte et la part des tokens écrits par l'expert."""
    from trainer.eval_humaneval import STOPS, cut

    prompt = tok.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = tok(prompt, add_special_tokens=False).input_ids
    head = greedy(pivot, tok, ids, max_new, device, penalty, stop=DOCSTRING_END.search)
    text = tok.decode(head)
    found = DOCSTRING_END.search(text)
    if not found:  # pas de fonction : la réponse du pivot seul
        return text, 0.0
    text = text[: found.end()]
    tag = text.rfind(
        "# pratiques", 0, found.start()
    )  # l'étiquette, si le pivot l'a écrite juste avant
    code = text[tag if tag >= 0 else found.start() :]
    body_ids = greedy(
        expert,
        tok,
        [tok.bos_token_id] + tok(code, add_special_tokens=False).input_ids,
        body_max,
        device,
        stop=lambda t: any(s in t for s in STOPS),
    )
    body = cut(tok.decode(body_ids)).rstrip() + "\n"
    text += body
    tail = greedy(
        pivot,
        tok,
        ids + tok(text, add_special_tokens=False).input_ids,
        tail_max,
        device,
        penalty,
    )
    n_body = len(tok(body, add_special_tokens=False).input_ids)
    return text + tok.decode(tail), n_body / max(len(head) + n_body + len(tail), 1)


if __name__ == "__main__":
    from transformers import AutoTokenizer

    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    from trainer.eval_experts import load_weights

    parser = argparse.ArgumentParser()
    parser.add_argument("weights", help="poids.pth@fiche.json")
    parser.add_argument("questions", nargs="+")
    parser.add_argument("--max_new", type=int, default=160)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--experts",
        default="",
        help="assemblage : nom=poids.pth@fiche.json,… (le premier argument est le pivot)",
    )
    parser.add_argument(
        "--mix",
        default="",
        help="paramètres appris de l'assemblage (trainer/couture.py --save)",
    )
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
    if args.experts:
        names, models = ["pivot"], [model]
        for spec in args.experts.split(","):
            name, p = spec.split("=", 1)
            p, _, f = p.partition("@")
            m = MiniMindForCausalLM(
                MiniMindConfig(
                    vocab_size=len(tok), **json.load(open(f)).get("config", {})
                )
            )
            m.load_state_dict(load_weights(p))
            names.append(name)
            models.append(m.to(args.device).eval())
        state = torch.load(args.mix, map_location="cpu")
        mix = torch.nn.Linear(
            state["mix.weight"].size(1), state["mix.weight"].size(0)
        ).to(args.device)
        mix.load_state_dict({"weight": state["mix.weight"], "bias": state["mix.bias"]})
        for q in args.questions:
            text, shares = answer_mix(models, mix, tok, q, args.max_new, args.device)
            parts = ", ".join(f"{n} {100 * s:.0f} %" for n, s in zip(names, shares))
            print(
                f"\n### {q}\n[tokens écrits surtout par : {parts}]\n{text}", flush=True
            )
    else:
        for q in args.questions:
            print(
                f"\n### {q}\n{answer(model, tok, q, args.max_new, args.device)}",
                flush=True,
            )
