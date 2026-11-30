"""
Renforcement par récompense vérifiable (GRPO, Shao et al. 2024 ; DeepSeek-R1, 2025), sans enseignant ni modèle de
récompense : pour chaque programme de corpus/execution.py, le modèle écrit k traces (tirage au hasard) ; une trace qui
aboutit à la bonne valeur rendue vaut 1, les autres 0. Chaque trace est renforcée selon son écart à la moyenne de son
groupe (avantage = (r − moyenne) / écart type) ; un groupe tout juste ou tout faux n'apprend rien et est sauté. Une seule
mise à jour par tirage (on reste sur la politique courante : pas de rapport de probabilités à écrêter) et pas de pénalité
de divergence : le taux d'apprentissage est bas, et le banc (trainer/eval_execution.py) est suivi pendant l'entraînement.

Usage : cd trainer && python grpo.py poids.pth@fiche.json --out ../out/grpo/expert-exec-grpo [--max_hours 4]
"""

import argparse
import json
import os
import random
import re
import sys
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn.functional as F

RETURN = re.compile(r"# retour : (.*)")


@torch.no_grad()
def sample(model, prompt, k, max_new, temperature, device, eos=None):
    """k suites d'un même début (liste d'ids), tirées au hasard (température 0 : glouton), avec cache : le début est lu
    une fois, puis un token par pas. Toutes les suites ont la même longueur ; on s'arrête quand toutes ont écrit `eos`."""
    x = torch.tensor([prompt] * k, device=device)
    out, done = [], torch.zeros(k, dtype=torch.bool, device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled="cuda" in device):
        res = model(x, use_cache=True, logits_to_keep=1)
        for _ in range(max_new):
            logits = res.logits[:, -1].float()
            nxt = (
                (logits / temperature).softmax(-1).multinomial(1)
                if temperature > 0
                else logits.argmax(-1, keepdim=True)
            )
            out.append(nxt)
            if eos is not None:
                done |= nxt.squeeze(1) == eos
                if done.all():
                    break
            res = model(
                nxt,
                past_key_values=res.past_key_values,
                use_cache=True,
                logits_to_keep=1,
            )
    return torch.cat(out, 1).tolist()


def cut(ids, eos):
    """Une suite coupée après son premier `eos` (compris)."""
    return ids[: ids.index(eos) + 1] if eos in ids else ids


def value(tok, ids):
    """Valeur rendue écrite par le modèle (texte après « # retour : »), ou None."""
    found = RETURN.search(tok.decode(ids))
    return found.group(1).strip() if found else None


def advantages(rewards):
    """Avantages d'un groupe : (r − moyenne) / écart type ; None si tout le groupe a la même récompense."""
    r = torch.tensor(rewards, dtype=torch.float)
    return None if r.std() == 0 else ((r - r.mean()) / (r.std() + 1e-4)).tolist()


def policy_loss(model, sequences, starts, weights, device):
    """Somme sur les tokens écrits par le modèle de −avantage × log-probabilité (une suite par ligne) : à diviser par
    le nombre total de tokens écrits du lot (moyenne par token, comme DAPO)."""
    width = max(map(len, sequences))
    x = torch.zeros(len(sequences), width, dtype=torch.long, device=device)
    mask = torch.zeros(len(sequences), width - 1, device=device)
    for i, (seq, start) in enumerate(zip(sequences, starts)):
        x[i, : len(seq)] = torch.tensor(seq)
        mask[i, start - 1 : len(seq) - 1] = weights[
            i
        ]  # la position j prédit le token j + 1
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled="cuda" in device):
        logits = model(x).logits[:, :-1].float()
    logp = -F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="none"
    ).view_as(mask)
    return -(logp * mask).sum()


if __name__ == "__main__":
    from transformers import AutoTokenizer

    from corpus.execution import example
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    from trainer.eval_execution import score
    from trainer.eval_experts import load_weights

    parser = argparse.ArgumentParser()
    parser.add_argument("weights", help="poids.pth@fiche.json")
    parser.add_argument(
        "--out", required=True, help="préfixe des sorties : <out>.pth et <out>.log"
    )
    parser.add_argument(
        "--prompts", type=int, default=8, help="programmes par mise à jour"
    )
    parser.add_argument("--k", type=int, default=8, help="traces tirées par programme")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=3e-6)
    parser.add_argument(
        "--micro", type=int, default=8, help="suites par passe avant/arrière (mémoire)"
    )
    parser.add_argument(
        "--lengths",
        default="3,8",
        help="nombre d'instructions des programmes tirés (min,max)",
    )
    parser.add_argument("--max_steps", type=int, default=40, help="étapes d'exécution au plus des programmes tirés (l'entraînement en a vu 40)")
    parser.add_argument("--min_trace", type=int, default=0, help="ne garder que les programmes dont la trace a au moins N lignes (les plus durs)")
    parser.add_argument("--first_bench", type=int, default=1, help="0 : pas de banc avant la première mise à jour")
    parser.add_argument("--max_hours", type=float, default=4.0)
    parser.add_argument("--max_updates", type=int, default=0)
    parser.add_argument(
        "--eval_every",
        type=int,
        default=100,
        help="mises à jour entre deux passages du banc",
    )
    parser.add_argument("--eval_count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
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
    model.to(args.device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95)
    )
    rng, lo, hi = random.Random(f"grpo-{args.seed}"), *map(int, args.lengths.split(","))
    torch.manual_seed(args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    log = open(f"{args.out}.log", "a")

    def say(text):
        print(text, flush=True)
        log.write(text + "\n")
        log.flush()

    def bench(update):
        model.eval()
        results, _ = score(model, tok, args.eval_count, args.device)
        model.train()
        torch.cuda.empty_cache()  # le banc relit de longues suites sans cache : mémoire rendue avant l'entraînement
        cells = "  ".join(
            f"{lo_}-{hi_} {100 * g / max(n, 1):.0f} %"
            for (lo_, hi_), (g, _, n) in results.items()
        )
        say(
            f"banc après {update} mises à jour (glouton, {args.eval_count} par case) : {cells}"
        )

    say(
        f"départ : {path} ; {args.prompts} programmes × {args.k} traces par mise à jour, taux {args.lr}, température {args.temperature}"
    )
    if args.first_bench:
        bench(0)
    start, update, eos = time.time(), 0, tok.eos_token_id
    while (time.time() - start) / 3600 < args.max_hours and (
        not args.max_updates or update < args.max_updates
    ):
        model.eval()
        batch, rewards_all, kept = [], [], 0
        for _ in range(args.prompts):
            ex = None
            while ex is None or ex[1] < args.min_trace:
                ex = example(rng, rng.randint(lo, hi), args.max_steps)
            text, steps, prompt_text, truth = ex
            prompt = [tok.bos_token_id] + tok(
                prompt_text, add_special_tokens=False
            ).input_ids
            budget = (
                len(tok(text, add_special_tokens=False).input_ids) - len(prompt) + 24
            )
            outs = [
                cut(o, eos)
                for o in sample(
                    model, prompt, args.k, budget, args.temperature, args.device, eos
                )
            ]
            rewards = [float(value(tok, o) == truth) for o in outs]
            rewards_all += rewards
            adv = advantages(rewards)
            if adv is not None:
                kept += 1
                batch += [(prompt + o, len(prompt), a) for o, a in zip(outs, adv)]
        model.train()
        update += 1
        if batch:
            n_tokens = sum(len(s) - st for s, st, _ in batch)
            opt.zero_grad(set_to_none=True)
            for i in range(0, len(batch), args.micro):
                part = batch[i : i + args.micro]
                loss = (
                    policy_loss(
                        model,
                        [s for s, _, _ in part],
                        [st for _, st, _ in part],
                        [a for _, _, a in part],
                        args.device,
                    )
                    / n_tokens
                )
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if update % 10 == 0:
            say(
                f"mise à jour {update} : récompense moyenne {sum(rewards_all) / len(rewards_all):.3f}, groupes utiles {kept}/{args.prompts}, "
                f"{(time.time() - start) / 60:.0f} min"
            )
        if update % args.eval_every == 0:
            bench(update)
            torch.save(
                {k: v.half().cpu() for k, v in model.state_dict().items()},
                f"{args.out}.pth",
            )
    bench(update)
    torch.save(
        {k: v.half().cpu() for k, v in model.state_dict().items()}, f"{args.out}.pth"
    )
    say(f"fin : {update} mises à jour en {(time.time() - start) / 60:.0f} min")
