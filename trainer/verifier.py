"""
Le système vérifie son propre code, sans entraînement : l'expert code écrit plusieurs corps candidats (sa réponse
gloutonne, puis k tirages), chacun est exécuté dans le bac à sable sur les exemples que donne l'énoncé (lignes >>> de
la docstring ou « f(x) ==> y » pour HumanEval+, l'assert d'exemple pour MBPP+), et le système garde le premier qui les
passe ; la réponse gloutonne s'il n'y a pas d'exemple ou si aucun candidat ne les passe. Les tests cachés ne servent
qu'à noter : le choix du système, et chaque candidat (plafond : au moins un candidat juste).

Usage : cd trainer && python verifier.py humaneval|mbpp [--k 10] [--device cuda]
"""

import argparse
import ast
import builtins
import doctest
import json
import os
import re
import sys
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from trainer.bac_a_sable import run_programs
from trainer.eval_humaneval import STOPS, cut

ROOT = os.path.join(os.path.dirname(__file__), "..")
EQ = """
def _eq(a, b):
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and abs(a - b) <= 1e-6 * max(1.0, abs(b))
    return a == b or (isinstance(a, tuple) and list(a) == b)
"""


def examples(prompt, entry):
    """Vérifications tirées de l'énoncé (jamais des tests cachés) : instructions assert exécutables. Un exemple est gardé
    s'il est du Python valide qui n'appelle que la fonction et des fonctions de base, avec une sortie littérale."""
    allowed = {entry} | set(dir(builtins))
    uncomment = lambda text: re.sub(r"\s+#.*$", "", text.strip())

    def plain(code, mode):
        try:
            tree = ast.parse(code, mode=mode)
        except SyntaxError:
            return False
        return all(n.id in allowed for n in ast.walk(tree) if isinstance(n, ast.Name))

    pairs = []
    for e in doctest.DocTestParser().get_examples(prompt):
        want = "\n".join(
            line
            for line in e.want.split("\n")
            if '"""' not in line and "'''" not in line
        )
        pairs.append((uncomment(e.source), uncomment(want)))
    arrow = re.compile(
        rf"^\s*({re.escape(entry)}\(.*\))\s*(?:==>|=>|==|->|➞|should return|returns?)\s*(.+?)\s*$",
        re.M,
    )
    pairs += [
        (m.group(1), uncomment(m.group(2)).rstrip(".")) for m in arrow.finditer(prompt)
    ]
    # MBPP+ : l'assert d'exemple de la docstring (gardé s'il compile)
    checks = [uncomment(line) for line in re.findall(r"^\s+(assert .+)$", prompt, re.M)]
    checks = [c for c in checks if plain(c, "exec")]
    for src, want in pairs:
        try:
            ast.literal_eval(want)  # la sortie attendue doit être une valeur littérale
        except (ValueError, SyntaxError):
            continue
        if plain(src, "eval"):
            checks.append(f"assert _eq({src}, {want})")
    return checks


def sample(model, tok, prompt, k, max_new, device, temperature=0.8, top_p=0.95):
    """k complétions de code tirées en un seul lot, coupées aux marques d'arrêt."""
    ids = [tok.bos_token_id] + tok(prompt, add_special_tokens=False).input_ids
    stop = lambda text: any(s in text for s in STOPS)
    return [cut(t) for t in sample_ids(model, tok, ids, k, max_new, device, temperature, top_p, stop)]


@torch.no_grad()
def sample_ids(model, tok, ids, k, max_new, device, temperature=0.8, top_p=0.95, stop=None):
    """k suites de ids tirées en un seul lot (même contexte, cache partagé par ligne), jusqu'à EOS ou stop(texte)."""
    res = model(
        torch.tensor([ids] * k, device=device), use_cache=True, logits_to_keep=1
    )
    out, done = [[] for _ in range(k)], [False] * k
    for i in range(max_new):
        probs = (res.logits[:, -1].float() / temperature).softmax(-1)
        sorted_p, order = probs.sort(-1, descending=True)
        sorted_p[(sorted_p.cumsum(-1) - sorted_p) > top_p] = (
            0  # top-p : le plus petit ensemble de masse top_p
        )
        nxt = order.gather(-1, torch.multinomial(sorted_p, 1))
        for row, t in enumerate(nxt[:, 0].tolist()):
            if not done[row]:
                done[row] = t == tok.eos_token_id
                out[row] += [] if done[row] else [t]
        if stop and i % 8 == 7:
            done = [d or stop(tok.decode(o)) for d, o in zip(done, out)]
        if all(done):
            break
        res = model(
            nxt, past_key_values=res.past_key_values, use_cache=True, logits_to_keep=1
        )
    return [tok.decode(o) for o in out]


def run_chunks(programs, timeout, size=200):
    """Programmes exécutés dans le bac à sable par paquets (les tests de HumanEval+ peuvent être gros)."""
    return [
        ok
        for i in range(0, len(programs), size)
        for ok in run_programs(programs[i : i + size], timeout)
    ]


if __name__ == "__main__":
    from trainer.reecriture import load_expert, load_jsonl, practice

    parser = argparse.ArgumentParser()
    parser.add_argument("bench", choices=["humaneval", "mbpp"])
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--limit", type=int, default=0, help="nombre de problèmes (0 = tous)"
    )
    args = parser.parse_args()
    start = time.time()
    model, tok = load_expert(args.device)
    if (
        args.bench == "humaneval"
    ):  # réponses gloutonnes déjà écrites par le même expert, sur la même carte
        rows = [
            json.loads(line)
            for line in open(
                os.path.join(ROOT, "dataset", "bancs", "humanevalplus.jsonl")
            )
        ]
        greedy = {
            r["task_id"]: r["completion"]
            for r in load_jsonl(
                os.path.join(
                    ROOT, "out", "evals", "humanevalplus_reecriture-depart.jsonl"
                )
            )
        }
        probs = [
            {
                "id": r["task_id"],
                "prompt": r["prompt"].rstrip(),
                "head": "",
                "entry": r["entry_point"],
                "test": r["test"] + f"\ncheck({r['entry_point']})\n",
                "greedy": greedy[r["task_id"]],
            }
            for r in rows
        ]
    else:
        probs = []
        for half in "AB":
            base = load_jsonl(
                os.path.join(ROOT, "out", "reecriture", f"base_{half}.jsonl")
            )
            for it, b in zip(practice(half), base):
                probs.append(
                    {
                        "id": it["task_id"],
                        "prompt": it["prompt"].rstrip(),
                        "head": it["head"],
                        "entry": "",
                        "test": it["test"],
                        "greedy": b["completion"],
                    }
                )
    probs = probs[: args.limit] if args.limit else probs
    for n, p in enumerate(probs):
        torch.manual_seed(n)
        p["candidates"] = [p["greedy"]] + sample(
            model, tok, p["prompt"], args.k, 384, args.device
        )
        entry = p["entry"] or re.findall(r"^def (\w+)\(", p["prompt"], re.M)[-1]
        p["checks"] = examples(p["prompt"], entry)
    print(f"tirages faits en {(time.time() - start) / 60:.0f} min", flush=True)
    # 1. vérification par les exemples de l'énoncé
    jobs = [
        (i, j)
        for i, p in enumerate(probs)
        if p["checks"]
        for j in range(len(p["candidates"]))
    ]
    ok = run_chunks(
        [
            probs[i]["head"]
            + probs[i]["prompt"]
            + probs[i]["candidates"][j]
            + "\n"
            + EQ
            + "\n".join(probs[i]["checks"])
            + "\n"
            for i, j in jobs
        ],
        5,
    )
    for p in probs:
        p["examples_ok"] = [False] * len(p["candidates"])
    for (i, j), good in zip(jobs, ok):
        probs[i]["examples_ok"][j] = good
    # 2. notes par les tests cachés, pour chaque candidat
    jobs = [(i, j) for i, p in enumerate(probs) for j in range(len(p["candidates"]))]
    ok = run_chunks(
        [
            probs[i]["head"]
            + probs[i]["prompt"]
            + probs[i]["candidates"][j]
            + "\n\n"
            + probs[i]["test"]
            for i, j in jobs
        ],
        20,
    )
    for p in probs:
        p["passed"] = [False] * len(p["candidates"])
    for (i, j), good in zip(jobs, ok):
        probs[i]["passed"][j] = good
    for p in probs:
        p["choice"] = next((j for j, good in enumerate(p["examples_ok"]) if good), 0)
    n = len(probs)
    greedy_ok = sum(p["passed"][0] for p in probs)
    system_ok = sum(p["passed"][p["choice"]] for p in probs)
    ceiling = sum(any(p["passed"]) for p in probs)
    false_pos = sum(
        p["examples_ok"][p["choice"]] and not p["passed"][p["choice"]] for p in probs
    )
    print(
        f"{args.bench} : glouton {100 * greedy_ok / n:.1f} % ({greedy_ok}/{n}) ; système qui vérifie {100 * system_ok / n:.1f} % "
        f"({system_ok}/{n}) ; plafond (un candidat juste parmi {args.k + 1}) {100 * ceiling / n:.1f} % ({ceiling}/{n}) ; "
        f"problèmes avec exemples {sum(bool(p['checks']) for p in probs)} ; choix différent du glouton {sum(p['choice'] > 0 for p in probs)} ; "
        f"exemples passés mais tests cachés ratés {false_pos} ; en {(time.time() - start) / 60:.0f} min",
        flush=True,
    )
    with open(
        os.path.join(ROOT, "out", "evals", f"verifier_{args.bench}.jsonl"),
        "w",
        encoding="utf-8",
    ) as f:
        for p in probs:
            f.write(
                json.dumps(
                    {
                        k: p[k]
                        for k in (
                            "id",
                            "checks",
                            "candidates",
                            "examples_ok",
                            "passed",
                            "choice",
                        )
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
