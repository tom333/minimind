"""
Le système vérifie son propre code, sans entraînement : l'expert code écrit plusieurs corps candidats (sa réponse
gloutonne, puis k tirages), chacun est exécuté dans le bac à sable sur les exemples que donne l'énoncé (lignes >>> de
la docstring ou « f(x) ==> y » pour HumanEval+, l'assert d'exemple pour MBPP+), et le système garde le premier qui les
passe ; la réponse gloutonne s'il n'y a pas d'exemple ou si aucun candidat ne les passe. Les tests cachés ne servent
qu'à noter : le choix du système, et chaque candidat (plafond : au moins un candidat juste).

Avec --batch, les tirages sont écrits par lots (trainer/evolution.py:write : cache écrit sur place, une écriture finie
quitte le lot, arrêt aussi quand une ligne se répète quatre fois), et --passing_only ne note aux tests cachés que les
candidats qui passent les exemples de l'énoncé (tous, pour un problème sans exemple) : de quoi tirer 100 candidats par
problème. Chaque programme distinct n'est exécuté qu'une fois.

Usage : cd trainer && python verifier.py humaneval|mbpp [--k 10] [--device cuda]
        python verifier.py mbpp --k 100 --batch 96 --dtype bfloat16 --max_new 256 --workers 6 --passing_only --name verifier_mbpp_k100
        python verifier.py corpus --k 100 --batch 96 …   (banc maison de corpus/banc_corpus.py ; --batch obligatoire : la
                                                           réponse gloutonne y est écrite avec les tirages)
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
from concurrent.futures import ThreadPoolExecutor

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


def run_chunks(programs, timeout, size=200, workers=1):
    """Programmes exécutés dans le bac à sable par paquets (les tests de HumanEval+ peuvent être gros), `workers`
    conteneurs à la fois ; chaque programme distinct n'est exécuté qu'une fois."""
    unique = list(dict.fromkeys(programs))
    chunks = [unique[i : i + size] for i in range(0, len(unique), size)]
    with ThreadPoolExecutor(workers) as pool:
        parts = pool.map(lambda chunk: run_programs(chunk, timeout), chunks)
        results = dict(zip(unique, (ok for part in parts for ok in part)))
    return [results[p] for p in programs]


if __name__ == "__main__":
    from trainer.reecriture import load_expert, load_jsonl, practice

    parser = argparse.ArgumentParser()
    parser.add_argument("bench", choices=["humaneval", "mbpp", "corpus"])
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--limit", type=int, default=0, help="nombre de problèmes (0 = tous)"
    )
    parser.add_argument("--batch", type=int, default=0, help="tirages écrits par lots de cette taille (0 : un lot de k tirages par problème, comme à la fiche 45)")
    parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"], help="précision de l'écriture par lots sur la carte")
    parser.add_argument("--max_new", type=int, default=384, help="tokens écrits au plus par tirage")
    parser.add_argument("--workers", type=int, default=1, help="conteneurs du bac à sable lancés à la fois")
    parser.add_argument("--passing_only", action="store_true", help="tests cachés pour les seuls candidats qui passent les exemples de l'énoncé (tous, sans exemple)")
    parser.add_argument("--name", default="", help="nom du fichier de sortie (out/evals/<nom>.jsonl) et du run MLflow ; vide : verifier_<banc>, sans suivi")
    parser.add_argument("--mlflow_experiment", default="minimind-evolution", help="expérience MLflow du run --name (serveur MINIMIND_MLFLOW_URI) ; vide : pas de suivi")
    args = parser.parse_args()
    if args.bench == "corpus" and not args.batch:
        parser.error("corpus : --batch obligatoire")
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
    elif args.bench == "corpus":  # banc maison (corpus/banc_corpus.py) : réponse gloutonne écrite ici, avec les tirages
        probs = [
            {"id": r["task_id"], "prompt": r["prompt"].rstrip(), "head": "", "entry": r["entry_point"], "test": r["test"], "greedy": None}
            for r in map(json.loads, open(os.path.join(ROOT, "dataset", "bancs", "corpus.jsonl"), encoding="utf-8"))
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
    name = args.name or f"verifier_{args.bench}"
    out_path = os.path.join(ROOT, "out", "evals", f"{name}.jsonl")
    mlflow = None
    if args.name:  # pas d'artefact : chemin du fichier en tag
        from trainer.evolution import track, tracker
        from trainer.provenance import git_commit

        tags = {"git_commit": git_commit(), "fichiers": os.path.relpath(out_path, ROOT)}
        mlflow = tracker(args.mlflow_experiment, name, vars(args), tags)
    if args.batch:
        from trainer.evolution import write

        missing = [p for p in probs if p["greedy"] is None]
        for p, text in zip(missing, write(model, tok, [p["prompt"] for p in missing], args.max_new, args.device, args.batch, getattr(torch, args.dtype))):
            p["greedy"] = text
        torch.manual_seed(0)
        prompts = [p["prompt"] for p in probs for _ in range(args.k)]
        drawn = write(model, tok, prompts, args.max_new, args.device, args.batch, getattr(torch, args.dtype), 0.8)
    for n, p in enumerate(probs):
        if args.batch:
            p["candidates"] = [p["greedy"]] + drawn[n * args.k : (n + 1) * args.k]
        else:
            torch.manual_seed(n)
            p["candidates"] = [p["greedy"]] + sample(
                model, tok, p["prompt"], args.k, args.max_new, args.device
            )
        entry = p["entry"] or re.findall(r"^def (\w+)\(", p["prompt"], re.M)[-1]
        p["checks"] = examples(p["prompt"], entry)
    del model  # la carte est rendue avant les exécutions
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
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
        workers=args.workers,
    )
    for p in probs:
        p["examples_ok"] = [False] * len(p["candidates"])
    for (i, j), good in zip(jobs, ok):
        probs[i]["examples_ok"][j] = good
    # 2. notes par les tests cachés, pour chaque candidat
    jobs = [
        (i, j)
        for i, p in enumerate(probs)
        for j in range(len(p["candidates"]))
        if not (args.passing_only and p["checks"]) or p["examples_ok"][j]
    ]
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
        workers=args.workers,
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
    if mlflow:
        measures = {"problems": n, "greedy": greedy_ok, "system": system_ok, "ceiling": ceiling, "false_positives": false_pos}
        measures |= {"with_examples": sum(bool(p["checks"]) for p in probs), "minutes": (time.time() - start) / 60}
        track(mlflow, "log_metrics", measures)
        track(mlflow, "end_run")
    with open(out_path, "w", encoding="utf-8") as f:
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
