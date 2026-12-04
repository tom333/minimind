"""
Banc « écrire en voyant » sur HumanEval+ : le modèle écrit le corps de la fonction ligne à ligne ; après chaque ligne,
Python exécute la fonction telle qu'elle est écrite jusque-là sur le premier exemple de l'énoncé et inscrit ce que la
ligne a fait (corpus/voir.py:annotate, la fonction qui a noté le corpus d'entraînement). Le modèle écrit donc la ligne
suivante en voyant les valeurs. Rien ne vient des tests cachés : ils ne servent qu'à noter.

Trois façons d'écrire, pour séparer ce qui vient de l'entraînement, de l'exemple et des notes :
  nu       l'énoncé seul (protocole de trainer/eval_humaneval.py) ;
  exemple  l'énoncé et la ligne « # exemple : appel → valeur », puis une écriture d'un trait (un modèle entraîné sur
           les notes les écrit alors lui-même, de tête) ;
  voir     la même ligne d'exemple, puis les notes inscrites par Python après chaque ligne.
Un problème sans exemple utilisable dans son énoncé est écrit en mode nu. Note : pass@1, plus haut = mieux.

Usage : cd trainer && python eval_voir.py nom=poids.pth@fiche.json … --mode nu|exemple|voir [--device cuda] [--limit 0]
"""

import argparse
import ast
import json
import os
import re
import sys
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from corpus.voir import MACHINE, MARK
from trainer.bac_a_sable import run_outputs, run_programs
from trainer.eval_humaneval import DATA, STOPS, complete, cut
from trainer.verifier import examples

ROOT = os.path.join(os.path.dirname(__file__), "..")
LINE = re.compile(r"\n*([ \t]+\S[^\n]*?)(\s+# →|\n)")  # une ligne indentée, finie par la marque de note ou un saut de ligne


def first_example(prompt, entry):
    """Le premier exemple de l'énoncé dont les entrées et la valeur attendue sont écrites en dur : (entrées, valeur),
    ou None."""
    for check in examples(prompt, entry):
        test = ast.parse(check).body[0].test
        if not (isinstance(test, ast.Call) and getattr(test.func, "id", "") == "_eq"):
            continue
        call, want = test.args
        if isinstance(call, ast.Call) and getattr(call.func, "id", "") == entry and not call.keywords:
            try:
                return [ast.literal_eval(a) for a in call.args], ast.literal_eval(want)
            except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
                continue  # entrée calculée (appel imbriqué, variable) : exemple suivant
    return None


@torch.no_grad()
def next_line(model, tok, text, max_new, device):
    """La ligne que le modèle écrit après `text`, coupée avant sa note ; None si la fonction est finie (fin de document
    ou code sans indentation). Le saut de ligne qui précède est imposé : c'est Python qui clôt la note, pas le modèle."""
    ids = [tok.bos_token_id] + tok(text + "\n", add_special_tokens=False).input_ids
    res, out, new = model(torch.tensor([ids], device=device), use_cache=True), [], ""
    for _ in range(max_new):
        nxt = int(res.logits[0, -1].argmax())
        if nxt == tok.eos_token_id:
            break
        out.append(nxt)
        new = tok.decode(out)
        if new.lstrip("\n")[:1].strip():  # premier caractère de la ligne sans indentation : le corps est fini
            return None
        done = LINE.match(new)
        if done:
            return "\n" + done.group(1)
        res = model(torch.tensor([[nxt]], device=device), past_key_values=res.past_key_values, use_cache=True)
    return "\n" + new.strip("\n").rstrip() if new.strip() else None  # ligne inachevée (fin de document ou trop longue)


def write_seeing(model, tok, problems, samples, max_new, max_lines, device):
    """Écrit le corps de chaque problème ligne à ligne ; à chaque tour, les notes de toutes les lignes nouvelles sont
    calculées en un seul passage dans le bac à sable. Rend les textes complets et les notes inscrites."""
    texts = [p["prompt"].rstrip() + head for p, (head, _) in zip(problems, samples)]
    notes, written, active = [[] for _ in problems], [[] for _ in problems], list(range(len(problems)))
    for _ in range(max_lines):
        lines = {i: next_line(model, tok, texts[i], max_new, device) for i in active}
        # fini : plus de ligne, ou la même ligne pour la troisième fois de suite (le modèle tourne en rond)
        active = [i for i in active if lines[i] and written[i][-2:] != [lines[i]] * 2]
        if not active:
            break
        programs = [
            MACHINE
            + f"\nprint('\\n' + json.dumps(annotate({texts[i] + lines[i]!r}, {problems[i]['entry_point']!r}, {samples[i][1]!r})))\n"
            for i in active
        ]
        for i, note in zip(active, run_outputs(programs, timeout=10)):
            # None : le programme de notation lui-même a échoué (ou sa sortie est coupée) ; cas compté à part
            try:
                notes[i].append(json.loads(note) if note else None)
            except json.JSONDecodeError:
                notes[i].append(None)
            written[i].append(lines[i])
            texts[i] += lines[i] + MARK + (notes[i][-1] or "non atteinte")
    return texts, notes


if __name__ == "__main__":
    from transformers import AutoTokenizer

    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    from trainer.eval_experts import load_weights

    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", help="nom=poids.pth@fiche.json")
    parser.add_argument("--mode", default="voir", choices=["nu", "exemple", "voir"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max_new", type=int, default=384, help="tokens écrits d'un trait (modes nu et exemple)")
    parser.add_argument("--max_line", type=int, default=96, help="tokens par ligne (mode voir)")
    parser.add_argument("--max_lines", type=int, default=40, help="lignes par fonction (mode voir)")
    parser.add_argument("--limit", type=int, default=0, help="nombre de problèmes (0 = les 164)")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    problems = [json.loads(line) for line in open(DATA)]
    problems = problems[: args.limit] if args.limit else problems
    found = [first_example(p["prompt"], p["entry_point"]) for p in problems]
    # la ligne d'exemple, écrite comme dans le corpus d'entraînement (corpus/voir.py:text), et les entrées de l'appel
    samples = [
        (f"\n    # exemple : {p['entry_point']}({', '.join(map(repr, e[0]))}) → {e[1]!r}", e[0]) if e and args.mode != "nu" else None
        for p, e in zip(problems, found)
    ]
    for spec in args.models:
        name, path = spec.split("=", 1)
        path, _, fiche = path.partition("@")
        meta, start = json.load(open(fiche)), time.time()
        tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "dataset", meta["tokenizer"]))
        model = MiniMindForCausalLM(MiniMindConfig(vocab_size=len(tok), **meta.get("config", {})))
        model.load_state_dict(load_weights(path))
        model = model.to(args.device).eval()
        texts, notes = [None] * len(problems), [[] for _ in problems]
        seen = [i for i, s in enumerate(samples) if s]
        if args.mode == "voir":
            done = write_seeing(model, tok, [problems[i] for i in seen], [samples[i] for i in seen], args.max_line, args.max_lines, args.device)
            for i, text, lines in zip(seen, *done):
                texts[i], notes[i] = text, lines
        for i, p in enumerate(problems):
            if texts[i] is None:
                begin = p["prompt"].rstrip() + (samples[i][0] if samples[i] else "")
                texts[i] = begin + complete(model, tok, begin, args.max_new, args.device)
        passed = run_programs([t + "\n\n" + p["test"] + f"\ncheck({p['entry_point']})\n" for p, t in zip(problems, texts)])
        out = os.path.join(ROOT, "out", "evals", f"voir_{name}_{args.mode}{f'_{args.limit}' if args.limit else ''}.jsonl")
        with open(out, "w", encoding="utf-8") as f:
            for p, t, ok, lines, e in zip(problems, texts, passed, notes, found):
                row = {"task_id": p["task_id"], "completion": t[len(p["prompt"].rstrip()) :], "passed": ok, "example": bool(e), "notes": lines}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        with_example = [ok for ok, e in zip(passed, found) if e]
        without = [ok for ok, e in zip(passed, found) if not e]
        print(
            f"{name} ({args.mode}) : HumanEval+ pass@1 {100 * sum(passed) / len(passed):.1f} % ({sum(passed)}/{len(passed)}) ; "
            f"avec exemple {sum(with_example)}/{len(with_example)}, sans exemple {sum(without)}/{len(without)} ; "
            f"{(time.time() - start) / 60:.0f} min",
            flush=True,
        )
        if args.mode == "voir":  # ce que les notes ont montré : la fonction rend-elle la valeur de son exemple ?
            flat = [n for lines in notes for n in lines]
            right = sum(any(n == f"rend {e[1]!r}" for n in lines if n) for lines, e in zip(notes, found) if e)
            print(
                f"  {len(flat)} lignes notées : erreur {sum(bool(n) and n.startswith('erreur') for n in flat)}, non atteinte "
                f"{flat.count('non atteinte')}, notation échouée {flat.count(None)} ; fonctions qui rendent la valeur de l'exemple : "
                f"{right}/{len(seen)}",
                flush=True,
            )
        del model
