"""
L'atelier : les modèles cadrés par un processus écrit d'avance, à la manière de CrewAI (des rôles, des tâches au
résultat attendu, des garde-fous, un enchaînement fixe), au lieu de laisser le pivot décider seul du routage.

- Analyste (pivot) : la demande en français → la spécification (étiquette, signature, docstring anglaise).
  Garde-fou : une fonction et sa docstring lisibles, sinon pas de réponse.
- Développeur (expert code) : sa réponse gloutonne et k tirages du corps. Garde-fous : le corps compile, se termine
  avant la limite et contient autre chose qu'un gabarit (commentaire, pass).
- Testeur (bac à sable) : l'analyste écrit un assert ; on n'en garde que l'appel (les entrées), sa valeur attendue
  étant souvent fausse ; chaque candidat est exécuté sur cet appel, et l'on garde le comportement le plus partagé.
- Rédacteur (pivot) : la phrase finale (non notée).

Notes sur les cas cachés des demandes en français (corpus/appel_code.py), pour trois choix sur les mêmes candidats :
le glouton (la bascule seule, fiche 43), le comportement majoritaire, et le majoritaire départagé par la valeur
attendue de l'analyste quand elle coïncide avec un groupe ; plafond : au moins un candidat juste.

Usage : cd trainer && python atelier.py [--k 10] [--device cuda]
"""

import argparse
import ast
import collections
import json
import os
import sys
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from trainer.bac_a_sable import run, run_outputs
from trainer.discuter import DOCSTRING_END, greedy
from trainer.eval_appel_code import first_function
from trainer.eval_humaneval import STOPS, cut
from trainer.verifier import sample

ROOT = os.path.join(os.path.dirname(__file__), "..")
BODY_MAX = 256


def specify(pivot, tok, question, device):
    """Analyste : le texte de la réponse jusqu'à la fin de la docstring, et la spécification seule (étiquette comprise)."""
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = tok(prompt, add_special_tokens=False).input_ids
    text = tok.decode(
        greedy(pivot, tok, ids, 220, device, 1.2, stop=DOCSTRING_END.search)
    )
    found = DOCSTRING_END.search(text)
    if not found:
        return None
    text = text[: found.end()]
    tag = text.rfind("# pratiques", 0, found.start())
    return ids, text, text[tag if tag >= 0 else found.start() :]


def valid(spec, body, tok):
    """Garde-fous du développeur : le code compile, la fonction contient une vraie instruction, le corps se termine."""
    if len(tok(body, add_special_tokens=False).input_ids) >= BODY_MAX - 12:
        return False
    try:
        fn = next(
            n for n in ast.parse(spec + body).body if isinstance(n, ast.FunctionDef)
        )
    except (SyntaxError, StopIteration):
        return False
    stmts = [
        s
        for s in fn.body
        if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))
    ]
    return any(not isinstance(s, ast.Pass) for s in stmts)


def example_call(tail, name):
    """Testeur : l'appel de la fonction dans le premier assert de l'analyste, et sa valeur attendue si elle est littérale."""
    for line in tail.split("\n"):
        line = line.strip()
        if not line.startswith("assert "):
            continue
        try:
            test = ast.parse(line).body[0].test
        except SyntaxError:
            continue
        calls = [
            n
            for n in ast.walk(test)
            if isinstance(n, ast.Call) and getattr(n.func, "id", None) == name
        ]
        if not calls:
            continue
        expected = None
        if (
            isinstance(test, ast.Compare)
            and len(test.comparators) == 1
            and test.left is calls[0]
        ):
            try:
                expected = repr(ast.literal_eval(test.comparators[0]))
            except ValueError:
                expected = None
        return ast.unparse(calls[0]), expected
    return None, None


def choose(outputs, ok, expected=None):
    """Le comportement le plus partagé par les candidats valides (à égalité : celui du glouton, puis le premier) ;
    avec expected, le groupe dont la sortie est la valeur attendue de l'analyste, s'il existe."""
    groups = collections.OrderedDict()
    for j, (out, good) in enumerate(zip(outputs, ok)):
        if good and out is not None:
            groups.setdefault(out, []).append(j)
    if not groups:
        return 0
    if expected is not None and expected in groups:
        return groups[expected][0]
    top = max(len(g) for g in groups.values())
    best = [g for g in groups.values() if len(g) == top]
    return next((g[0] for g in best if 0 in g), best[0][0])


if __name__ == "__main__":
    from trainer.reecriture import load_expert

    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0, help="nombre de demandes (0 = toutes)")
    parser.add_argument(
        "--pivot",
        default=os.path.join(ROOT, "out", "assemblage", "pivot-code_1024.pth"),
    )
    args = parser.parse_args()
    start = time.time()
    expert, tok = load_expert(args.device)
    pivot, _ = load_expert(args.device, args.pivot)
    items = [
        json.loads(line)
        for line in open(
            os.path.join(ROOT, "dataset", "code", "appel_code_test.jsonl"),
            encoding="utf-8",
        )
    ]
    items = items[: args.limit] if args.limit else items
    rows = []
    for n, it in enumerate(items):
        got = specify(pivot, tok, it["question"], args.device)
        if (
            got is None
        ):  # garde-fou de l'analyste : pas de spécification, pas de réponse
            rows.append(
                {
                    "split": it["split"],
                    "cases": it["cases"],
                    "functions": [None],
                    "outputs": [None],
                    "ok": [False],
                    "expected": None,
                }
            )
            continue
        ids, text, spec = got
        spec_ids = [tok.bos_token_id] + tok(spec, add_special_tokens=False).input_ids
        body0 = cut(
            tok.decode(
                greedy(
                    expert,
                    tok,
                    spec_ids,
                    BODY_MAX,
                    args.device,
                    stop=lambda t: any(s in t for s in STOPS),
                )
            )
        )
        torch.manual_seed(n)
        bodies = [body0] + sample(expert, tok, spec, args.k, BODY_MAX, args.device)
        tail = tok.decode(
            greedy(
                pivot,
                tok,
                ids
                + tok(text + body0.rstrip() + "\n", add_special_tokens=False).input_ids,
                80,
                args.device,
                1.2,
            )
        )
        name = spec.split("def ", 1)[1].split("(", 1)[0]
        call, expected = example_call(tail, name)
        rows.append(
            {
                "split": it["split"],
                "cases": it["cases"],
                "spec": spec,
                "call": call,
                "expected": expected,
                "functions": [first_function(spec + b) for b in bodies],
                "ok": [valid(spec, b, tok) for b in bodies],
                "programs": [spec + b + f"\nprint(repr({call}))\n" for b in bodies]
                if call
                else [],
            }
        )
    print(
        f"spécifications et candidats faits en {(time.time() - start) / 60:.0f} min",
        flush=True,
    )
    jobs = [
        (i, j) for i, r in enumerate(rows) for j in range(len(r.get("programs", [])))
    ]
    outs = run_outputs([rows[i]["programs"][j] for i, j in jobs]) if jobs else []
    for r in rows:
        r.setdefault("outputs", [None] * len(r["functions"]))
        if r.get("programs"):
            r["outputs"] = [None] * len(r["programs"])
    for (i, j), o in zip(jobs, outs):
        rows[i]["outputs"][j] = o
    jobs = [
        (i, j) for i, r in enumerate(rows) for j, f in enumerate(r["functions"]) if f
    ]
    passed = run(
        [{"code": rows[i]["functions"][j], "cases": rows[i]["cases"]} for i, j in jobs]
    )
    for r in rows:
        r["passed"] = [False] * len(r["functions"])
    for (i, j), good in zip(jobs, passed):
        rows[i]["passed"][j] = good
    scores = collections.defaultdict(lambda: collections.Counter())
    for r in rows:
        picks = {
            "glouton (bascule seule)": 0,
            "majoritaire": choose(r["outputs"], r["ok"]),
            "majoritaire + valeur de l'analyste": choose(
                r["outputs"], r["ok"], r["expected"]
            ),
        }
        for label, j in picks.items():
            scores[label][r["split"]] += r["passed"][j]
        scores["plafond (un candidat juste)"][r["split"]] += any(r["passed"])
    totals = collections.Counter(r["split"] for r in rows)
    for label, c in scores.items():
        print(
            f"{label} : "
            + " ; ".join(
                f"familles {s} {100 * c[s] / totals[s]:.0f} % ({c[s]}/{totals[s]})"
                for s in totals
            ),
            flush=True,
        )
    print(
        f"appel d'exemple trouvé : {sum(bool(r.get('call')) for r in rows)}/{len(rows)} ; valeur attendue lisible : "
        f"{sum(r['expected'] is not None for r in rows)} ; candidats valides : {sum(sum(r['ok']) for r in rows)}/{sum(len(r['ok']) for r in rows)} ; "
        f"en {(time.time() - start) / 60:.0f} min",
        flush=True,
    )
    with open(
        os.path.join(ROOT, "out", "evals", "atelier.jsonl"), "w", encoding="utf-8"
    ) as f:
        for r in rows:
            f.write(
                json.dumps(
                    {k: v for k, v in r.items() if k != "programs"}, ensure_ascii=False
                )
                + "\n"
            )
