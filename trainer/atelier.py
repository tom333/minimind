"""
L'atelier : les modèles cadrés par un processus écrit d'avance, à la manière de CrewAI (des rôles, des tâches au
résultat attendu, des garde-fous, un enchaînement fixe), au lieu de laisser le pivot décider seul du routage.

- Analyste (pivot) : la demande en français → la spécification (étiquette, signature, docstring anglaise).
  Garde-fou : une fonction et sa docstring lisibles, sinon pas de réponse.
- Développeur (expert code) : sa réponse gloutonne et k tirages du corps. Garde-fous : le corps compile, se termine
  avant la limite et contient autre chose qu'un gabarit (commentaire, pass).
- Testeur (bac à sable) : l'analyste écrit des assert (sa suite gloutonne et des tirages) ; on n'en garde que les
  appels, jusqu'à 5 entrées distinctes, leurs valeurs attendues étant souvent fausses ; chaque candidat est exécuté sur
  ces entrées et les candidats sont groupés par comportement (leurs sorties sur toutes les entrées).
- Relecteur (pivot) : pour les groupes les plus nombreux, on lui montre la demande et ce que fait le candidat
  (« f(x) renvoie y ») ; on lit sa probabilité de répondre « Oui » plutôt que « Non ».
- Rédacteur (pivot) : la phrase finale (non notée).

Choix comparés sur les mêmes candidats, notés sur les cas cachés des demandes en français (corpus/appel_code.py) :
le glouton (la bascule seule, fiche 43), le comportement majoritaire sur le premier appel (première version de
l'atelier), sur toutes les entrées, avec les valeurs attendues de l'analyste, le relecteur seul, et le majoritaire
pondéré par le relecteur ; plafond : au moins un candidat juste.

Usage : cd trainer && python atelier.py [--k 10] [--device cuda] [--limit 0]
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
from trainer.verifier import sample, sample_ids

ROOT = os.path.join(os.path.dirname(__file__), "..")
BODY_MAX = 256
YES, NO = (
    (14214, 11853),
    (11700, 7485, 9023),
)  # « Oui », « ␣Oui » ; « Non », « ␣Non », « non »
HELPER = """
def _try(f):
    try:
        return repr(f())
    except Exception as e:
        return "ERR:" + type(e).__name__
"""


def chat_ids(tok, text):
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
    )
    return tok(prompt, add_special_tokens=False).input_ids


def specify(pivot, tok, question, device):
    """Analyste : le texte de la réponse jusqu'à la fin de la docstring, et la spécification seule (étiquette comprise)."""
    ids = chat_ids(tok, question)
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


def example_calls(tails, name, limit=5):
    """Testeur : les appels distincts de la fonction dans les assert de l'analyste, avec la valeur attendue quand elle
    est littérale (sinon None)."""
    found = collections.OrderedDict()
    for tail in tails:
        for line in tail.split("\n"):
            line = line.strip()
            if not line.startswith("assert "):
                continue
            try:
                test = ast.parse(line).body[0].test
            except (SyntaxError, IndexError, AttributeError):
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
            src = ast.unparse(calls[0])
            if found.get(src) is None:
                found[src] = expected
    return list(found.items())[:limit]


def behaviours(outputs, ok):
    """Groupes de candidats valides de même comportement (sorties sur toutes les entrées), hors erreurs partout."""
    groups = collections.OrderedDict()
    for j, (out, good) in enumerate(zip(outputs, ok)):
        if good and out is not None and not all(o.startswith("ERR:") for o in out):
            groups.setdefault(tuple(out), []).append(j)
    return groups


def majority(groups):
    """Le groupe le plus nombreux ; à égalité, celui du glouton, puis le premier."""
    top = max(len(g) for g in groups.values())
    best = [g for g in groups.values() if len(g) == top]
    return next((g for g in best if 0 in g), best[0])


@torch.no_grad()
def review(pivot, tok, question, call, output, device):
    """Relecteur : probabilité que le pivot réponde « Oui » plutôt que « Non » à « ce résultat est-il le bon ? »."""
    text = (
        f"Demande : {question}\nAvec la fonction proposée, {call} renvoie {output}.\n"
        "Ce résultat est-il celui que la demande attend ? Réponds par oui ou par non."
    )
    probs = (
        pivot(torch.tensor([chat_ids(tok, text)], device=device), logits_to_keep=1)
        .logits[0, -1]
        .float()
        .softmax(-1)
    )
    yes, no = probs[list(YES)].sum().item(), probs[list(NO)].sum().item()
    return yes / (yes + no + 1e-9)


if __name__ == "__main__":
    from trainer.reecriture import load_expert

    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--limit", type=int, default=0, help="nombre de demandes (0 = toutes)"
    )
    parser.add_argument(
        "--pivot",
        default=os.path.join(ROOT, "out", "assemblage", "pivot-code_1024.pth"),
    )
    args = parser.parse_args()
    start = time.time()
    expert, tok = load_expert(args.device)
    pivot, _ = load_expert(args.device, args.pivot)
    with open(
        os.path.join(ROOT, "dataset", "code", "appel_code_test.jsonl"), encoding="utf-8"
    ) as f:
        items = [json.loads(line) for line in f]
    items = items[: args.limit] if args.limit else items
    rows = []
    for n, it in enumerate(items):
        row = {
            "question": it["question"],
            "split": it["split"],
            "cases": it["cases"],
            "calls": [],
            "functions": [None],
            "ok": [False],
            "programs": [],
        }
        rows.append(row)
        got = specify(pivot, tok, it["question"], args.device)
        if (
            got is None
        ):  # garde-fou de l'analyste : pas de spécification, pas de réponse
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
        context = (
            ids + tok(text + body0.rstrip() + "\n", add_special_tokens=False).input_ids
        )
        tails = [tok.decode(greedy(pivot, tok, context, 80, args.device, 1.2))]
        tails += sample_ids(pivot, tok, context, 6, 80, args.device)
        name = spec.split("def ", 1)[1].split("(", 1)[0]
        calls = example_calls(tails, name)
        row.update(
            spec=spec,
            calls=calls,
            functions=[first_function(spec + b) for b in bodies],
            ok=[valid(spec, b, tok) for b in bodies],
        )
        if calls:
            probe = (
                "print(repr(["
                + ", ".join(f"_try(lambda: {c})" for c, _ in calls)
                + "]))\n"
            )
            row["programs"] = [spec + b + "\n" + HELPER + probe for b in bodies]
    print(
        f"spécifications, candidats et appels d'exemple faits en {(time.time() - start) / 60:.0f} min",
        flush=True,
    )
    # testeur : comportement de chaque candidat sur les entrées d'exemple
    jobs = [(i, j) for i, r in enumerate(rows) for j in range(len(r["programs"]))]
    outs = run_outputs([rows[i]["programs"][j] for i, j in jobs]) if jobs else []
    for r in rows:
        r["outputs"] = [None] * len(r["functions"])
    for (i, j), o in zip(jobs, outs):
        try:
            rows[i]["outputs"][j] = ast.literal_eval(o) if o else None
        except (ValueError, SyntaxError):
            rows[i]["outputs"][j] = None
    # notes : cas cachés, pour chaque candidat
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
    # choix
    scores = collections.defaultdict(collections.Counter)
    good_scores, bad_scores = [], []
    for r in rows:
        groups = behaviours(r["outputs"], r["ok"])
        picks = {"glouton (bascule seule)": 0}
        if groups:
            first = (
                collections.OrderedDict()
            )  # première version : le comportement sur le premier appel seulement
            for out, members in groups.items():
                first.setdefault(out[0], []).extend(members)
            picks["majoritaire, premier appel (version 1)"] = majority(first)[0]
            picks["majoritaire, toutes les entrées"] = majority(groups)[0]
            expected = [e for _, e in r["calls"]]
            hits = {
                out: sum(o == e for o, e in zip(out, expected) if e is not None)
                for out in groups
            }
            best_hits = max(hits.values())
            agree = collections.OrderedDict(
                (o, g) for o, g in groups.items() if hits[o] == best_hits
            )
            picks["majoritaire + valeurs de l'analyste"] = majority(
                agree if best_hits else groups
            )[0]
            ranked = sorted(groups.items(), key=lambda kv: -len(kv[1]))[:4]
            rev = {}
            for out, members in ranked:
                seen = [
                    (c, o)
                    for (c, _), o in zip(r["calls"], out)
                    if not o.startswith("ERR:")
                ][:3]
                rev[out] = sum(
                    review(pivot, tok, r["question"], c, o, args.device)
                    for c, o in seen
                ) / max(len(seen), 1)
                (good_scores if r["passed"][members[0]] else bad_scores).append(
                    rev[out]
                )
            picks["relecteur"] = groups[
                max(rev, key=lambda o: (rev[o], len(groups[o])))
            ][0]
            picks["majoritaire × relecteur"] = groups[
                max(rev, key=lambda o: len(groups[o]) * rev[o])
            ][0]
        else:
            for label in (
                "majoritaire, premier appel (version 1)",
                "majoritaire, toutes les entrées",
                "majoritaire + valeurs de l'analyste",
                "relecteur",
                "majoritaire × relecteur",
            ):
                picks[label] = 0
        r["picks"] = picks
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
    mean = lambda xs: sum(xs) / max(len(xs), 1)  # noqa: E731
    print(
        f"appels d'exemple : au moins un pour {sum(bool(r['calls']) for r in rows)}/{len(rows)} demandes, "
        f"{mean([len(r['calls']) for r in rows if r['calls']]):.1f} en moyenne ; relecteur, probabilité de « Oui » : "
        f"groupes justes {mean(good_scores):.2f} ({len(good_scores)}), groupes faux {mean(bad_scores):.2f} ({len(bad_scores)}) ; "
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
