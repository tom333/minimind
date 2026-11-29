"""
Corpus de l'expert « exécution » : de petits programmes Python générés au hasard, suivis de leur exécution pas à pas
(chaque ligne exécutée et les variables qu'elle change), puis de la valeur rendue. Les traces viennent de l'exécution
réelle des programmes (sys.settrace) : elles sont toujours justes, en nombre illimité, et aucun modèle ne les écrit.
Seuls nos programmes générés sont exécutés, jamais du code lu ailleurs.

Le but : apprendre à simuler un programme ligne à ligne, c'est-à-dire un raisonnement en plusieurs étapes vérifiable
(boucles, conditions, calcul, listes, chaînes). Banc associé : trainer/eval_execution.py (valeur rendue exacte, par
nombre d'étapes ; programmes plus longs que ceux de l'entraînement).

Usage : python -m corpus.execution [--tokens 60000000] [--code_share 0.25]
        → dataset/code/execution.jsonl.{train,val}_rand2000.npy (+ .val_rand2000.langs.json)
          et dataset/code/execution/test.jsonl (programmes tenus à part, avec leur valeur rendue)
"""

import random
import sys

INTS = [
    "total",
    "count",
    "acc",
    "result",
    "value",
    "best",
    "step",
    "res",
    "score",
    "n",
    "k",
    "x",
    "y",
    "z",
    "m",
]
LISTS = ["nums", "values", "items", "data", "seq", "scores"]
STRS = ["word", "name", "text", "s", "label"]
FUNCS = [
    "f",
    "compute",
    "process",
    "solve",
    "transform",
    "calc",
    "run",
    "update",
    "check",
    "evaluate",
]
LETTERS = "abcdeilmnorstu"


class TooLong(Exception):
    """Programme dont l'exécution dépasse le nombre d'étapes permis."""


class Program:
    """Un programme en construction : lignes indentées et variables déjà définies, par type."""

    def __init__(self, rng):
        self.rng, self.lines = rng, []
        self.ints, self.lists, self.strs = [], [], []

    def pools(self):
        return list(self.ints), list(self.lists), list(self.strs)

    def restore(self, pools):
        self.ints, self.lists, self.strs = (list(p) for p in pools)

    def int_expr(self):
        r, ints = self.rng, self.ints
        a = r.choice(ints) if ints else str(r.randint(0, 9))
        b = r.choice(ints) if ints and r.random() < 0.5 else str(r.randint(1, 9))
        options = [
            f"{a} + {b}",
            f"{a} - {b}",
            f"{a} * {r.randint(2, 3)}",
            f"{a} // {r.randint(2, 4)}",
            f"{a} % {r.randint(2, 5)}",
            f"max({a}, {b})",
            f"min({a}, {b})",
            f"abs({a} - {b})",
        ]
        if self.lists:
            lst = r.choice(self.lists)
            options += [
                f"len({lst})",
                f"sum({lst})",
                f"{lst}[0]",
                f"{lst}[-1]",
                f"max({lst})",
            ]
        if self.strs:
            options += [f"len({r.choice(self.strs)})"]
        return r.choice(options)

    def new_name(self, pool, taken):
        free = [v for v in pool if v not in taken]
        return self.rng.choice(free) if free else self.rng.choice(pool)

    def assign_int(self, ind, update=False):
        r = self.rng
        if update and self.ints:
            v = r.choice(self.ints)
            op = r.choice(["+=", "-=", "+=", "*="])
            rhs = "2" if op == "*=" else self.int_expr()
            self.lines.append(f"{ind}{v} {op} {rhs}")
        else:
            v = self.new_name(INTS, self.ints + self.lists + self.strs)
            self.lines.append(f"{ind}{v} = {self.int_expr()}")
            if v not in self.ints:
                self.ints.append(v)

    def statement(self, ind, depth):
        r = self.rng
        kinds = ["assign", "assign", "update"]
        if depth < 2:
            kinds += (
                ["if", "for_range"]
                + (["for_list"] if self.lists else [])
                + (["while"] if self.ints else [])
            )
        if self.lists:
            kinds += ["list"]
        if self.strs:
            kinds += ["str"]
        kind = r.choice(kinds)
        if kind in ("assign", "update"):
            self.assign_int(ind, update=kind == "update")
        elif kind == "if":
            a = r.choice(self.ints) if self.ints else str(r.randint(0, 9))
            cond = r.choice(
                [
                    f"{a} > {r.randint(0, 9)}",
                    f"{a} % 2 == 0",
                    f"{a} < {self.int_expr()}",
                ]
            )
            self.lines.append(f"{ind}if {cond}:")
            pools = self.pools()  # une variable créée dans une branche n'existe pas si la branche n'est pas prise
            self.block(ind + "    ", depth + 1)
            self.restore(pools)
            if r.random() < 0.5:
                self.lines.append(f"{ind}else:")
                self.block(ind + "    ", depth + 1)
                self.restore(pools)
        elif kind == "for_range":
            i = self.new_name(["i", "j", "t"], self.ints)
            self.lines.append(f"{ind}for {i} in range({r.randint(2, 5)}):")
            self.ints.append(i)
            self.block(ind + "    ", depth + 1)
        elif kind == "for_list":
            e = self.new_name(["e", "v", "item"], self.ints)
            self.lines.append(f"{ind}for {e} in {r.choice(self.lists)}:")
            pools = self.pools()  # la liste peut être vide (filtrée) : rien de ce que la boucle crée n'est sûr après
            self.ints.append(e)
            self.block(ind + "    ", depth + 1)
            self.restore(pools)
        elif kind == "while":
            v = self.new_name(INTS, self.ints + self.lists + self.strs)
            self.lines.append(f"{ind}{v} = {r.randint(5, 40)}")
            self.ints.append(v)
            self.lines.append(f"{ind}while {v} > 0:")
            self.lines.append(f"{ind}    {v} = {v} // {r.randint(2, 3)}")
            self.block(ind + "    ", depth + 1, size=1)
        elif kind == "list":
            lst = r.choice(self.lists)
            new = self.new_name(LISTS, self.lists + self.ints + self.strs)
            option = r.choice(["comp", "sorted", "slice", "append", "filter"])
            if option == "append" and self.ints:
                self.lines.append(f"{ind}{lst}.append({r.choice(self.ints)})")
                return
            expr = {
                "comp": f"[e * {r.randint(2, 3)} for e in {lst}]",
                "sorted": f"sorted({lst})",
                "slice": f"{lst}[1:]",
                "filter": f"[e for e in {lst} if e > {r.randint(0, 5)}]",
                "append": f"{lst} + [{r.randint(0, 9)}]",
            }[option]
            self.lines.append(f"{ind}{new} = {expr}")
            if new not in self.lists:
                self.lists.append(new)
        else:  # chaîne
            s = r.choice(self.strs)
            new = self.new_name(STRS, self.strs + self.ints + self.lists)
            expr = r.choice(
                [
                    f"{s}.upper()",
                    f"{s}[::-1]",
                    f"{s} + {s}[0]",
                    f"{s}[1:]",
                    f"{s}.replace('{r.choice(LETTERS)}', '')",
                ]
            )
            self.lines.append(f"{ind}{new} = {expr}")
            if new not in self.strs:
                self.strs.append(new)

    def block(self, ind, depth, size=None):
        for _ in range(size or self.rng.randint(1, 2)):
            self.statement(ind, depth)


def make_program(rng, length):
    """(source, nom de la fonction, arguments) d'un programme de `length` instructions de premier niveau."""
    p = Program(rng)
    params, args = [], []
    for _ in range(rng.randint(1, 3)):
        kind = rng.choice(["int", "int", "list", "str"])
        if kind == "int":
            v = p.new_name(INTS, params)
            p.ints.append(v)
            args.append(rng.randint(-5, 20))
        elif kind == "list":
            v = p.new_name(LISTS, params)
            p.lists.append(v)
            args.append([rng.randint(0, 9) for _ in range(rng.randint(2, 5))])
        else:
            v = p.new_name(STRS, params)
            p.strs.append(v)
            args.append("".join(rng.choice(LETTERS) for _ in range(rng.randint(3, 6))))
        params.append(v)
    name = rng.choice(FUNCS)
    p.lines.append(f"def {name}({', '.join(params)}):")
    for _ in range(length):
        p.statement("    ", 0)
    pool = (
        p.ints[len([a for a in args if isinstance(a, int)]) :]
        or p.ints
        or p.lists
        or p.strs
    )
    p.lines.append(f"    return {rng.choice(pool)}")
    return "\n".join(p.lines) + "\n", name, args


def trace(source, name, args, max_steps):
    """Exécute le programme : (lignes de trace, valeur rendue). Chaque ligne de trace donne la ligne exécutée (numérotée
    depuis `def`) et les variables qu'elle a changées."""
    namespace = {}
    exec(compile(source, "<programme>", "exec"), namespace)
    code, out, state = (
        namespace[name].__code__,
        [],
        {"line": None, "locals": None, "steps": 0},
    )

    def changes(frame):
        now = {k: v for k, v in frame.f_locals.items()}
        before = state["locals"] or {}
        diff = [
            f"{k} = {v!r}" for k, v in now.items() if k not in before or before[k] != v
        ]
        state["locals"] = {
            k: (list(v) if isinstance(v, list) else v) for k, v in now.items()
        }
        return diff

    def tracer(frame, event, arg):
        if frame.f_code is not code:
            return None
        if event in ("line", "return"):
            diff = changes(frame)
            if state["line"] is not None and diff:
                out.append(
                    f"# ligne {state['line'] - code.co_firstlineno + 1} : {', '.join(diff)}"
                )
            state["line"] = frame.f_lineno
            state["steps"] += 1
            if state["steps"] > max_steps:
                raise TooLong
        return tracer

    call_args = [list(a) if isinstance(a, list) else a for a in args]
    state["locals"] = {}
    sys.settrace(tracer)
    try:
        value = namespace[name](*call_args)
    finally:
        sys.settrace(None)
    return out[1:] if out and out[0].startswith(
        "# ligne 1 :"
    ) else out, value  # la ligne `def` ne fait que lier les paramètres


def example(rng, length, max_steps):
    """Un exemple : (texte, nombre d'étapes, programme et appel, valeur rendue), ou None si le programme échoue,
    boucle trop longtemps ou rend une valeur trop grande."""
    source, name, args = make_program(rng, length)
    try:
        lines, value = trace(source, name, args, max_steps)
    except TooLong:
        return None
    except Exception:  # division par zéro, indice hors de la liste… : programme écarté
        return None
    if len(repr(value)) > 60:
        return None
    call = f"{name}({', '.join(repr(a) for a in args)})"
    text = (
        f"{source}\n# exécution de {call}\n"
        + "\n".join(lines)
        + f"\n# retour : {value!r}\n"
    )
    return text, len(lines), source + f"\n# exécution de {call}\n", repr(value)


if __name__ == "__main__":
    import argparse
    import json
    import os

    import numpy as np
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tokens",
        type=int,
        default=60_000_000,
        help="tokens de traces pour l'entraînement",
    )
    parser.add_argument(
        "--code_share",
        type=float,
        default=0.25,
        help="part de code ordinaire (mélange de la session 2 de l'expert code)",
    )
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained("dataset/code/tokenizer_fr65_16k_code")
    bos, eos = tok.bos_token_id, tok.eos_token_id

    def tokens(texts):
        ids = tok(texts, add_special_tokens=False).input_ids
        return [np.array([bos] + x + [eos], dtype=np.uint16) for x in ids]

    # entraînement : 2 à 6 instructions de premier niveau, 40 étapes au plus ; graine distincte du test
    rng, train, total, steps = random.Random("entrainement"), [], 0, []
    while total < args.tokens:
        batch = [
            e for e in (example(rng, rng.randint(2, 6), 40) for _ in range(5000)) if e
        ]
        arrays = tokens([e[0] for e in batch])
        train += arrays
        total += sum(map(len, arrays))
        steps += [e[1] for e in batch]
    # validation (même distribution) et test (programmes plus longs aussi : 6 à 9 instructions, 80 étapes au plus)
    rng_val, rng_test = random.Random("validation"), random.Random("test")
    val = [
        e
        for e in (example(rng_val, rng_val.randint(2, 6), 40) for _ in range(3000))
        if e
    ][:2000]
    test = [
        e
        for e in (example(rng_test, rng_test.randint(2, 9), 80) for _ in range(6000))
        if e
    ][:3000]
    code = np.load("dataset/code/session2.jsonl.train_rand2000.npy", mmap_mode="r")
    n_code = int(total * args.code_share / (1 - args.code_share))
    code = np.asarray(code[: np.flatnonzero(np.asarray(code[:n_code]) == bos)[-1]])
    out = "dataset/code/execution.jsonl"
    np.save(f"{out}.train_rand2000.npy", np.concatenate(train + [code]))
    np.save(f"{out}.val_rand2000.npy", np.concatenate(tokens([e[0] for e in val])))
    json.dump(["execution"] * len(val), open(f"{out}.val_rand2000.langs.json", "w"))
    os.makedirs("dataset/code/execution", exist_ok=True)
    with open("dataset/code/execution/test.jsonl", "w", encoding="utf-8") as f:
        for text, n, prompt, value in test:
            f.write(
                json.dumps(
                    {"text": text, "prompt": prompt, "value": value, "steps": n},
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(
        f"entraînement : {len(train)} programmes, {total / 1e6:.0f}M tokens (+ {len(code) / 1e6:.0f}M de code ordinaire) ; "
        f"étapes : médiane {int(np.median(steps))}, 90e centile {int(np.percentile(steps, 90))} ; validation {len(val)}, test {len(test)}"
    )
