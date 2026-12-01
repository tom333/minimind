"""
Conversations qui apprennent au pivot à passer la main à l'expert exécution (fiche 39) : à une question sur ce que
renvoie un programme, l'assistant réécrit le programme dans le format des traces (« # exécution de … »), écrit la trace
et la valeur rendue, puis répond en une phrase. Dans l'assemblage, l'expert exécution reconnaît son format et écrit la
trace. Tout est généré par programme et exécuté pour de vrai : les réponses sont justes par construction.

Deux sortes de questions : une fonction décrite par une formule (« f(x) renvoie x * 2 + 1 »), réécrite en étapes ; un
programme donné dans la question (programmes de corpus/execution.py). Elles sont mêlées à autant de conversations
ordinaires (sélection du pivot), pour ne pas oublier le reste.

Usage : python -m corpus.appel_execution → dataset/code/sft_appel.jsonl et dataset/code/appel_test.jsonl
"""

import json
import random

from .execution import example, trace

OPS = [("+", 1, 9), ("-", 1, 9), ("*", 2, 4), ("//", 2, 4), ("%", 2, 6)]
NAMES = ["f", "g", "h", "calcul", "transforme"]
FORMULA = [
    "Que renvoie {call} si {name}(x) renvoie {expr} ?",
    "Calcule {call} avec {name}(x) = {expr}.",
    "Si {name}(x) = {expr}, combien vaut {call} ?",
    "Soit la fonction {name}(x) qui renvoie {expr}. Que vaut {call} ?",
]
GIVEN = [
    "Que renvoie l'appel {call} pour ce programme ?\n\n```python\n{source}```",
    "Exécute ce code de tête et donne la valeur de {call}.\n\n```python\n{source}```",
    "Quelle valeur renvoie {call} ?\n\n```python\n{source}```",
]


def formula_case(rng):
    """Une fonction décrite par une formule : (question, programme en étapes, appel, nom)."""
    name, expr, lines, last = rng.choice(NAMES), "x", [], None
    for _ in range(rng.randint(1, 3)):
        op, lo, hi = rng.choice(OPS)
        a = rng.randint(lo, hi)
        if op in ("*", "//", "%") and last in ("+", "-"):
            expr = f"({expr})"  # la formule garde l'ordre des étapes
        expr, last = f"{expr} {op} {a}", op
        lines.append(f"    y = {'x' if not lines else 'y'} {op} {a}")
    source = f"def {name}(x):\n" + "\n".join(lines) + "\n    return y\n"
    call = f"{name}({rng.randint(-5, 20)})"
    return (
        rng.choice(FORMULA).format(call=call, name=name, expr=expr),
        source,
        call,
        name,
    )


def conversation(rng):
    """Une conversation d'appel : (messages, valeur rendue, sorte de question), ou None si le programme échoue."""
    if rng.random() < 0.5:
        question, source, call, name = formula_case(rng)
        try:
            lines, value = trace(source, name, [int(call[len(name) + 1 : -1])], 40)
        except Exception:
            return None
        kind = "formule"
    else:
        ex = example(rng, rng.randint(2, 6), 40)
        if ex is None:
            return None
        text, _, prompt, value_repr = ex
        source, call = (
            prompt.split("\n# exécution de ")[0],
            prompt.split("\n# exécution de ")[1].strip(),
        )
        question = rng.choice(GIVEN).format(call=call, source=source)
        lines, value = text.split("# exécution de ")[1].split("\n")[1:-2], None
        kind = "programme"
    value = repr(value) if value is not None else value_repr
    answer = (
        f"{source}\n# exécution de {call}\n"
        + "\n".join(lines)
        + f"\n# retour : {value}\n\n{call} renvoie {value}."
    )
    return (
        [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ],
        value,
        kind,
    )


if __name__ == "__main__":
    rng, rng_test = random.Random("appel"), random.Random("appel-test")
    calls = []
    while len(calls) < 12_000:
        c = conversation(rng)
        if c:
            calls.append(json.dumps({"conversations": c[0]}, ensure_ascii=False))
    ordinary = [
        line.rstrip("\n")
        for line in open("dataset/code/sft_pivot.jsonl", encoding="utf-8")
    ]
    random.Random(1).shuffle(ordinary)
    train = calls + ordinary[:12_000]
    rng.shuffle(train)
    with open("dataset/code/sft_appel.jsonl", "w", encoding="utf-8") as f:
        f.write("\n".join(train) + "\n")
    test, kinds = [], {"formule": 0, "programme": 0}
    while min(kinds.values()) < 100:
        c = conversation(rng_test)
        if c and kinds[c[2]] < 100:
            kinds[c[2]] += 1
            test.append(
                json.dumps(
                    {"question": c[0][0]["content"], "value": c[1], "kind": c[2]},
                    ensure_ascii=False,
                )
            )
    with open("dataset/code/appel_test.jsonl", "w", encoding="utf-8") as f:
        f.write("\n".join(test) + "\n")
    print(
        f"entraînement : {len(calls)} conversations d'appel + 12 000 ordinaires ; test : {len(test)} questions {kinds}"
    )
