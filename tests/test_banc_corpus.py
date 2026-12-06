"""Banc maison de corpus/banc_corpus.py sur des fonctions écrites à la main : choix des fonctions, énoncés aux deux
styles relus par trainer/verifier.py, tests cachés calculés par la fonction d'origine (exécutés ici, sans bac à sable :
notre propre code et des fonctions écrites à la main)."""

import ast
import random
import subprocess
import sys

from corpus.banc_corpus import MACHINE, arguments, parts, problem, source, statement, usable
from trainer.verifier import EQ, examples

CLIP = {
    "name": "clip",
    "head": 'def clip(x, lo):\n    """Clip x from below at lo when lo is positive, else keep x as it is."""',
    "body": ["    if x <= lo and lo > 0:", "        return max(lo, 0)", "    return x"],
    "samples": [{"call": "clip(1, 3)", "value": "3"}, {"call": "clip(5, 3)", "value": "5"}, {"call": "clip(-2, -1)", "value": "-2"}],
}
HALF = {
    "name": "half_root",
    "head": 'import math\n\n\ndef half_root(x):\n    """Return half of the square root of x.\n\n    x must not be negative, else the result is 0.0."""',
    "body": ["    if x < 0:", "        return 0.0", "    return math.sqrt(x) / 2"],
    "samples": [{"call": "half_root(16)", "value": "2.0"}, {"call": "half_root(4)", "value": "1.0"}, {"call": "half_root(-1)", "value": "0.0"}],
}


def machine():
    space = {}
    exec(MACHINE, space)
    return space


def found(f, seed=0):
    return machine()["tests"](source(f), f["name"], [arguments(s["call"]) for s in f["samples"]], seed)


def passes(program):
    return subprocess.run([sys.executable, "-I", "-c", program], capture_output=True).returncode == 0


def test_parts_keeps_documented_functions_only():
    assert parts(CLIP) == ("", "def clip(x, lo):", "Clip x from below at lo when lo is positive, else keep x as it is.")
    assert parts(HALF)[0] == "import math\n\n\n"
    assert parts({**CLIP, "head": "def clip(x, lo):"}) is None  # pas de docstring
    assert parts({**CLIP, "body": ["    return max(x, lo)"]}) is None  # une seule ligne de corps
    assert parts({**CLIP, "samples": CLIP["samples"][:2]}) is None  # moins de trois appels vérifiés
    assert parts({**CLIP, "body": ["    import random", "    return x + random.random()"]}) is None  # dépend du hasard


def test_statement_assert_style_is_read_back_by_the_verifier():
    prompt, style, shown = statement(CLIP)
    assert (style, shown) == ("assert", 1)
    assert prompt == 'def clip(x, lo):\n    """Clip x from below at lo when lo is positive, else keep x as it is.\n    assert clip(1, 3) == 3\n    """\n'
    assert examples(prompt, "clip") == ["assert clip(1, 3) == 3"]


def test_statement_doctest_style_for_floats():
    prompt, style, shown = statement(HALF)
    assert (style, shown) == ("doctest", 2)
    assert prompt.startswith('import math\n\n\ndef half_root(x):\n    """Return half of the square root of x.\n\n    x must not be negative')
    assert examples(prompt, "half_root") == ["assert _eq(half_root(16), 2.0)", "assert _eq(half_root(4), 1.0)"]
    ast.parse(prompt + "    pass\n")


def test_mutate_keeps_the_type():
    mutate, rng = machine()["mutate"], random.Random(0)
    for value in (3, 2.5, "abc", "", [1, 2, 3], [], (1, "a"), {"a": 1}, True):
        for _ in range(30):
            assert type(mutate(value, rng)) is type(value)


def test_hidden_tests_start_with_the_verified_calls_and_tell_right_from_wrong():
    got = found(CLIP)
    assert got[:3] == [["[1, 3]", "3"], ["[5, 3]", "5"], ["[-2, -1]", "-2"]]
    assert len(got) >= 8 and len(got) == len({args for args, _ in got})
    row = problem(CLIP, got, "corpus/0")
    assert usable(CLIP, got, row) and row["test"].count("assert _eq(clip(") == len(got)
    assert passes(row["prompt"] + row["canonical_solution"] + "\n\n" + row["test"])
    assert not passes(row["prompt"] + "    return max(x, lo)\n" + "\n\n" + row["test"])  # passe l'exemple, pas les tests cachés
    assert passes(row["prompt"] + "    return max(x, lo)\n" + EQ + "\n".join(examples(row["prompt"], "clip")) + "\n")


def test_unusable_when_the_function_does_not_give_its_verified_values():
    got = found(CLIP)
    stale = {**CLIP, "samples": [{"call": "clip(1, 3)", "value": "4"}] + CLIP["samples"][1:]}
    assert not usable(stale, got, problem(stale, got, "corpus/0"))
    assert not usable(CLIP, got[:5], problem(CLIP, got[:5], "corpus/0"))  # trop peu de tests
