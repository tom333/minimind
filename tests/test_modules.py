"""corpus/modules.py : choix de la fonction à retirer d'un module, énoncé, essais (sur notre propre module d'essai)."""

from corpus.banc_corpus import MACHINE
from corpus.modules import PROBE, pick, prompt
from trainer.verifier import examples

MODULE = '''"""Un petit module d'essai."""
import re

SUFFIX = "!"


def shout(text):
    """Met le texte en capitales."""
    word = text.strip()
    return word.upper()


def cheer(text):
    return shout(text) + SUFFIX


def unused(a, b):
    total = a + b
    return total * 2


if __name__ == "__main__":
    print(cheer("hello"))
'''


def test_pick_removes_the_called_function_and_the_main_block():
    f = pick(MODULE)
    assert f["name"] == "shout" and f["arity"] == 1 and f["documented"]
    assert [c[0] for c in f["callers"]] == ["cheer"]
    assert "def shout" not in f["context"] and "__main__" not in f["context"] and "def cheer" in f["context"]
    assert f["solution"] == "    word = text.strip()\n    return word.upper()\n"
    assert f["source"].rstrip().endswith("return word.upper()")


def test_pick_rejects_modules_with_unknown_imports_or_too_few_functions():
    assert pick(MODULE.replace("import re", "import requests")) is None
    assert pick('def a(x):\n    y = x\n    return y\n\n\ndef b(x):\n    return a(x)\n') is None


def test_prompt_shows_two_examples_readable_by_the_judge():
    f = pick(MODULE)
    shown = [["['abc']", "'ABC'"], ["[' x ']", "'X'"]]
    text = prompt(f, shown)
    assert text.startswith('"""Un petit module') and text.endswith('    """\n')
    assert len(examples(text, "shout")) == 2
    bare = prompt(f | {"doc": ""}, shown)
    assert '"""\n    >>> shout(\'abc\')' in bare and len(examples(bare, "shout")) == 2


def test_probe_finds_own_and_integration_tests():
    f = pick(MODULE)
    space = {}
    exec(MACHINE + PROBE, space)
    got = space["probe"](f["source"], f["name"], f["arity"], f["own"], f["seeds"], f["callers"], 0)
    assert len(got["mine"]) >= 8 and len({v for _, v in got["mine"]}) >= 3
    assert got["joint"] and all(call.startswith("cheer(") for call, _ in got["joint"])


def test_pick_reads_windows_line_endings():
    f = pick(MODULE.replace("\n", "\r\n"))
    assert f["name"] == "shout" and "\r" not in f["source"]


def test_docstring_mal_indente_sans_exemple():
    """Un fichier entier (banc « bogues ») peut contenir un docstring que doctest refuse (indentation incohérente) :
    pas d'exemple tiré de doctest, les autres formes restent lues (panne du 8 décembre)."""
    text = 'def f(x):\n    """\n    >>> f(1)\n  2\n    """\n    return x + 1\n\n\ndef g(y):\n    """\n    g(2) => 3\n    """\n'
    assert examples(text, "f") == []
    assert examples(text, "g") == ["assert _eq(g(2), 3)"]
