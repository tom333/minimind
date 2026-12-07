"""corpus/bogues.py et corpus/lire_loin.py : bogues injectés dans un fichier complet, rapport d'échec, noms à lire loin."""

import random

from corpus.bogues import buggy_versions, report
from corpus.lire_loin import names, spans
from corpus.modules import pick
from tests.test_modules import MODULE


def test_buggy_versions_change_one_token_of_the_function_in_place():
    f = pick(MODULE.replace("return word.upper()", "return word.upper() * (len(word) > 0)"))
    texts = buggy_versions(f, random.Random(0))
    assert texts
    for text in texts:
        assert text != f["text"] and "__main__" not in text
        changed = [(a, b) for a, b in zip(f["text"].split("\n"), text.split("\n")) if a != b]
        assert len(changed) == 1 and "len(word)" in changed[0][0]  # une ligne du corps de shout, à sa place
        compile(text, "<bogue>", "exec")


def test_pick_gives_the_whole_file_and_the_original_function():
    f = pick(MODULE)
    assert f["original"] in f["text"] and f["text"].index("def shout") < f["text"].index("def cheer")
    assert f["head"] == 'def shout(text):\n    """Met le texte en capitales."""'
    assert f["head"] + "\n" + f["solution"].rstrip("\n") == f["original"]
    bare = pick("def double(x):\n    # deux fois\n    y = x * 2\n    return y\n\n\ndef quad(x):\n    return double(double(x))\n\n\ndef one(a):\n    return a + 1\n")
    assert bare["name"] == "double" and bare["head"] == "def double(x):\n    # deux fois"
    assert bare["head"] + "\n" + bare["solution"].rstrip("\n") == bare["original"]


def test_report_says_what_the_failing_call_gave():
    assert report("f(1)", "2", {"ok": False, "got": "3"}) == "f(1) returns 3 instead of 2"
    assert report("f(1)", "2", {"ok": False, "error": "KeyError"}) == "f(1) raises KeyError instead of returning 2"
    assert report("f(1)", "2", {"ok": False, "got": "x" * 100}) == f"f(1) returns {'x' * 80}... instead of 2"


def test_far_names_are_those_only_seen_above_the_window():
    text = "far_name = 1\nnear_name = 2\nfar_name + near_name\n"
    assert [n for _, _, n in names(text)] == ["far_name", "near_name", "far_name", "near_name"]
    # un token par caractère : extrait de 3 300 tokens, fenêtre des 2 048 derniers, noms notés dans les 1 024 derniers
    top = "far_name = 1\nboth_name = 2\nsaid_name = 3\n"
    window = "both_name = 4\n# said_name\nnear_name = 5\n"
    last = "far_name + both_name + said_name + near_name\n"
    text = top + "\n" * (3300 - 2048 - len(top)) + window + "\n" * (2048 - len(window) - len(last)) + last
    offsets = [(i, i + 1) for i in range(len(text))]
    found, vocab = spans(text, offsets, len(text))
    assert [s[2] for s in found] == ["far_name"]  # both_name : dans la fenêtre ; said_name : dans un commentaire
    assert vocab == {"far_name", "both_name", "said_name", "near_name"}
