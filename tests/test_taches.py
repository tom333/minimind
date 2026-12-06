"""Tâches de corpus/taches.py sur une fonction écrite à la main : bogues injectés (un token, mise en forme gardée),
énoncés d'écrire, compléter, prédire et corriger, et les programmes qui notent (exécutés ici, sans bac à sable : notre
propre code et des fonctions écrites à la main)."""

import json
import random
import subprocess
import sys

from corpus.taches import PROBE, changes, fix, inject, tasks
from trainer.evolution import CHECK, statement
from trainer.verifier import EQ

CLIP = {
    "name": "clip",
    "head": 'def clip(x, lo):\n    """Clip x from below at lo when lo is positive, else keep x."""',
    "body": ["    if x <= lo and lo > 0:", "        return max(lo, 0)", "    y = x - 1 + 1", "    return y"],
    "samples": [{"call": "clip(1, 3)", "value": "3"}, {"call": "clip(5, 3)", "value": "5"}, {"call": "clip(-2, -1)", "value": "-2"}, {"call": "clip(0, 0)", "value": "0"}],
}
TESTS = f"\nTESTS = {[(s['call'], s['value']) for s in CLIP['samples']]!r}\n"


def run(program):
    """Dernière ligne affichée par le programme, lue en JSON."""
    out = subprocess.run([sys.executable, "-I", "-c", program], capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def probe(body):
    """Ce que donnent les quatre appels connus sur ce corps (le programme lancé au bac à sable pour un bogue)."""
    return run(CLIP["head"] + "\n" + "\n".join(body) + "\n\n" + EQ + TESTS + PROBE)


def test_bogue_un_token_mise_en_forme_gardee():
    found = changes(CLIP["body"])
    assert [(old, new) for _, _, old, new in found] == [
        ("<=", "<"), ("and", "or"), (">", ">="), ("0", "1"), ("0", "-1"),  # if x <= lo and lo > 0:
        ("max", "min"), ("0", "1"), ("0", "-1"),  # return max(lo, 0)
        ("-", "+"), ("1", "2"), ("1", "0"), ("+", "-"), ("1", "2"), ("1", "0"),  # y = x - 1 + 1
    ]  # fmt: skip
    for row, col, old, new in found:
        buggy = inject(CLIP["body"], (row, col, old, new))
        assert [i for i, (a, b) in enumerate(zip(CLIP["body"], buggy)) if a != b] == [row]  # une seule ligne change…
        assert buggy[row] == CLIP["body"][row][:col] + new + CLIP["body"][row][col + len(old) :]  # …d'un seul token
        compile(CLIP["head"] + "\n" + "\n".join(buggy), "<test>", "exec")
    assert changes(["    return 'a + b' + x"]) == [(0, 19, "+", "-")]  # jamais dans une chaîne
    assert changes(['    return f"{x}+{y}"']) == []  # ni dans le texte d'une f-chaîne (un token à part depuis Python 3.12)


def test_enonces_ecrire_completer_predire():
    made = {p["task"]: p for p in tasks(CLIP, random.Random(0))}
    assert set(made) == {"ecrire", "completer", "predire"}  # docstring de 8 mots au moins, corps de 4 lignes
    write, complete, predict = made["ecrire"], made["completer"], made["predire"]
    body = "\n" + "\n".join(CLIP["body"]) + "\n"
    assert write["prompt"] == statement(CLIP, 1) and write["prompt"].count(">>>") == 1  # un seul exemple montré
    assert write["solution"] == write["body"] == complete["body"] == body and len(write["tests"]) == 4  # tous les appels notent
    # compléter : la première moitié du corps est donnée, la suite est la réponse
    assert complete["prompt"] == write["prompt"] + "\n    if x <= lo and lo > 0:\n        return max(lo, 0)"
    assert complete["solution"] == "\n    y = x - 1 + 1\n    return y\n" and complete["prompt"] + complete["solution"] == write["prompt"] + body
    # prédire : la fonction d'auteur et un de ses appels, façon doctest ; la réponse est la valeur rendue
    (call, value), = predict["tests"]
    assert {"call": call, "value": value} in CLIP["samples"] and predict["solution"] == value
    assert predict["prompt"] == CLIP["head"] + "\n" + "\n".join(CLIP["body"]) + f"\n\n>>> {call}\n"
    short = dict(CLIP, head='def clip(x, lo):\n    """Clip."""', body=CLIP["body"][2:])
    assert [p["task"] for p in tasks(short, random.Random(0))] == ["predire"]  # docstring courte, deux lignes
    assert tasks(dict(CLIP, samples=CLIP["samples"][:3]), random.Random(0)) == []  # trois appels connus : pas un problème


def test_corriger_part_du_premier_appel_qui_echoue():
    same = inject(CLIP["body"], (0, 9, "<=", "<"))  # rien ne change sur les quatre appels : pas de problème
    assert [s["ok"] for s in probe(same)] == [True] * 4 and fix(CLIP, same, probe(same)) is None
    buggy = inject(CLIP["body"], (1, 15, "max", "min"))
    seen = probe(buggy)
    assert [s["ok"] for s in seen] == [False, True, True, True] and seen[0]["got"] == "0"
    problem = fix(CLIP, buggy, seen)
    assert problem["prompt"] == (
        "# Buggy version\n" + CLIP["head"] + "\n" + "\n".join(buggy) + "\n\n# clip(1, 3) returns 0 instead of 3\n\n# Fixed version\n" + CLIP["head"]
    )
    # programme noté : l'énoncé puis l'essai, la seconde définition remplace la première
    assert run(problem["prompt"] + problem["solution"] + "\n\n" + EQ + TESTS + CHECK) == [True] * 4
    assert run(problem["prompt"] + "\n" + "\n".join(buggy) + "\n\n" + EQ + TESTS + CHECK) == [False, True, True, True]
    crash = probe(["    return x // 0"])
    assert crash[0] == {"ok": False, "error": "ZeroDivisionError"}
    assert "# clip(1, 3) raises ZeroDivisionError instead of returning 3\n" in fix(CLIP, buggy, crash)["prompt"]
    long = fix(CLIP, buggy, [{"ok": False, "got": "'" + "a" * 120 + "'"}])["prompt"]
    assert "# clip(1, 3) returns '" + "a" * 79 + "... instead of 3\n" in long  # ce qu'il rend, coupé à 80 caractères
