"""
Tâches variées autour des fonctions réelles de corpus/voir.py, pour l'évolution (trainer/evolution.py). À la fiche 49,
une population qui n'écrivait que des corps de fonctions a appris à n'écrire qu'une ligne ; ici, quatre façons de
travailler les mêmes fonctions, toutes notées par Python, sans enseignant :

  ecrire     signature, docstring d'origine (8 mots au moins) et un seul exemple → le corps ; les trois autres appels
             connus restent cachés et notent l'essai avec lui ;
  completer  le même énoncé (docstring s'il y en a une) et la première moitié du corps (4 lignes non vides au moins)
             → la suite ;
  corriger   la fonction avec un bogue injecté (un seul token change, la mise en forme est gardée : opérateur échangé,
             and/or, True/False, min/max, entier ±1) et le premier appel qui échoue → la fonction juste, notée sur les
             quatre appels ; corps de 10 lignes non vides au plus ; un bogue n'est gardé que s'il compile et fait
             échouer au moins un des quatre appels dans le bac à sable (trois bogues essayés par fonction au plus) ;
  predire    la fonction et un de ses appels tiré au hasard, façon doctest → la valeur rendue (la première ligne
             écrite, évaluée).

Mêmes fonctions que trainer/evolution.py:load_problems (statement), sauf celles que leur corps d'auteur, sous
l'énoncé à un exemple, ne passe pas quatre fois sur quatre : énoncé qui ne se compile pas (un exemple montré qui ferme
la docstring), ou appels qui ne se reproduisent pas d'un processus à l'autre (date du jour, ordre d'un ensemble de
chaînes : la valeur attendue est périmée ou tirée au hasard, aucune réponse ne l'obtient sûrement). Chaque tâche garde le même nombre de problèmes
(tirage au plus petit effectif) : le mélange est équilibré. Un problème : {task, name, head, body (corps d'auteur,
l'identité de la fonction), prompt, tests [(appel, valeur)], solution (réponse de référence)} ; les tâches d'une
fonction se suivent. À la construction, la solution de référence est notée sur 200 problèmes par tâche
(trainer/evolution.py:grade) : elle doit obtenir 1.

Usage : python -m corpus.taches → dataset/code/voir/taches.jsonl
"""

import io
import json
import random
import tokenize

from trainer.evolution import docstring, statement
from trainer.verifier import EQ

TASKS = ("ecrire", "completer", "corriger", "predire")
SWAPS = {"+": "-", "-": "+", "<": "<=", "<=": "<", ">": ">=", ">=": ">", "==": "!=", "!=": "==", "and": "or", "or": "and",
         "True": "False", "False": "True", "min": "max", "max": "min"}  # fmt: skip
# Exécuté dans le bac à sable après la version boguée : pour chaque appel, s'il rend la valeur attendue, et ce qu'il
# rend ou l'erreur qu'il lève (une demi-seconde par appel : le dépassement est un TimeoutError).
PROBE = '''
import json, signal


def _stop(*_):
    raise TimeoutError


signal.signal(signal.SIGALRM, _stop)
seen = []
for call, want in TESTS:
    signal.setitimer(signal.ITIMER_REAL, 0.5)
    try:
        got = eval(call)
        seen.append({"ok": bool(_eq(got, eval(want))), "got": repr(got)[:200]})
    except BaseException as e:
        seen.append({"ok": False, "error": type(e).__name__})
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
print("\\n" + json.dumps(seen))
'''


def changes(body):
    """Les bogues qu'on peut injecter dans un corps (liste de lignes) : (ligne, colonne, ancien, nouveau), un token
    chacun, jamais dans une chaîne de caractères."""
    out = []
    for t in tokenize.generate_tokens(io.StringIO("\n".join(body) + "\n").readline):
        row, col = t.start[0] - 1, t.start[1]
        if t.type in (tokenize.OP, tokenize.NAME) and t.string in SWAPS:
            out.append((row, col, t.string, SWAPS[t.string]))
        elif t.type == tokenize.NUMBER and t.string.isdigit():
            out += [(row, col, t.string, str(int(t.string) + step)) for step in (1, -1)]
    return out


def inject(body, change):
    """Le corps avec ce bogue : un seul token remplacé, tout le reste tel quel."""
    row, col, old, new = change
    return body[:row] + [body[row][:col] + new + body[row][col + len(old) :]] + body[row + 1 :]


def problem(f, task, prompt, solution=None, shown=None):
    """Un problème de la tâche `task` sur la fonction f, noté sur tous ses appels connus, ou sur le seul appel `shown`
    (predire) ; la réponse de référence est le corps d'auteur, sauf `solution`."""
    body = "\n" + "\n".join(f["body"]) + "\n"
    tests = [(s["call"], s["value"]) for s in ([shown] if shown else f["samples"])]
    return {"task": task, "name": f["name"], "head": f["head"], "body": body, "prompt": prompt, "tests": tests, "solution": body if solution is None else solution}


def tasks(f, rng):
    """Les problèmes d'une fonction du corpus, sauf « corriger » (il attend le bac à sable) ; aucun si elle ne fait pas
    un problème."""
    prompt = statement(f, 1)  # un seul exemple montré : les trois autres appels restent cachés
    if prompt is None:
        return []
    out = [problem(f, "ecrire", prompt)] if len(docstring(f).split()) >= 8 else []
    if sum(bool(line.strip()) for line in f["body"]) >= 4:
        half = len(f["body"]) // 2
        out.append(problem(f, "completer", prompt + "\n" + "\n".join(f["body"][:half]), "\n" + "\n".join(f["body"][half:]) + "\n"))
    s = rng.choice(f["samples"])
    return out + [problem(f, "predire", f["head"] + "\n" + "\n".join(f["body"]) + f"\n\n>>> {s['call']}\n", s["value"], s)]


def report(call, want, got):
    """Le rapport d'un appel qui échoue (`got` : sa ligne de PROBE) : ce qu'il rend, coupé à 80 caractères, ou l'erreur
    qu'il lève, au lieu de la valeur attendue."""
    if "error" in got:
        return f"{call} raises {got['error']} instead of returning {want}"
    return f"{call} returns {got['got'][:80]}{'...' * (len(got['got']) > 80)} instead of {want}"


def fix(f, buggy, seen):
    """Le problème « corriger » pour un corps bogué de f et ce que ses appels ont donné dans le bac à sable (`seen`,
    PROBE) : la version boguée, le premier appel qui échoue (ce qu'il rend, coupé à 80 caractères, ou l'erreur qu'il
    lève, au lieu de la valeur attendue), puis la tête de la version juste, dont le modèle écrit le corps : le
    programme noté (énoncé + essai) redéfinit la fonction. None si aucun appel n'échoue."""
    for s, got in zip(f["samples"], seen):
        if not got["ok"]:
            message = report(s["call"], s["value"], got)
            return problem(f, "corriger", f"# Buggy version\n{f['head']}\n" + "\n".join(buggy) + f"\n\n# {message}\n\n# Fixed version\n{f['head']}")
    return None


if __name__ == "__main__":
    import warnings
    from concurrent.futures import ThreadPoolExecutor

    from trainer.bac_a_sable import run_outputs
    from trainer.evolution import grade

    warnings.simplefilter("ignore", SyntaxWarning)  # code d'auteur recompilé (« x is not 0 »…) : sans effet ici
    candidates = [f for f in map(json.loads, open("dataset/code/voir/fonctions.jsonl", encoding="utf-8")) if statement(f) is not None]
    # le corps d'auteur sous l'énoncé à un exemple (celui des tâches), sur ses quatre appels, quatre fois (quatre
    # processus : l'ordre d'un ensemble de chaînes change de l'un à l'autre)
    own = [problem(f, "", statement(f, 1)) for f in candidates]
    runs = [grade(own, [p["body"] for p in own]) for _ in range(4)]
    rng, functions = random.Random(0), [f for f, *notes in zip(candidates, *runs) if min(notes) == 1]
    found = [tasks(f, rng) for f in functions]  # les problèmes de chaque fonction retenue
    # corriger : jusqu'à trois bogues par fonction, tirés au hasard, compilés (pas exécutés) ici ; ceux qui compilent
    # sont lancés dans le bac à sable, et le premier qui fait échouer un appel est gardé
    bugs = []  # (fonction, corps bogué)
    for i, f in enumerate(functions):
        if sum(bool(line.strip()) for line in f["body"]) <= 10:
            options = changes(f["body"])
            for change in rng.sample(options, min(3, len(options))):
                buggy = inject(f["body"], change)
                try:
                    compile(f["head"] + "\n" + "\n".join(buggy) + "\n", "<bogue>", "exec")
                except SyntaxError:
                    continue
                bugs.append((i, buggy))
    programs = [functions[i]["head"] + "\n" + "\n".join(buggy) + "\n\n" + EQ + f"\nTESTS = {[(s['call'], s['value']) for s in functions[i]['samples']]!r}\n" + PROBE for i, buggy in bugs]
    with ThreadPoolExecutor(6) as pool:
        outs = [o for part in pool.map(lambda chunk: run_outputs(chunk, timeout=5), [programs[j : j + 200] for j in range(0, len(programs), 200)]) for o in part]
    fixed = {}
    for (i, buggy), out in zip(bugs, outs):
        try:
            seen = json.loads(out) if out else []
        except json.JSONDecodeError:  # sortie coupée ou détournée : ce bogue n'est pas gardé
            seen = []
        if i not in fixed and (p := fix(functions[i], buggy, seen)) is not None:
            fixed[i] = p
    for i, p in fixed.items():
        found[i].append(p)
    # même nombre de problèmes par tâche : tirage au plus petit effectif ; les tâches d'une fonction se suivent
    before = {task: sum(p["task"] == task for group in found for p in group) for task in TASKS}
    least = min(before.values())
    keep = {pick for task in TASKS for pick in rng.sample([(i, p["task"]) for i, group in enumerate(found) for p in group if p["task"] == task], least)}
    out = [p for i, group in enumerate(found) for p in sorted(group, key=lambda p: TASKS.index(p["task"])) if (i, p["task"]) in keep]
    with open("dataset/code/voir/taches.jsonl", "w", encoding="utf-8") as fh:
        for p in out:
            fh.write(json.dumps(p) + "\n")
    check = [p for task in TASKS for p in rng.sample([q for q in out if q["task"] == task], min(200, least))]
    notes = grade(check, [p["solution"] for p in check])
    print(f"{len(functions)} fonctions sur {len(candidates)} (écartées : énoncé qui ne se compile pas, appels qui ne se reproduisent pas) ; problèmes par tâche avant équilibrage : {before} ; après : {least} chacune, {len(out)} en tout")
    print(f"corriger : bogue gardé pour {len(fixed)} fonctions sur {len({i for i, _ in bugs})} essayées ({100 * len(fixed) / len({i for i, _ in bugs}):.1f} %), {len(bugs)} bogues lancés")
    for task in TASKS:
        mine = [n for p, n in zip(check, notes) if p["task"] == task]
        print(f"solution de référence, {task} : {sum(n == 1 for n in mine)}/{len(mine)} à 1 (attendu : toutes)")
