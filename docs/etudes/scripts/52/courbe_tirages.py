"""Courbe du nombre de tirages, lue dans un fichier de candidats de trainer/verifier.py : pour k = 0, 1, 3, 10, 30, 100
premiers tirages (plus la réponse gloutonne), le système « expert seul » (premier candidat qui passe les exemples de
l'énoncé, sinon gloutonne) et son plafond (un candidat qui passe les exemples est juste aux tests cachés). La note de
la réponse gloutonne vient de la fiche 45 (out/evals/verifier_<banc>.jsonl), où tous les candidats sont testés.

Usage : python -I courbe_tirages.py <suffixe>      (suffixe "_k100" : out/evals/verifier_<banc>_k100.jsonl)"""
import json
import sys

ROOT = "/data/projets/perso/minimind/out/evals/"
suffix = sys.argv[1] if len(sys.argv) > 1 else "_k100"
load = lambda name: {str(r["id"]): r for r in map(json.loads, open(ROOT + name, encoding="utf-8"))}  # noqa: E731
for bench in ("humaneval", "mbpp"):
    records, old = load(f"verifier_{bench}{suffix}.jsonl"), load(f"verifier_{bench}.jsonl")
    n, most = len(records), max(len(r["candidates"]) for r in records.values()) - 1
    draws = [r for r in records.values()]
    right = sum(ok and shown for r in draws for ok, shown in zip(r["passed"][1:], r["examples_ok"][1:]))
    passing = sum(sum(r["examples_ok"][1:]) for r in draws)
    total = sum(len(r["candidates"]) - 1 for r in draws)
    lengths = sorted(len(c) for r in draws for c in r["candidates"][1:])
    print(f"{bench} : {n} problèmes, {total} tirages ; passent les exemples {passing} ({100 * passing / total:.1f} %) ; justes {right} ({100 * right / total:.2f} %) ; "
          f"tirages distincts par problème : médiane {sorted(len(set(r['candidates'][1:])) for r in draws)[n // 2]} ; longueur médiane {lengths[len(lengths) // 2]} caractères")
    for k in [k for k in (0, 1, 3, 10, 30, 100) if k <= most]:
        system = ceiling = found = false_positive = drawn = 0
        for pid, r in records.items():
            greedy = old[pid]["passed"][0]
            ok = [j for j in range(k + 1) if r["examples_ok"][j]]
            system += r["passed"][ok[0]] if ok else greedy
            ceiling += any(r["passed"][j] for j in ok) if ok else greedy
            found += bool(ok)
            false_positive += bool(ok) and not r["passed"][ok[0]]
            drawn += any(r["passed"][j] and (r["examples_ok"][j] or not r["checks"]) for j in range(1, k + 1))
        print(f"  {k:3d} tirages : système {system}/{n} ({100 * system / n:.1f} %) ; plafond avec les exemples {ceiling}/{n} ({100 * ceiling / n:.1f} %) ; un candidat passe les exemples pour {found}, le premier est faux pour {false_positive} ; "
              f"problèmes avec au moins un tirage juste (sans la gloutonne) {drawn}")
