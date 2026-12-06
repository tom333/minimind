"""Sonde sans carte : l'expert code sait-il écrire des tests ? Pour quelques problèmes du banc maison, il écrit des
exemples de plus à la suite de l'énoncé, de deux façons : (A) à la manière de CodeT (Chen et al. 2022) : l'énoncé, un
corps « pass », puis « assert nom( » ; (B) dans la docstring, à la suite des exemples : « >>> nom( ». Chaque exemple
écrit est exécuté avec la solution de référence dans le bac à sable : il est « juste » si elle le passe. Un exemple
qui reprend un appel de l'énoncé ne compte pas. Aucun candidat n'est jugé ici : c'est une mesure de faisabilité.

    python sonde_asserts.py [premier problème] [nombre]      (processeur ; out/evals/sonde_asserts.json)
"""

import ast
import json
import os
import re
import sys

ROOT = "/data/projets/perso/minimind"
sys.path.insert(0, ROOT)
DRAWS = 10


def calls(prompt, entry):
    """Appels de la fonction écrits dans l'énoncé (espaces ôtés)."""
    return {re.sub(r"\s+", "", m) for m in re.findall(rf"{re.escape(entry)}\(.*?\)(?=\s*(?:==|$|\n))", prompt)}


def asserts(style, entry, text):
    """Les exemples écrits, sous forme d'asserts exécutables (appel, assert)."""
    out = []
    if style == "A":
        for line in (f"assert {entry}(" + text).split("\n"):
            m = re.match(rf"^assert ({re.escape(entry)}\(.*\))\s*==\s*(.+)$", line.strip())
            if m:
                out.append((m.group(1), f"assert {m.group(1)} == {m.group(2)}"))
    else:
        lines = (f">>> {entry}(" + text).split("\n")
        for a, b in zip(lines, lines[1:]):
            m = re.match(rf"^\s*>>> ({re.escape(entry)}\(.*\))\s*$", a)
            if m and b.strip() and not b.strip().startswith((">>>", '"""')):
                out.append((m.group(1), f"assert {m.group(1)} == {b.strip()}"))
    good = []
    for call, check in out:
        try:
            ast.parse(check)
        except SyntaxError:
            continue
        good.append((re.sub(r"\s+", "", call), check))
    return good


def main(first, count):
    import torch

    from trainer.evolution import write
    from trainer.reecriture import load_expert
    from trainer.verifier import run_chunks

    device = os.environ.get("SONDE_DEVICE", "cpu")
    rows = [json.loads(line) for line in open(os.path.join(ROOT, "dataset", "bancs", "corpus.jsonl"), encoding="utf-8")][first : first + count]
    model, tok = load_expert(device)
    report = {"problèmes": len(rows), "tirages par problème": DRAWS}
    for style in "AB":
        prompts = []
        for r in rows:
            prompt, entry = r["prompt"].rstrip(), r["entry_point"]
            if style == "A":
                prompts.append(prompt + f"\n    pass\n\n\n# check the correctness of {entry}\nassert {entry}(")
            else:
                prompts.append(prompt[: prompt.rstrip().rfind('"""')].rstrip() + f"\n    >>> {entry}(")
        torch.manual_seed(0)
        texts = write(model, tok, [p for p in prompts for _ in range(DRAWS)], 64, device, 96, torch.bfloat16 if device != "cpu" else torch.float32, 0.8)
        jobs, written, fresh, examples = [], 0, 0, []
        for n, r in enumerate(rows):
            seen = calls(r["prompt"], r["entry_point"])
            mine = {}
            for text in texts[n * DRAWS : (n + 1) * DRAWS]:
                for call, check in asserts(style, r["entry_point"], text):
                    written += 1
                    if call not in seen:
                        mine.setdefault(call, check)
            fresh += len(mine)
            jobs += [(n, check) for check in mine.values()]
            examples.append(list(mine.values())[:3])
        ok = run_chunks([rows[n]["prompt"] + rows[n]["canonical_solution"] + "\n\n" + check + "\n" for n, check in jobs], 10, workers=2)
        right = {}
        for (n, _), good in zip(jobs, ok):
            right[n] = right.get(n, 0) + bool(good)
        report[style] = {
            "exemples écrits (lisibles)": written,
            "appels nouveaux et distincts": fresh,
            "dont justes (la solution de référence les passe)": sum(ok),
            "problèmes avec un exemple nouveau juste": sum(v > 0 for v in right.values()),
            "problèmes avec trois exemples nouveaux justes ou plus": sum(v >= 3 for v in right.values()),
            "extraits": [(check, bool(good)) for (n, check), good in list(zip(jobs, ok))[:12]],
        }
        print(style, json.dumps({k: v for k, v in report[style].items() if k != "extraits"}, ensure_ascii=False), flush=True)
    path = os.path.join(ROOT, "out", "evals", "sonde_asserts.json")
    json.dump(report, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 300, int(sys.argv[2]) if len(sys.argv) > 2 else 40)
