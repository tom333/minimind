"""Contrôle de fuite : les fonctions de l'index qui passent les tests cachés sont-elles des copies des solutions de
référence des bancs ? Pour chaque fonction juste parmi les K plus proches (recherche_<nom>_<banc>.json), ressemblance
de texte (difflib, 0 à 1) entre son code et la solution de référence, docstrings retirées et fonction rebaptisée « f ».
Quand plusieurs fonctions de l'index portent le même nom, la plus ressemblante est comptée (borne haute).

Usage : python -I fuite.py index.jsonl nom"""
import ast
import difflib
import json
import re
import sys

ROOT = "/data/projets/perso/minimind/"
sys.path.insert(0, ROOT)
from trainer.reecriture import practice

path, label = sys.argv[1], sys.argv[2]


def normal(source, name):
    """Le code de la fonction `name` de `source`, sans docstring, rebaptisée « f » ; None si elle n'y est pas."""
    try:
        found = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name]
    except SyntaxError:
        return None
    if not found:
        return None
    fn = found[-1]
    if isinstance(fn.body[0], ast.Expr) and isinstance(fn.body[0].value, ast.Constant) and isinstance(fn.body[0].value.value, str) and len(fn.body) > 1:
        fn.body = fn.body[1:]
    for n in ast.walk(fn):
        if isinstance(n, ast.Name) and n.id == name:
            n.id = "f"
    fn.name = "f"
    return ast.unparse(fn)


index = {}
for f in map(json.loads, open(path, encoding="utf-8")):
    source = f.get("source") or f["head"] + "\n" + "\n".join(f["body"]) + "\n"
    index.setdefault(f["name"], []).append(normal(source, f["name"]))
reference = {
    "humaneval": {r["task_id"]: normal(r["prompt"] + r["canonical_solution"], r["entry_point"]) for r in map(json.loads, open(ROOT + "dataset/bancs/humanevalplus.jsonl", encoding="utf-8"))},
    "mbpp": {},
}
codes = {str(r["task_id"]): r["code"] for r in map(json.loads, open(ROOT + "dataset/bancs/mbppplus.jsonl", encoding="utf-8"))}
for half in "AB":
    for it in practice(half):
        reference["mbpp"][str(it["task_id"])] = normal(codes[str(it["task_id"])], re.findall(r"def (\w+)\(", it["prompt"])[-1])
for bench, refs in reference.items():
    top = json.load(open(ROOT + f"out/evals/recherche_{label}_{bench}.json", encoding="utf-8"))["top"]
    ratios = []
    for pid, hits in top.items():
        for h in hits:
            if h["right"] and refs.get(pid):
                same = [difflib.SequenceMatcher(None, s, refs[pid]).ratio() for s in index[h["function"]] if s]
                if same:
                    ratios.append((max(same), pid, h["function"], len(refs[pid].split("\n")) - 1))
    ratios.sort(reverse=True)
    values = [r for r, *_ in ratios]
    near = [(round(r, 2), pid, name, lines) for r, pid, name, lines in ratios if r >= 0.9]
    print(f"{bench} ({label}) : {len(values)} fonctions justes parmi les plus proches ; ressemblance à la solution de référence : médiane {sorted(values)[len(values) // 2]:.2f}, "
          f"maximum {values[0]:.2f} ; ≥ 0,9 : {len(near)} (problème, fonction, lignes de corps de la référence) : {near}")
