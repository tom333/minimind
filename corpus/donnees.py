"""
Niche « analyse de données » (étude 59) : des tâches d'analyse de tableaux de la vie courante (dépenses d'un foyer,
ventes, salaires, notes, météo, commandes, visites d'un site, stocks), générées par programme, sans aucun modèle :
schémas et formulations par gabarits, tableaux tirés au hasard, réponses calculées par la solution de référence
(pandas) dans le bac à sable. Accord de l'utilisateur du 7 décembre 2026 (« go pour les 3 »).

Une tâche : « import pandas as pd », puis une fonction à écrire, nommée d'après ce qu'elle calcule, dont la docstring
décrit les colonnes du tableau et la question, suivie d'un exemple (un petit tableau et sa réponse) ; la réponse est
demandée en types Python (nombre arrondi, liste, dictionnaire) pour être comparée sans ambiguïté. Tests cachés :
8 autres tableaux du même schéma ; gardée si la référence y rend des valeurs simples, 3 distinctes au moins.

Usage : python -m corpus.donnees [--count 4000] [--seed 0] → dataset/code/voir/taches_donnees.jsonl (format des tâches
de corpus/taches.py, tâche « donnees », avec le domaine)
"""

import json
import os
import random

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NAMES = ["Alice", "Bruno", "Chloe", "David", "Emma", "Farid", "Grace", "Hugo", "Ines", "Jules", "Karim", "Lea"]
# domaine → (ce que décrit une ligne, colonnes) ; colonne : "date", "id", liste de catégories, ou (min, max, décimales)
DOMAINS = {
    "expenses": ("household expenses, one row per purchase", {"date": "date", "category": ["food", "rent", "transport", "leisure", "health"], "shop": ["market", "online", "bakery", "pharmacy"], "amount": (1, 300, 2)}),
    "sales": ("shop sales, one row per sale", {"date": "date", "product": ["coffee", "tea", "cake", "juice", "bread"], "region": ["north", "south", "east", "west"], "quantity": (1, 20, 0), "price": (2, 50, 2)}),
    "employees": ("employees of a company, one row per person", {"name": NAMES, "department": ["sales", "it", "hr", "finance"], "city": ["Paris", "Lyon", "Nantes", "Lille"], "salary": (1800, 6000, 2), "age": (20, 64, 0)}),
    "grades": ("exam results, one row per student and subject", {"student": NAMES, "subject": ["math", "physics", "history", "english"], "grade": (0, 20, 1)}),
    "weather": ("daily weather records, one row per city and day", {"date": "date", "city": ["Paris", "Lyon", "Brest", "Nice"], "temperature": (-5, 35, 1), "rain": (0, 30, 1)}),
    "orders": ("online orders, one row per order", {"order": "id", "customer": NAMES, "status": ["paid", "shipped", "cancelled", "pending"], "total": (5, 500, 2)}),
    "visits": ("website traffic, one row per page and day", {"date": "date", "page": ["home", "blog", "shop", "contact"], "device": ["mobile", "desktop"], "visits": (0, 1000, 0), "duration": (5, 600, 1)}),
    "inventory": ("warehouse stock, one row per item and warehouse", {"item": ["screws", "nails", "bolts", "washers", "hinges"], "warehouse": ["A", "B", "C"], "stock": (0, 200, 0), "unit_cost": (0.1, 5, 2)}),
}


def value(kind, rng, row):
    if kind == "date":
        return f"2024-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
    if kind == "id":
        return 1000 + row
    if isinstance(kind, list):
        return rng.choice(kind)
    lo, hi, digits = kind
    return round(rng.uniform(lo, hi), digits) if digits else rng.randint(lo, hi)


def table(columns, rng, rows):
    data = {name: [value(kind, rng, r) for r in range(rows)] for name, kind in columns.items()}
    return "pd.DataFrame({" + ", ".join(f"{name!r}: {vals!r}" for name, vals in data.items()) + "})"


def describe(kind):
    if kind == "date":
        return "str, YYYY-MM-DD"
    if kind == "id":
        return "int, unique"
    if isinstance(kind, list):
        return "str"
    return "float" if kind[2] else "int"


def questions(columns, rng):
    """[(nom de fonction, question, corps de la référence)] possibles pour ce schéma."""
    cats = [c for c, k in columns.items() if isinstance(k, list)]
    nums = [c for c, k in columns.items() if isinstance(k, tuple)]
    floats = [c for c in nums if columns[c][2]]  # sans ex aequo probables : pour les maximums et les classements
    dates = [c for c, k in columns.items() if k == "date"]
    cat, num, flt = rng.choice(cats), rng.choice(nums), rng.choice(floats or nums)
    level = rng.choice(columns[cat])
    lo, hi, _ = columns[num]
    cut = round(lo + (hi - lo) * rng.choice([0.25, 0.5, 0.75]))
    k = rng.choice([2, 3])
    out = [
        (f"total_{num}", f"Return the total of '{num}', as a float rounded to 2 decimals.", f"return round(float(df['{num}'].sum()), 2)"),
        (f"average_{num}", f"Return the mean of '{num}', as a float rounded to 2 decimals.", f"return round(float(df['{num}'].mean()), 2)"),
        (f"count_{level}", f"Return the number of rows whose '{cat}' is {level!r}, as an int.", f"return int((df['{cat}'] == {level!r}).sum())"),
        (f"{num}_by_{cat}", f"Return the total '{num}' per '{cat}', as a dict {{{cat}: total}} with totals rounded to 2 decimals.", f"return {{k: round(float(v), 2) for k, v in df.groupby('{cat}')['{num}'].sum().items()}}"),
        (f"average_{num}_by_{cat}", f"Return the mean '{num}' per '{cat}', as a dict {{{cat}: mean}} with means rounded to 2 decimals.", f"return {{k: round(float(v), 2) for k, v in df.groupby('{cat}')['{num}'].mean().items()}}"),
        (f"rows_by_{cat}", f"Return the number of rows per '{cat}', as a dict {{{cat}: count}}.", f"return {{k: int(v) for k, v in df['{cat}'].value_counts().items()}}"),
        (f"top_{cat}", f"Return the '{cat}' with the largest total '{flt}'.", f"return str(df.groupby('{cat}')['{flt}'].sum().idxmax())"),
        (f"top_{k}_{cat}", f"Return the {k} values of '{cat}' with the largest total '{flt}', largest first, as a list.", f"return [str(x) for x in df.groupby('{cat}')['{flt}'].sum().sort_values(ascending=False).index[:{k}]]"),
        (f"count_{num}_above", f"Return the number of rows where '{num}' is greater than {cut}, as an int.", f"return int((df['{num}'] > {cut}).sum())"),
        (f"distinct_{cat}", f"Return the number of distinct values of '{cat}', as an int.", f"return int(df['{cat}'].nunique())"),
        (f"list_{cat}", f"Return the distinct values of '{cat}', sorted alphabetically, as a list.", f"return sorted(str(x) for x in df['{cat}'].unique())"),
        (f"share_{level}", f"Return the share of the total '{num}' that comes from rows whose '{cat}' is {level!r}, in percent, as a float rounded to 1 decimal (0.0 if the total is 0).",
         f"total = df['{num}'].sum()\n    return round(float(100 * df.loc[df['{cat}'] == {level!r}, '{num}'].sum() / total), 1) if total else 0.0"),
        (f"{num}_range", f"Return the difference between the largest and the smallest '{num}', as a float rounded to 2 decimals.", f"return round(float(df['{num}'].max() - df['{num}'].min()), 2)"),
        (f"average_{num}_for_{level}", f"Return the mean '{num}' of the rows whose '{cat}' is {level!r}, as a float rounded to 2 decimals (None if there is no such row).",
         f"rows = df[df['{cat}'] == {level!r}]\n    return round(float(rows['{num}'].mean()), 2) if len(rows) else None"),
    ]
    if dates:
        d = dates[0]
        out.append((f"{num}_by_month", f"Return the total '{num}' per month, as a dict {{'YYYY-MM': total}} with totals rounded to 2 decimals.",
                    f"months = df['{d}'].str[:7]\n    return {{k: round(float(v), 2) for k, v in df.groupby(months)['{num}'].sum().items()}}"))
        out.append((f"last_{d}", f"Return the most recent '{d}', as a string.", f"return str(df['{d}'].max())"))
    if len(nums) >= 2:
        a, b = rng.sample(nums, 2)
        out.append((f"total_{a}_times_{b}", f"Return the total of '{a}' multiplied by '{b}' row by row, as a float rounded to 2 decimals.", f"return round(float((df['{a}'] * df['{b}']).sum()), 2)"))
    return out


def task(domain, rng):
    what, columns = DOMAINS[domain]
    name, question, body = rng.choice(questions(columns, rng))
    cols = "\n".join(f"      - '{c}' ({describe(k)})" for c, k in columns.items())
    shown = table(columns, rng, rng.randint(4, 6))
    hidden = [table(columns, rng, rng.randint(3, 12)) for _ in range(8)]
    head = f"def {name}(df):"
    doc = f'    """The table df holds {what}, with columns:\n{cols}\n    {question}\n\n    >>> {name}({shown})\n    EXAMPLE\n    """'
    return {"task": "donnees", "domain": domain, "name": name, "head": head, "prompt": "import pandas as pd\n\n\n" + head + "\n" + doc,
            "calls": [f"{name}({t})" for t in [shown] + hidden], "solution": f"\n    {body}\n"}  # fmt: skip


RUN = r'''
import ast, json
out = []
for call in CALLS:
    try:
        v = eval(call)
        out.append(repr(v) if type(v) in (int, float, str, list, dict, type(None)) and ast.literal_eval(repr(v)) == v else None)
    except BaseException:
        out.append(None)
print("\n" + json.dumps(out))
'''


if __name__ == "__main__":
    import argparse
    import sys
    from concurrent.futures import ThreadPoolExecutor

    sys.path.insert(0, ROOT)
    from trainer.bac_a_sable import run_outputs

    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", default=os.path.join(ROOT, "dataset", "code", "voir", "taches_donnees.jsonl"))
    args = parser.parse_args()
    rng = random.Random(args.seed)
    drafts, seen = [], set()
    while len(drafts) < int(1.3 * args.count):
        t = task(rng.choice(sorted(DOMAINS)), rng)
        if t["prompt"] not in seen:
            seen.add(t["prompt"])
            drafts.append(t)
    programs = [t["prompt"].replace("EXAMPLE", "None") + t["solution"] + f"\n\nCALLS = {t['calls']!r}\n" + RUN for t in drafts]
    chunks = [programs[i : i + 100] for i in range(0, len(programs), 100)]
    with ThreadPoolExecutor(args.workers) as pool:
        outs = [o for part in pool.map(lambda chunk: run_outputs(chunk, timeout=30, limit=100000), chunks) for o in part]
    kept = []
    for t, o in zip(drafts, outs):
        values = json.loads(o) if o else []
        if len(values) != len(t["calls"]) or None in values or len(set(values[1:])) < 3:
            continue
        calls = t.pop("calls")
        t["prompt"] = t["prompt"].replace("EXAMPLE", values[0])
        t["tests"] = [[c, v] for c, v in zip(calls[1:], values[1:])]
        t["body"] = t["solution"]
        kept.append(t)
        if len(kept) == args.count:
            break
    with open(args.out, "w", encoding="utf-8") as fh:
        for t in kept:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"{len(kept)} tâches gardées sur {len(drafts)} essayées → {args.out}", flush=True)
