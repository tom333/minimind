"""
Conversations d'ajustement du pivot de l'assemblage (le modèle qui converse ; les experts gardent leurs compétences) :
une sélection du jeu bilingue de corpus/sft_sources.py, à dominante française, plus les questions-réponses humaines de
Software Engineering Stack Exchange (corpus/principes.py) pour l'objectif « développement ». Les conversations écrites
par d'autres modèles ne servent qu'au format du dialogue (décision du 30/11) ; les connaissances viennent des experts.

Usage : python -m corpus.sft_pivot → dataset/code/sft_pivot.jsonl (entraînement) et dataset/code/sft_pivot_test.jsonl
        (500 conversations françaises tenues à part)
"""

import json
import random

# source → nombre de conversations gardées (toutes si le jeu en a moins)
SHARES = {
    "openhermes_fr": 40_000,
    "french_instruct": 25_000,
    "smoltalk_fr": 20_000,
    "french_alpaca": 5_000,
    "oasst_fr": 10_000,  # humain : tout
    "smoltalk_en": 10_000,
    "oasst_en": 20_000,  # humain : tout
}

if __name__ == "__main__":
    rng = random.Random(0)
    meta = [json.loads(line) for line in open("dataset/fr_en/sft_fr_en.meta.jsonl")]
    lines = [line.rstrip("\n") for line in open("dataset/fr_en/sft_fr_en.jsonl", encoding="utf-8")]  # pas splitlines : il coupe aussi sur U+2028
    assert len(meta) == len(lines)
    by_source = {}
    for i, m in enumerate(meta):
        by_source.setdefault(m["source"], []).append(i)
    train, test, counts = [], [], {}
    for source, n in SHARES.items():
        idx = by_source.get(source, [])
        rng.shuffle(idx)
        if source == "openhermes_fr":  # jeu de test français, jamais lu
            test += [lines[i] for i in idx[:500]]
            idx = idx[500:]
        train += [lines[i] for i in idx[:n]]
        counts[source] = min(n, len(idx))
    principes = (
        open("dataset/code/principes/principes_train.jsonl", encoding="utf-8")
        .read()
        .splitlines()
    )
    train += principes
    counts["stack_exchange"] = len(principes)
    rng.shuffle(train)
    with open("dataset/code/sft_pivot.jsonl", "w", encoding="utf-8") as f:
        f.write("\n".join(train) + "\n")
    with open("dataset/code/sft_pivot_test.jsonl", "w", encoding="utf-8") as f:
        f.write("\n".join(test) + "\n")
    print(f"{len(train)} conversations : {counts} ; test : {len(test)}")
