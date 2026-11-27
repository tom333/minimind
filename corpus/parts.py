"""
Bornes de chaque source et de chaque langue dans le cache de tokens d'entraînement d'un corpus rangé par source.

Sert à entraîner un expert sur une partie du corpus (train_pretrain.py --part fr) : le résultat est écrit dans
<corpus>.parts.json, sous la forme {nom: [premier token, dernier token + 1]}.
Usage : python -m corpus.parts [dataset/fr_en/pretrain_fr65.jsonl] [dataset/fr_en/tokenizer_fr65_16k]
"""
import json
import random
import sys

import numpy as np
from transformers import AutoTokenizer

VAL_DOCS = 2000  # mêmes documents de validation que train_pretrain.py (tirage de graine 0)

if __name__ == "__main__":
    data = sys.argv[1] if len(sys.argv) > 1 else "dataset/fr_en/pretrain_fr65.jsonl"
    tok = AutoTokenizer.from_pretrained(sys.argv[2] if len(sys.argv) > 2 else "dataset/fr_en/tokenizer_fr65_16k")
    sources, langs = [], []
    with open(data, encoding="utf-8") as f:
        for line in f:
            tail = line[-120:]  # les champs lang et source ferment chaque ligne
            langs.append(tail.split('"lang": "')[1].split('"')[0])
            sources.append(tail.split('"source": "')[1].split('"')[0])
    val = set(random.Random(0).sample(range(len(sources)), VAL_DOCS))
    train_src = [s for i, s in enumerate(sources) if i not in val]
    train_lang = [lang for i, lang in enumerate(langs) if i not in val]
    tokens = np.load(f"{data}.train_rand{VAL_DOCS}.npy", mmap_mode="r")
    step = 50_000_000
    ends = np.concatenate([np.flatnonzero(tokens[a : a + step] == tok.eos_token_id) + a for a in range(0, len(tokens), step)])
    assert len(ends) == len(train_src), "une fin de document par document attendue"
    order = list(dict.fromkeys(train_src))
    assert sorted(train_src, key=order.index) == train_src, "corpus non rangé par source"
    parts, first = {}, 0
    for s in order:
        count = train_src.count(s)
        parts[s] = [0 if first == 0 else int(ends[first - 1]) + 1, int(ends[first + count - 1]) + 1]
        first += count
    for lang in dict.fromkeys(train_lang):
        inside = [s for s in order if train_lang[train_src.index(s)] == lang]
        parts[lang] = [parts[inside[0]][0], parts[inside[-1]][1]]
    for name, (a, b) in parts.items():
        print(f"{name:16s} {(b - a) / 1e6:7.1f}M tokens ({(b - a) / len(tokens):.1%})")
    json.dump(parts, open(data + ".parts.json", "w"), indent=1)
