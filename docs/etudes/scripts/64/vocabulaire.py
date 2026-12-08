"""Étude 64, P0.b — un vocabulaire qui parle code (règles : choix.txt).

    CUDA_VISIBLE_DEVICES='' python vocabulaire.py SORTIE.json      (ETUDE64_ESSAI=1 : petits échantillons, sans MLflow)

Les textes sont retrouvés en décodant les caches de tokens (décodage octet par octet ; vérifié en réencodant la
validation). V2 (BPE continué) : chaque mot du prédécoupage actuel, déjà découpé par V0, s'écrit comme une suite de
caractères (un par token de V0) ; un BPE appris sur ces suites donne les fusions qui viendraient après celles de V0,
sans en changer aucune.
"""

import json
import os
import random
import sys

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
CODE = f"{ROOT}/dataset/code/session2.jsonl"
PROSE = f"{ROOT}/dataset/fr_en/pretrain_fr65.jsonl"
V0_PATH = f"{ROOT}/dataset/code/tokenizer_fr65_16k_code/tokenizer.json"
V0_SIZE, BOS, EOS = 16031, 1, 2
BASE = 0xF0000  # zone d'usage privé : un caractère par token de V0
KS = (4096, 8192, 16384)
ACTIVE = 327.8e6  # calcul actif par token hors couche de sortie (choix.txt)
ESSAI = os.environ.get("ETUDE64_ESSAI") == "1"
TRAIN_TOKENS = 1_000_000 if ESSAI else 30_000_000


def docs(path):
    """Documents d'un cache de tokens (BOS texte EOS), sans BOS ni EOS."""
    tokens = np.load(path, mmap_mode="r")
    ends = np.flatnonzero(tokens == EOS)
    starts = np.r_[0, ends[:-1] + 1]
    return [tokens[s + (tokens[s] == BOS) : e] for s, e in zip(starts, ends)]


def decode(v0, ds):
    return v0.decode_batch([d.tolist() for d in ds], skip_special_tokens=True)


def count(tok, texts):
    return sum(len(e.ids) for e in tok.encode_batch(texts, add_special_tokens=False))


def as_chars(v0, texts):
    """Chaque texte → ses mots (prédécoupage de V0) séparés par des espaces, chaque mot écrit token par token."""
    out = []
    for i in range(0, len(texts), 1000):
        for enc in v0.encode_batch(texts[i : i + 1000], add_special_tokens=False):
            words, prev = [], None
            for t, w in zip(enc.ids, enc.word_ids):
                if w is not None and w == prev and words:
                    words[-1] += chr(BASE + t)
                else:
                    words.append(chr(BASE + t))
                prev = w
            out.append(" ".join(words))
    return out


def train_v1(texts, specials):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=True, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=32000, special_tokens=specials, show_progress=False,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(texts, trainer)
    return tok


def train_v2(char_texts):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    alphabet = [chr(BASE + i) for i in range(V0_SIZE)]
    trainer = trainers.BpeTrainer(vocab_size=V0_SIZE + max(KS), initial_alphabet=alphabet, show_progress=False,
                                  limit_alphabet=V0_SIZE + 100)
    tok.train_from_iterator(char_texts, trainer)
    model = json.loads(tok.to_str())["model"]
    return model["vocab"], [tuple(m) for m in model["merges"]]


def v2(vocab, merges, k):
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges[:k]))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return tok


def cost(v):
    return ACTIVE + 1024 * v


def main():
    out = sys.argv[1]
    v0 = Tokenizer.from_file(V0_PATH)
    specials = [t["content"] for t in json.load(open(V0_PATH))["added_tokens"] if t["special"]]
    train = docs(f"{CODE}.train_rand2000.npy")
    random.Random(64).shuffle(train)
    picked, n = [], 0
    for d in train:
        picked.append(d)
        n += len(d)
        if n >= TRAIN_TOKENS:
            break
    train_texts = decode(v0, picked)
    val = docs(f"{CODE}.val_rand2000.npy")[: 200 if ESSAI else None]
    sets = {"code": decode(v0, val)}
    prose = docs(f"{PROSE}.val_rand2000.npy")
    langs = json.load(open(f"{PROSE}.val_rand2000.langs.json"))
    for lang in ("fr", "en"):
        sets[lang] = decode(v0, [d for d, x in zip(prose, langs) if x == lang][: 200 if ESSAI else None])
    report = {"tokens_appris": n, "documents_appris": len(picked), "octets": {}, "tokens": {}}
    report["octets"] = {k: sum(len(t.encode("utf-8")) for t in texts) for k, texts in sets.items()}
    report["reencodage_code"] = count(v0, sets["code"]) / sum(len(d) for d in val) - 1  # 0 : décodage exact
    report["tokens"]["V0"] = {k: count(v0, texts) for k, texts in sets.items()}
    print(json.dumps(report, ensure_ascii=False), flush=True)

    v1 = train_v1(train_texts, specials)
    report["tokens"]["V1"] = {k: count(v1, texts) for k, texts in sets.items()}
    vocab, merges = train_v2(as_chars(v0, train_texts))
    report["fusions_v2_apprises"] = len(merges)
    chars = {k: as_chars(v0, texts) for k, texts in sets.items()}
    for k in KS:
        tok = v2(vocab, merges, k)
        report["tokens"][f"V2_{k}"] = {s: count(tok, texts) for s, texts in chars.items()}

    sizes = {"V0": V0_SIZE, "V1": 32000, **{f"V2_{k}": V0_SIZE + k for k in KS}}
    report["variantes"] = {}
    for name, toks in report["tokens"].items():
        brut = report["tokens"]["V0"]["code"] / toks["code"]
        report["variantes"][name] = {
            **{f"tokens_par_octet_{s}": toks[s] / report["octets"][s] for s in sets},
            "facteur_brut_code": brut,
            "facteur_net_code": brut * cost(V0_SIZE) / cost(sizes[name]),
        }
    best = max((f"V2_{k}" for k in KS), key=lambda x: report["variantes"][x]["facteur_net_code"])
    net = report["variantes"][best]["facteur_net_code"]
    verdict = "GO" if net >= 1.3 else "FAIBLE" if net >= 1.1 else "NO-GO"
    report.update({"meilleure_v2": best, "facteur_net": net, "verdict": verdict})
    with open(out, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: report[k] for k in ("variantes", "meilleure_v2", "verdict")}, ensure_ascii=False,
                     indent=1), flush=True)
    if ESSAI:
        return
    sys.path.append(f"{ROOT}/trainer")
    from evolution import track, tracker

    mlflow = tracker("minimind-bench-debit", "etude64-p0b-vocabulaire", {"tokens_appris": n},
                     {"etude": "64", "verdict": verdict})
    metrics = {f"{v}_{k}": x for v, d in report["variantes"].items() for k, x in d.items()}
    metrics.update({"facteur_net": net, "reencodage_code": report["reencodage_code"]})
    track(mlflow, "log_metrics", metrics)
    track(mlflow, "end_run")


if __name__ == "__main__":
    main()
