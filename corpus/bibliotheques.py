"""
Code et documentation de bibliothèques Python de référence, pour l'expert « développement » : leurs API, du code relu
et testé, et la prose qui l'explique. Notre corpus GitHub (corpus/code.py) n'en contient presque rien : aucun fichier
de PyTorch, de Django ou de CPython, 86 sur 1 296 pour pandas.

Les fichiers Python passent les filtres de corpus/code.py et reçoivent la ligne d'étiquettes de corpus/pratiques.py ;
la documentation (.rst, .md, .txt des dossiers de documentation et de tutoriels, et les README) est gardée telle
quelle, sans notes de version. Les dossiers de code tiers embarqué (third_party, vendor) sont écartés. Un fichier sur
50, tiré sur son chemin, est tenu à part : la moitié pour la validation, l'autre pour le test.

Puis le mélange de la session 2 de l'expert, au vocabulaire étendu aux suites d'espaces (corpus/espaces.py) : toutes
les bibliothèques (30 %), une tranche du code GitHub étiqueté (45 %, corpus/pratiques.py lancé avec ce vocabulaire)
et de l'anglais (25 %, pour la langue des explications).

Licences, vérifiées à la main dans chaque dépôt : BSD 3 clauses (PyTorch et ses tutoriels, pandas, NumPy, SciPy,
scikit-learn, Django, Flask, Click, Jinja, HTTPX, Celery), MIT (FastAPI, pytest, SQLAlchemy, Pydantic, attrs, Rich),
Apache 2.0 (Requests, Transformers, aiohttp, Gradio, Streamlit, Chainlit), PSF (CPython) et licence de Matplotlib (dérivée de la PSF).

Usage : git clone --depth 1 de chaque dépôt dans dataset/code/bibliotheques/brut/<organisation>_<dépôt>, puis
        python -m corpus.bibliotheques
        → dataset/code/session2.jsonl.{train,val}_rand2000.npy (+ .val_rand2000.langs.json)
          et dataset/code/test/bibliotheques.jsonl
"""

import hashlib
import json
import os
import random
import re
import warnings

from .code import keep
from .pratiques import header, practices

RAW = "dataset/code/bibliotheques/brut"
SKIP = {".git", "third_party", "vendor", "_vendor", "externals", "node_modules"}
DOC_DIRS = re.compile(
    r"(^|/)(doc|docs|documentation|guides|tutorials?|\w+_source)(/|$)", re.IGNORECASE
)
NOTES = re.compile(r"releases?|changelog|whatsnew|news", re.IGNORECASE)


def documents(raw=RAW):
    """(chemin, texte) de chaque fichier gardé : code Python étiqueté, ou page de documentation."""
    for root, dirs, files in os.walk(raw):
        dirs[:] = sorted(d for d in dirs if d not in SKIP)
        for name in sorted(files):
            path = os.path.join(root, name)
            rel = os.path.relpath(path, raw)
            try:
                text = open(path, encoding="utf-8").read()
            except (UnicodeDecodeError, OSError):
                continue
            if name.endswith(".py"):
                tags = (
                    practices(text) if keep(text, "mit") else None
                )  # licence vérifiée à la main, permissive
                if tags is not None:
                    yield rel, header(tags) + text
            elif (
                name.endswith((".rst", ".md", ".txt"))
                and 300 <= len(text) <= 100_000
                and not NOTES.search(rel)
            ):
                if DOC_DIRS.search(os.path.dirname(rel)) or name.lower().startswith(
                    "readme"
                ):
                    yield rel, text


def held_out(path):
    """Un fichier sur 50 est tenu à part (validation et test)."""
    return int(hashlib.md5(path.encode()).hexdigest(), 16) % 50 == 0


if __name__ == "__main__":
    import numpy as np
    from transformers import AutoTokenizer

    warnings.simplefilter(
        "ignore", SyntaxWarning
    )  # échappements douteux dans le code lu
    tok = AutoTokenizer.from_pretrained("dataset/code/tokenizer_fr65_16k_code")
    bos = tok.bos_token_id

    def tokens(texts):
        arrays = []
        for i in range(0, len(texts), 2000):
            ids = tok(texts[i : i + 2000], add_special_tokens=False).input_ids
            arrays += [
                np.array([bos] + x + [tok.eos_token_id], dtype=np.uint16) for x in ids
            ]
        return np.concatenate(arrays)

    def first_docs(array, n):
        """Les n premiers documents d'un tableau de tokens (chacun commence par BOS)."""
        starts = np.flatnonzero(array == bos)
        return array[: starts[n]] if n < len(starts) else array

    def cut(array, n):
        """Les documents entiers contenus dans les n premiers tokens."""
        return array[: np.flatnonzero(array[:n] == bos)[-1]]

    train, held, counts = [], [], {"code": 0, "doc": 0}
    for rel, text in documents():
        counts["code" if rel.endswith(".py") else "doc"] += 1
        (held if held_out(rel) else train).append(text)
    random.Random(0).shuffle(held)
    val, test = held[: len(held) // 2][:1000], held[len(held) // 2 :][:1000]  # moitié chacun
    lib_train, lib_val = tokens(train), tokens(val)
    with open("dataset/code/test/bibliotheques.jsonl", "w", encoding="utf-8") as f:
        for text in test:
            f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")

    # mélange de la session 2 : bibliothèques 30 %, code GitHub étiqueté 45 %, anglais 25 %
    total = int(len(lib_train) / 0.30)
    code = cut(
        np.load(
            "dataset/code/pratiques_etendu.jsonl.train_rand2000.npy", mmap_mode="r"
        ),
        int(0.45 * total),
    )
    start, end = json.load(open("dataset/fr_en/pretrain_fr65.jsonl.parts.json"))["en"]
    english = cut(
        np.load("dataset/fr_en/pretrain_fr65.jsonl.train_rand2000.npy", mmap_mode="r")[
            start:end
        ],
        int(0.25 * total),
    )
    out = "dataset/code/session2.jsonl"
    np.save(f"{out}.train_rand2000.npy", np.concatenate([lib_train, code, english]))
    # validation : 1 000 fichiers des bibliothèques tenus à part, puis 1 000 documents de validation du code étiqueté
    code_val = first_docs(
        np.load("dataset/code/pratiques_etendu.jsonl.val_rand2000.npy"), 1000
    )
    code_groups = json.load(
        open("dataset/code/pratiques_etendu.jsonl.val_rand2000.langs.json")
    )[:1000]
    np.save(f"{out}.val_rand2000.npy", np.concatenate([lib_val, code_val]))
    json.dump(
        ["bibliotheques"] * len(val) + code_groups,
        open(f"{out}.val_rand2000.langs.json", "w"),
    )
    print(
        f"bibliothèques : {counts['code']} fichiers Python et {counts['doc']} pages de documentation gardés ; "
        f"{len(train)} pour l'entraînement ({len(lib_train) / 1e6:.0f}M tokens), {len(held)} tenus à part\n"
        f"mélange de la session 2 : bibliothèques {len(lib_train) / 1e6:.0f}M, code étiqueté {len(code) / 1e6:.0f}M, "
        f"anglais {len(english) / 1e6:.0f}M tokens ; validation {(len(lib_val) + len(code_val)) / 1e6:.1f}M tokens"
    )
