"""
Lire loin (étude 59, accord de l'utilisateur du 7 décembre 2026) : de vrais fichiers Python du corpus local, longs de
--length tokens au moins (8 192 d'abord), pour juger si un modèle se sert du contexte lointain sans réentraînement
(gènes de RoPE, à la manière de LongRoPE). De chaque fichier, les --length premiers tokens (tokenizer de l'expert code,
sans BOS) ; sont notés les tokens des noms (variables, fonctions, classes, attributs) écrits dans les 1 024 derniers
tokens, quand ce nom apparaît plus haut que la fenêtre des 2 048 derniers tokens (la longueur d'entraînement de
l'expert) et nulle part dans cette fenêtre avant lui : avec ces 2 048 tokens seuls, rien ne permet de le deviner ; avec
le fichier entier, si. Les noms courants (présents dans plus de 1 % des extraits : append, text, format…) ne sont pas
notés : ils se devinent sans contexte.
Mesure (ailleurs) : perte moyenne sur ces tokens, contexte entier contre les 2 048 derniers tokens seuls (plus bas =
mieux). Un fichier est gardé s'il a 16 tokens notés au moins, de 4 noms distincts au moins.

Usage : python -m corpus.lire_loin --files 0-79 --count 600     → dataset/code/voir/lire_loin.jsonl (sélection)
        python -m corpus.lire_loin --files 80-89 --count 300    → dataset/bancs/lire_loin.jsonl (mesure, sans les
                                                                  extraits dont les 2 048 premiers tokens sont déjà
                                                                  côté sélection : copies d'un fichier d'un dépôt à
                                                                  l'autre)
"""

import bisect
import builtins
import re
from array import array
import hashlib
import io
import json
import keyword
import os
import tokenize
import warnings

from corpus.modules import files

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WINDOW, TAIL = 2048, 1024  # fenêtre d'entraînement de l'expert ; tokens notés en fin d'extrait
COMMON = set(keyword.kwlist) | set(keyword.softkwlist) | set(dir(builtins)) | {"self", "cls"}


def names(text):
    """(début, fin, nom) en caractères pour chaque nom du code ; None si tokenize refuse le texte."""
    starts = [0]
    for line in text.split("\n"):
        starts.append(starts[-1] + len(line) + 1)
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, SyntaxError):
        return None
    return [(starts[t.start[0] - 1] + t.start[1], starts[t.end[0] - 1] + t.end[1], t.string) for t in toks if t.type == tokenize.NAME and t.string not in COMMON]


def spans(text, offsets, length):
    """Les noms à noter : [premier token, dernier token, nom] dans les `length` premiers tokens, et tous les noms de
    l'extrait (pour écarter ensuite les noms courants). Un nom est noté s'il est écrit dans les TAIL derniers tokens,
    s'il apparaît dans le code au-dessus de la fenêtre des WINDOW derniers tokens, et si la fenêtre ne le contient pas
    avant lui, en mot entier, ni dans le code, ni dans une chaîne, ni dans un commentaire."""
    found = names(text)
    if found is None:
        return [], set()
    begins = [a for a, _ in offsets[:length]]
    token_of = lambda char: bisect.bisect_right(begins, char) - 1  # noqa: E731
    end, window, tail = offsets[length - 1][1], offsets[length - WINDOW][0], offsets[length - TAIL][0]  # en caractères
    out, far, vocab = [], set(), set()
    for a, b, name in found:
        if b > end:
            break
        vocab.add(name)
        if a < window:
            far.add(name)
        elif a >= tail and name in far and not re.search(rf"\b{re.escape(name)}\b", text[window:a]):
            out.append([token_of(a), token_of(b - 1), name])
    return out, vocab


def scan(job):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    path, columns, length = job
    warnings.simplefilter("ignore")
    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "dataset", "code", "tokenizer_fr65_16k_code"))
    table, out = pq.read_table(path, columns=columns), []
    for row, values in enumerate(zip(*(table.column(c).to_pylist() for c in columns))):
        meta = dict(zip(columns, values))
        text = meta.pop("code").replace("\r\n", "\n").replace("\r", "\n")
        if len(text) < 2 * length or "\x00" in text:  # bien trop court pour `length` tokens, ou illisible par tokenize
            continue
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        if len(enc.input_ids) < length:
            continue
        found, vocab = spans(text, enc.offset_mapping, length)
        if sum(b - a + 1 for a, b, _ in found) >= 16:
            out.append({"ids": array("H", enc.input_ids[:length]), "spans": found, "vocab": vocab, "tokens": len(enc.input_ids), "md5": hashlib.md5(text.encode()).hexdigest()} | meta | {"file": os.path.basename(path), "row": row})
    return out


if __name__ == "__main__":
    import argparse
    import random
    from multiprocessing import Pool

    parser = argparse.ArgumentParser()
    parser.add_argument("--files", default="80-239")
    parser.add_argument("--count", type=int, default=300, help="fichiers gardés au plus (tirés au hasard)")
    parser.add_argument("--length", type=int, default=8192, help="longueur des extraits en tokens")
    parser.add_argument("--processes", type=int, default=3)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    paths = files(args.files)
    jobs = [(p, ["code", "repo_name", "path"] + (["license"] if "complet" in p else []), args.length) for p in paths]
    with Pool(args.processes) as pool:
        found = [r for part in pool.imap(scan, jobs) for r in part]
    unique = {}
    for r in found:  # un fichier recopié d'un dépôt à l'autre ne compte qu'une fois
        unique.setdefault(r.pop("md5"), r)
    rows = list(unique.values())
    selection = int(args.files.split("-")[0]) < 80  # corpus/modules.py:files : sous 80, les parquets d'entraînement
    chosen = os.path.join(ROOT, "dataset", "code", "voir", "lire_loin.jsonl")
    if not selection and os.path.exists(chosen):
        seen = {hashlib.md5(json.dumps(json.loads(line)["ids"][:WINDOW]).encode()).hexdigest() for line in open(chosen, encoding="utf-8")}
        rows = [r for r in rows if hashlib.md5(json.dumps(r["ids"][:WINDOW].tolist()).encode()).hexdigest() not in seen]
    df = {}
    for r in rows:
        for name in r.pop("vocab"):
            df[name] = df.get(name, 0) + 1
    common = {name for name, n in df.items() if n > 0.01 * len(rows)}
    for r in rows:
        r["spans"] = [s for s in r["spans"] if s[2] not in common]
        r["scored"] = sorted({i for a, b, _ in r["spans"] for i in range(a, b + 1)})
        r["names"] = len({s[2] for s in r["spans"]})
    rows = [r for r in rows if len(r["scored"]) >= 16 and r["names"] >= 4]
    random.Random(0).shuffle(rows)
    rows = rows[: args.count]
    out = args.out or os.path.join(ROOT, "dataset", *(("code", "voir") if selection else ("bancs",)), "lire_loin.jsonl")
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r | {"ids": r["ids"].tolist()}, ensure_ascii=False) + "\n")
    counts = sorted(len(r["scored"]) for r in rows)
    print(f"{len(paths)} fichiers : {len(found)} extraits de {args.length} tokens, {len(unique)} distincts, {len(common)} noms courants écartés, {len(rows)} gardés ; tokens notés par extrait : médiane {counts[len(counts) // 2] if counts else 0} → {out}", flush=True)
