"""
Corpus de post-entraînement « bonnes pratiques » de l'expert « développement » : les fichiers Python de corpus/code.py
(mêmes filtres, mêmes dépôts tenus à part), chacun précédé d'une ligne d'étiquettes calculées par analyse statique.
Aucun modèle enseignant. À l'usage, écrire en tête l'étiquette voulue demande le code qui la mérite (codes de contrôle).
Les paires « test + module testé » d'un même dépôt sont montrées dans l'ordre du TDD : le test d'abord.

Les fichiers que Python 3 ne sait pas lire (Python 2 surtout, 13 %) sont écartés : pas d'analyse, pas d'étiquette.
Limites connues : une paire se forme sur le nom des fichiers seulement, et dans 31 % des paires le test ne cite aucune
fonction ni classe du module retenu (noms passe-partout surtout : `config_flow.py`, `views.py`, `utils.py`) ; avec des
blocs pleins de 2 048 tokens, 24 % des tokens seulement ont la ligne d'étiquettes de leur document dans leur bloc.

Usage : python -m corpus.pratiques [--tokenizer dossier] [--out chemin.jsonl]
        → dataset/code/pratiques.jsonl.{train,val}_rand2000.npy (+ .val_rand2000.langs.json) et dataset/code/test/pratiques.jsonl
"""

import ast
import collections
import glob
import json
import os
import random
import re
import warnings

from .code import held_out, keep

TAGS = ("fonctions courtes", "documenté", "typé", "tests")
BRANCHES = (ast.If, ast.IfExp, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.TryStar)
TEST_NAME = re.compile(r"(?:test_(.+)|(.+)_test)\.py")


def branches(node):
    """Branchements sous `node` : if, for, while, try, opérateurs booléens, conditions de compréhension."""
    count = 0
    for n in ast.walk(node):
        if isinstance(n, ast.BoolOp):
            count += len(n.values) - 1
        elif isinstance(n, ast.comprehension):
            count += len(n.ifs)
        else:
            count += isinstance(n, BRANCHES)
    return count


def annotated(func):
    """Un argument ou le retour de la fonction porte une annotation."""
    args = [a for a in ast.walk(func.args) if isinstance(a, ast.arg)]
    return bool(func.returns) or any(a.annotation for a in args)


def practices(code):
    """Étiquettes que mérite un fichier, dans l'ordre de TAGS ; None si Python 3 ne sait pas le lire.
    - fonctions courtes : au moins une fonction, toutes d'au plus 30 lignes et 10 branchements ;
    - documenté : la moitié au moins des fonctions et classes publiques (nom sans `_` initial) ont une docstring ;
    - typé : la moitié au moins des fonctions ont une annotation (argument ou retour) ;
    - tests : des fonctions `test_*` ou une classe qui hérite de `TestCase`."""
    try:
        # une marque d'ordre des octets (BOM) ouvre 0,2 % des fichiers : Python la lit, ast.parse non
        nodes = list(ast.walk(ast.parse(code.removeprefix("\ufeff"))))
    except SyntaxError:
        return None
    funcs = [n for n in nodes if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    classes = [n for n in nodes if isinstance(n, ast.ClassDef)]
    public = [n for n in funcs + classes if not n.name.startswith("_")]
    long = [f for f in funcs if f.end_lineno - f.lineno >= 30 or branches(f) > 10]
    bases = [getattr(b, "attr", getattr(b, "id", "")) for c in classes for b in c.bases]
    merits = (
        funcs and not long,
        public and 2 * sum(bool(ast.get_docstring(n)) for n in public) >= len(public),
        funcs and 2 * sum(map(annotated, funcs)) >= len(funcs),
        any(f.name.startswith("test_") for f in funcs) or "TestCase" in bases,
    )
    return [tag for tag, merit in zip(TAGS, merits) if merit]


def header(tags):
    """Première ligne d'un document : les étiquettes du fichier, ou « aucune »."""
    return f"# pratiques : {' ; '.join(tags) or 'aucune'}\n"


def folders(path):
    """Noms des dossiers qui mènent à un fichier."""
    return set(os.path.dirname(path).split("/"))


def tdd_pairs(files):
    """Documents « test d'abord » d'un dépôt ({chemin: code}) : chaque test `test_X.py` ou `X_test.py`, puis le module
    `X.py`, peu importe le dossier. Entre plusieurs modules de ce nom : celui dont le dossier partage le plus de noms
    avec celui du test, puis le premier chemin dans l'ordre alphabétique."""
    modules = collections.defaultdict(list)
    for path in sorted(files):
        modules[os.path.basename(path)].append(path)
    docs = []
    for path in sorted(files):
        match = TEST_NAME.fullmatch(os.path.basename(path))
        name = match and (match[1] or match[2]) + ".py"
        if name in modules:
            module = max(modules[name], key=lambda m: len(folders(path) & folders(m)))
            test = header(["test d'abord"]) + files[path].rstrip()
            docs.append(f"{test}\n# --- code testé : {name} ---\n{files[module]}")
    return docs


if __name__ == "__main__":
    import argparse

    import numpy as np
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    # échappements douteux dans le code lu : sans cela, des milliers d'avertissements
    warnings.simplefilter("ignore", SyntaxWarning)
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", default="dataset/fr_en/tokenizer_fr65_16k", help="dataset/code/tokenizer_fr65_16k_code : vocabulaire étendu aux suites d'espaces (corpus/espaces.py)")
    parser.add_argument("--out", default="dataset/code/pratiques.jsonl")
    args = parser.parse_args()
    out = args.out
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    columns = ["code", "repo_name", "path", "license"]
    # dépôt → {chemin: (code, étiquettes)} des fichiers gardés et lisibles par Python 3
    repos, counts, seen, kept = {}, collections.Counter(), 0, 0
    for shard in sorted(
        glob.glob("dataset/code/brut/Python-all/partial-train/*.parquet")
    ):
        table = pq.read_table(shard, columns=columns).to_pydict()
        for code, repo, path, license in zip(*(table[c] for c in columns)):
            seen += 1
            if not keep(code, license):
                continue
            kept += 1
            tags = practices(code)
            if tags is not None:
                counts.update(tags or ["aucune"])
                repos.setdefault(repo, {})[path] = (code, tags)
        readable = sum(map(len, repos.values()))
        print(
            f"{os.path.basename(shard)} : {seen} fichiers lus, {kept} gardés, {readable} lisibles par Python 3",
            flush=True,
        )

    # documents (groupe, texte) ; groupe des paires sans apostrophe : MLflow la refuse dans un nom de mesure
    train, held = [], []
    for repo, files in repos.items():
        docs = [
            ("étiqueté" if tags else "aucune", header(tags) + code)
            for code, tags in files.values()
        ]
        pairs = tdd_pairs({path: code for path, (code, _) in files.items()})
        docs += [("test_d_abord", pair) for pair in pairs]
        # un dépôt va tout entier d'un seul côté, ses paires avec lui : aucune n'est à cheval sur les deux
        (held if held_out(repo) else train).extend(docs)
    del repos, table  # le code brut ne sert plus : mémoire rendue avant la tokenisation
    # validation et test : le même mélange de fichiers et de paires
    random.Random(0).shuffle(held)
    val, test = held[:2000], held[2000:3000]

    def tokens(docs):
        arrays = []
        for i in range(0, len(docs), 5000):
            texts = [text for _, text in docs[i : i + 5000]]
            arrays += [
                np.array([tok.bos_token_id] + x + [tok.eos_token_id], dtype=np.uint16)
                for x in tok(texts, add_special_tokens=False).input_ids
            ]
        return np.concatenate(arrays)

    def groups(docs):
        return dict(collections.Counter(group for group, _ in docs))

    train_tokens, val_tokens = tokens(train), tokens(val)
    np.save(f"{out}.train_rand2000.npy", train_tokens)
    np.save(f"{out}.val_rand2000.npy", val_tokens)
    json.dump([group for group, _ in val], open(f"{out}.val_rand2000.langs.json", "w"))
    os.makedirs("dataset/code/test", exist_ok=True)
    with open("dataset/code/test/pratiques.jsonl", "w", encoding="utf-8") as f:
        for _, text in test:
            f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
    shares = ", ".join(
        f"{tag} {counts[tag] / readable:.1%}" for tag in (*TAGS, "aucune")
    )
    print(
        f"{seen} fichiers lus, {kept} gardés, {readable} lisibles par Python 3 ({readable / kept:.1%})\n"
        f"étiquettes : {shares}\n"
        f"entraînement : {groups(train)}, {len(train_tokens) / 1e6:.0f}M tokens\n"
        f"tenus à part : {groups(held)} ; validation : {groups(val)}, {len(val_tokens) / 1e6:.1f}M tokens ; "
        f"test : {groups(test)}"
    )
