"""
Vocabulaire étendu pour le code. Notre tokenizer, appris sur de la prose, écrit une indentation de 8 espaces en
8 tokens : 34 % des tokens d'un fichier Python sont des espaces isolés. On lui ajoute un token par suite de 2 à
32 espaces. Tous les autres tokens gardent leur numéro : un texte sans suite d'espaces se découpe comme avant, et un
modèle déjà entraîné n'a que ces nouvelles lignes d'embedding à apprendre.

Usage : python -m corpus.espaces → dataset/code/tokenizer_fr65_16k_code
"""

from tokenizers import AddedToken
from transformers import AutoTokenizer

BASE, OUT, LONGEST = "dataset/fr_en/tokenizer_fr65_16k", "dataset/code/tokenizer_fr65_16k_code", 32


def extended(base=BASE):
    """Le tokenizer de base, plus un token par suite de 2 à LONGEST espaces (la plus longue est préférée)."""
    tok = AutoTokenizer.from_pretrained(base)
    tok.add_tokens([AddedToken(" " * n, normalized=False) for n in range(LONGEST, 1, -1)])
    return tok


if __name__ == "__main__":
    import json

    base, tok = AutoTokenizer.from_pretrained(BASE), extended()
    tok.save_pretrained(OUT)
    code = [json.loads(line)["text"] for line in open("dataset/code/test/python.jsonl", encoding="utf-8")][:400]
    prose = [json.loads(line)["text"] for line in open("dataset/fr_en/test/web_fr_courant.jsonl", encoding="utf-8")][:400]
    before, after = base(code, add_special_tokens=False).input_ids, tok(code, add_special_tokens=False).input_ids
    chars = sum(map(len, code))
    exact = sum(tok.decode(ids) == text for ids, text in zip(after, code))
    same = sum(a == b for a, b in zip(base(prose, add_special_tokens=False).input_ids, tok(prose, add_special_tokens=False).input_ids))
    print(f"vocabulaire : {len(base)} → {len(tok)} tokens")
    print(f"code ({len(code)} fichiers) : {sum(map(len, before))} → {sum(map(len, after))} tokens "
          f"({100 * (sum(map(len, after)) / sum(map(len, before)) - 1):+.0f} %), {chars / sum(map(len, before)):.2f} → {chars / sum(map(len, after)):.2f} caractères par token")
    print(f"code relu à l'identique après décodage : {exact} fichiers sur {len(code)}")
    print(f"prose découpée comme avant : {same} documents sur {len(prose)}")
