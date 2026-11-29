"""
Étend le vocabulaire d'un modèle MiniMind déjà entraîné aux tokens ajoutés par corpus/espaces.py (suites de 2 à 32
espaces). Les anciens tokens gardent leur numéro ; chaque nouveau token reçoit une ligne d'embedding (et de tête de
sortie, qui lui est liée), initialisée à la moyenne des embeddings des tokens qui l'écrivaient avant.

Usage : cd trainer && python etendre_vocab.py ancien_1024.pth nouveau_1024.pth
"""

import argparse

import torch
from transformers import AutoTokenizer


def extend(weights, base, extended):
    """Poids (dictionnaire) au vocabulaire `base` → mêmes poids au vocabulaire `extended`, qui le prolonge."""
    emb = weights["model.embed_tokens.weight"]
    assert emb.size(0) == len(base), (
        f"les poids ont {emb.size(0)} tokens, le tokenizer de base {len(base)}"
    )
    assert all(
        extended.convert_ids_to_tokens(i) == base.convert_ids_to_tokens(i)
        for i in range(len(base))
    )
    rows = [
        emb[base(extended.decode([i]), add_special_tokens=False).input_ids]
        .float()
        .mean(0)
        for i in range(len(base), len(extended))
    ]
    emb = torch.cat([emb, torch.stack(rows).to(emb.dtype)])
    return {**weights, "model.embed_tokens.weight": emb, "lm_head.weight": emb.clone()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("target")
    parser.add_argument("--base", default="../dataset/fr_en/tokenizer_fr65_16k")
    parser.add_argument("--extended", default="../dataset/code/tokenizer_fr65_16k_code")
    args = parser.parse_args()
    weights = extend(
        torch.load(args.source, map_location="cpu"),
        AutoTokenizer.from_pretrained(args.base),
        AutoTokenizer.from_pretrained(args.extended),
    )
    torch.save(weights, args.target)
    print(f"{args.target} : vocabulaire de {weights['lm_head.weight'].size(0)} tokens")
