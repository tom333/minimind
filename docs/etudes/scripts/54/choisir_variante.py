"""Étude 54 : choix de la variante de B sur le banc maison, par la règle écrite dans choix.txt (nuit du 6 au 7
décembre) : le plus grand écart gagnés − perdus de l'union à 22 contre 21 candidats ordinaires (plafond, hors fuite),
puis le plus de « premier B 11 » hors fuite, puis le moins de secondes par réponse. Écrit le suffixe retenu dans
out/nuit/variante.txt.

    python choisir_variante.py rag2 rag1 spread1
"""

import json
import os
import sys

ROOT = "/data/projets/perso/minimind"


def key(suffix):
    r = json.load(open(os.path.join(ROOT, "out", "evals", f"{suffix}_comparaison_corpus.json"), encoding="utf-8"))["corpus"]
    union = r["hors fuite"]["plafond union 22 contre plafond ordinaire 21"]
    return (union["gagnés"] - union["perdus"], r["hors fuite"]["premier B 11"], -r["secondes par réponse B"])


variants = [s for s in sys.argv[1:] if os.path.exists(os.path.join(ROOT, "out", "evals", f"{s}_comparaison_corpus.json"))]
for s in variants:
    print(s, key(s))
best = max(variants, key=key)
open(os.path.join(ROOT, "out", "nuit", "variante.txt"), "w").write(best + "\n")
print("retenue :", best)
