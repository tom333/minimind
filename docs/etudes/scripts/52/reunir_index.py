"""Réunit des index de fonctions (dataset/code/voir/fonctions*.jsonl) en un seul fichier, sans doublon (même en-tête
et même corps), dans l'ordre donné. Usage : python -I reunir_index.py sortie.jsonl index1.jsonl index2.jsonl …"""
import json
import sys

seen, kept = set(), []
for path in sys.argv[2:]:
    for line in open(path, encoding="utf-8"):
        f = json.loads(line)
        key = f["head"] + "\n".join(f["body"])
        if key not in seen:
            seen.add(key)
            kept.append(line)
open(sys.argv[1], "w", encoding="utf-8").writelines(kept)
print(len(kept), "fonctions distinctes")
