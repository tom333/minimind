"""Étude 54, dimensionnement : la requête réaliste (nom3 ou brouillon) à mesurer sur les bancs publics, choisie sur le
banc maison seulement, par la règle écrite dans choix.txt avant les mesures : elle doit battre la requête ordinaire sur
« premier » à 11 candidats (test du signe, p < 0,05, hors fuite) ; s'il y en a deux, le plus grand écart gagnés −
perdus, nom3 à égalité. Écrit out/nuit/requete.txt (« aucune » sinon).

    python choisir_requete.py
"""

import json
import os
import time

ROOT = "/data/projets/perso/minimind"
kept, notes = [], []
for n, query in enumerate(("nom3", "brouillon")):
    path = os.path.join(ROOT, "out", "evals", f"unions_spread1_{query}_contre_spread1_corpus.json")
    if not os.path.exists(path):
        notes.append(f"{query} : pas mesurée")
        continue
    v = json.load(open(path, encoding="utf-8"))["somme"][f"premier : spread1_{query} contre spread1, 11 candidats"]
    notes.append(f"{query} : {v['gagnés']} gagnés, {v['perdus']} perdus, p = {v['p']:.3f}")
    if v["gagnés"] > v["perdus"] and v["p"] < 0.05:
        kept.append((v["gagnés"] - v["perdus"], -n, query))
choice = max(kept)[2] if kept else "aucune"
line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} requête retenue sur le banc maison : {choice} ({' ; '.join(notes)})"
open(os.path.join(ROOT, "out", "nuit", "requete.txt"), "w", encoding="utf-8").write(choice + "\n")
open(os.path.join(ROOT, "out", "nuit", "requete_choix.txt"), "a", encoding="utf-8").write(line + "\n")
print(line)
