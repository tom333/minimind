"""Étude 61, règle 3 de choix.txt : comment le diagnostic (et la recherche) lisent les énoncés de plus de 1 792 tokens.
Le génome RoPE de l'étude 60 (out/evolution/rope_s1_meilleur.json) si son verdict V1 est « oui » (il lit loin mieux que
la fenêtre courte) et si V4 (bogues longs, contre l'expert qui ne lit que les 1 792 derniers tokens) ne montre pas de
recul (p < 0,05 avec plus de pertes) ; sinon, la fenêtre des 1 792 derniers tokens. Première ligne : les options de
trainer/fusion_bogues.py ; deuxième : la raison.

    python docs/etudes/scripts/61/lecture_longue.py      (lit out/evals/rope_bilan.json, de docs/etudes/scripts/60/bilan.py)
"""

import json
import os

ROOT = "/data/projets/perso/minimind"
BILAN = os.environ.get("ROPE_BILAN", os.path.join(ROOT, "out", "evals", "rope_bilan.json"))
GENOME = os.path.join(ROOT, "out", "evolution", "rope_s1_meilleur.json")
WINDOW = 1792


def choose(report):
    """(options, raison) d'après le rapport de l'étude 60 (None : bilan absent)."""
    if not report:
        return f"--window {WINDOW}", "fenêtre : bilan de l'étude 60 absent"
    v1 = next((v for k, v in report.get("verdict", {}).items() if k.startswith("V1")), None)
    longs = report.get("bogues", {}).get("longs", {})
    duel = longs.get("face à face", {}).get("meilleur contre fenetre") if isinstance(longs, dict) else None
    back = duel is not None and duel["p"] < 0.05 and duel["perdus"] > duel["gagnés"]
    v4 = "V4 absent" if duel is None else f"V4 : {duel['gagnés']} gagnés, {duel['perdus']} perdus, p = {duel['p']:.3f}"
    if v1 is True and not back:
        return f"--rope {GENOME}", f"génome de l'étude 60 : V1 oui ; {v4}, pas de recul"
    return f"--window {WINDOW}", f"fenêtre : V1 {'oui' if v1 is True else 'non' if v1 is False else 'absent'} ; {v4}" + (" : recul" if back else "")


if __name__ == "__main__":
    report = json.load(open(BILAN, encoding="utf-8")) if os.path.exists(BILAN) else None
    print("\n".join(choose(report)))
