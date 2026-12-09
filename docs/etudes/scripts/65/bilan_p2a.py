"""Étude 65, P2a — bilan des passes de débit (règles : choix.txt).

    python bilan_p2a.py DOSSIER SORTIE.json [ÉTUDE]        (ÉTUDE : 65 par défaut, 66 pour la remesure)

Lit les journaux horodatés de lancer_p2a.sh. Débit = tokens d'entraînement par seconde entre la fin de la 10e mise à
jour et la fin de la dernière (40e) : compilation et mise en route exclues. Applique la règle : sous 5 000 tokens/s, une
variante est abandonnée ; E = 20 va en P2b s'il passe, sinon E = 10 s'il passe, sinon pas de P2b.
"""

import json
import os
import re
import sys

PASSES = {  # tokens par pas, pas qui clôt la 10e mise à jour
    "p2a-creux20": (20_480, 10),
    "p2a-creux10": (20_480, 10),
    "p2a-dense": (4_096, 50),
}
SEUIL = 5_000


def read(path, tokens, first):
    ends, out = {}, {}
    for line in open(path, encoding="utf-8"):
        stamp, _, text = line.rstrip("\n").partition(" ")
        if m := re.search(r"\((\d+)/\d+\), loss: ([\d.]+)", text):
            ends[int(m[1])] = float(stamp)
            out["loss_derniere"] = float(m[2])
        elif m := re.search(r"mémoire max de la carte : ([\d.]+)", text):
            out["carte_max_Gio"] = float(m[1])
        elif m := re.search(r"Maximum resident set size \(kbytes\): (\d+)", text):
            out["ram_max_Go"] = int(m[1]) * 1024 / 1e9
        elif m := re.search(r"creux : ([\d.]+)% de tokens en surnombre, expert le plus chargé ×([\d.]+)", text):
            out["surnombre_pct"], out["charge_max"] = float(m[1]), float(m[2])
        elif m := re.search(r"val_loss ([\d.]+)", text):
            out["val_loss_fin"] = float(m[1])
    if first not in ends or max(ends) <= first:
        out["erreur"] = "journal incomplet : la 10e ou la dernière mise à jour manque"
        return out
    last = max(ends)
    out["tokens_par_s"] = (last - first) * tokens / (ends[last] - ends[first])
    return out


def main():
    folder, out_path = sys.argv[1], sys.argv[2]
    study = sys.argv[3] if len(sys.argv) > 3 else "65"
    report = {name: read(f"{folder}/{name}.log", *args) for name, args in PASSES.items() if os.path.exists(f"{folder}/{name}.log")}
    passes = [e for e in ("p2a-creux20", "p2a-creux10") if report.get(e, {}).get("tokens_par_s", 0) >= SEUIL]
    report["verdict"] = f"P2b avec {passes[0]}" if passes else "aucune variante à 5 000 tokens/s ou plus : pas de P2b"
    print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)
    with open(out_path, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "trainer"))
    from evolution import track, tracker

    mlflow = tracker("minimind-bench-debit", f"etude{study}-p2a-bilan", {"seuil_tokens_par_s": SEUIL},
                     {"etude": study, "verdict": report["verdict"]})
    track(mlflow, "log_metrics", {f"{k}_{name}": v for name, r in report.items() if isinstance(r, dict) for k, v in r.items() if isinstance(v, float)})
    track(mlflow, "end_run")


if __name__ == "__main__":
    main()
