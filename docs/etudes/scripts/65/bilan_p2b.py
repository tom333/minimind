"""Étude 65, P2b — bilan du test creux / dense (règles : choix.txt).

    python bilan_p2b.py DOSSIER SORTIE.json [ÉTUDE]        (ÉTUDE : 65 par défaut, 66 pour le creux optimisé)

Lit les journaux horodatés de lancer_p2b.sh. Pour chaque run : courbe de val_loss en fonction du temps de calcul
d'entraînement (évaluations retirées : chacune dure de la ligne du pas qui la précède à la ligne de sa val_loss), débit
en régime, mémoire. Règle : GO si la val_loss finale du creux est inférieure ou égale à celle du dense ; un écart de
moins de 0,012 est dit « dans le bruit », sans changer le verdict. Un run sans évaluation finale : pas de verdict.
"""

import json
import os
import re
import sys

RUNS = {"p2b-creux": 20_480, "p2b-dense": 4_096}  # tokens par pas
BRUIT = 0.012


def read(path, tokens):
    steps, curve, out = [], [], {}
    for line in open(path, encoding="utf-8"):
        stamp, _, text = line.rstrip("\n").partition(" ")
        t = float(stamp)
        if m := re.search(r"\((\d+)/\d+\), loss: ([\d.]+)", text):
            steps.append((int(m[1]), t))
        elif m := re.search(r"step (\d+): val_loss ([\d.]+)", text):  # l'évaluation suit la ligne de son pas
            curve.append({"pas": int(m[1]), "val_loss": float(m[2]), "debut": steps[-1][1], "fin": t})
        elif m := re.search(r"mémoire max de la carte : ([\d.]+)", text):
            out["carte_max_Gio"] = float(m[1])
        elif m := re.search(r"Maximum resident set size \(kbytes\): (\d+)", text):
            out["ram_max_Go"] = int(m[1]) * 1024 / 1e9
        elif m := re.search(r"creux : ([\d.]+)% de tokens en surnombre, expert le plus chargé ×([\d.]+)", text):
            out["surnombre_pct"], out["charge_max"] = float(m[1]), float(m[2])
        elif "arrêt programmé" in text:  # coupé par --max_hours : cosinus inachevé, sans évaluation finale
            out["erreur"] = "run coupé par max_hours : pas d'évaluation finale"
    if "erreur" in out or not curve or "carte_max_Gio" not in out:
        out.setdefault("erreur", "run non fini : pas d'évaluation finale")
        return out
    (k0, t0), (k1, t1) = steps[0], steps[-1]
    between = sum(p["fin"] - p["debut"] for p in curve if t0 <= p["debut"] and p["fin"] <= t1)
    out["tokens_par_s"] = (k1 - k0) * tokens / (t1 - t0 - between)
    out["evaluations_s"] = sum(p["fin"] - p["debut"] for p in curve)
    for point in curve:  # heures de calcul d'entraînement au moment de l'évaluation, au débit en régime
        point["heures"] = point["pas"] * tokens / out["tokens_par_s"] / 3600
    out["courbe"] = [{k: p[k] for k in ("pas", "heures", "val_loss")} for p in curve]
    out["val_loss_finale"] = curve[-1]["val_loss"]
    out["tokens"] = curve[-1]["pas"] * tokens
    out["heures_de_calcul"] = curve[-1]["heures"]
    return out


def main():
    folder, out_path = sys.argv[1], sys.argv[2]
    study = sys.argv[3] if len(sys.argv) > 3 else "65"
    report = {name: read(f"{folder}/{name}.log", tokens) for name, tokens in RUNS.items() if os.path.exists(f"{folder}/{name}.log")}
    creux, dense = report.get("p2b-creux", {}), report.get("p2b-dense", {})
    if "val_loss_finale" in creux and "val_loss_finale" in dense:
        gap = creux["val_loss_finale"] - dense["val_loss_finale"]
        verdict = "GO" if gap <= 0 else "NO-GO"
        report["ecart_creux_moins_dense"] = gap
        report["verdict"] = verdict + (" (dans le bruit)" if abs(gap) < BRUIT else "")
        near = min(dense["courbe"], key=lambda p: abs(p["heures"] - 1.5))  # sans verdict : le dense à 1 h 30
        report["dense_vers_1h30"] = near
    else:
        report["verdict"] = "pas de verdict : un des deux runs n'a pas fini"
    print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)
    with open(out_path, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "trainer"))
    from evolution import track, tracker

    mlflow = tracker("minimind-pretrain", f"etude{study}-p2b-bilan", {"bruit": BRUIT}, {"etude": study, "verdict": report["verdict"]})
    track(mlflow, "log_metrics", {f"{k}_{name}": v for name, r in report.items() if isinstance(r, dict) for k, v in r.items() if isinstance(v, float)})
    track(mlflow, "end_run")


if __name__ == "__main__":
    main()
