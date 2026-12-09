"""Étude 66 : bilan des chronométrages levier par levier (lancer_leviers.sh) et choix de la configuration de la remesure
de P2a par la règle de 18:09 (choix.txt) : total par mise à jour le plus bas, pic de la carte d'au plus 10 Gio.

    python bilan_leviers.py SORTIE.json

Une configuration sans fichier de résultat (run en échec, carte débordée) ne concourt pas.
"""

import glob
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")
PEAK_MAX_GIO = 10


def main():
    rows = []
    for path in sorted(glob.glob(f"{ROOT}/out/evals/etude66_debit_e20_*.json")):
        with open(path) as f:
            rows.append(json.load(f))
    fits = [r for r in rows if r["carte_max_Gio"] <= PEAK_MAX_GIO]
    best = min(fits, key=lambda r: r["total_s"]) if fits else None
    report = {"configurations": rows, "choix": None}
    if best:
        report["choix"] = (f"--recompute {best['recalcul']} --expert_compile {best['compilation']} "
                           f"--expert_int8 {int(best['produits'] == 'int8')}")
    for r in rows:
        name = f"r{r['recalcul']} {r['compilation']} {r['produits']}"
        print(f"{name:22s} total {r['total_s']:.2f} s ({r['tokens_par_s']:.0f} tokens/s) ; aller {r['aller_s']:.2f}, "
              f"retour {r['retour_s']:.2f}, optimiseurs {r['optimiseurs_s']:.2f}, frontière {r['frontiere_s']:.2f} ; "
              f"AdamW des experts {r.get('adamw_experts_s', 0):.2f} s ; carte {r['carte_max_Gio']:.2f} Gio", flush=True)
    print("choix :", report["choix"], flush=True)
    with open(sys.argv[1], "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    sys.path.append(os.path.join(ROOT, "trainer"))
    from evolution import track, tracker

    mlflow = tracker("minimind-bench-debit", "etude66-leviers-bilan", {"pic_max_Gio": PEAK_MAX_GIO},
                     {"etude": "66", "choix": report["choix"] or "aucune", "verdict": "lecture sans verdict"})
    for r in rows:
        tag = f"r{r['recalcul']}_{r['compilation']}_{r['produits']}"
        track(mlflow, "log_metrics", {f"{k}_{tag}": v for k, v in r.items() if isinstance(v, float)})
    track(mlflow, "end_run")


if __name__ == "__main__":
    main()
