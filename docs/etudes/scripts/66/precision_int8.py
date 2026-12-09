"""Étude 66, levier 2 : valeurs lues par le test tests/test_creux.py::test_experts_int8_aussi_precis_que_le_coeur.
Écarts relatifs au bfloat16 des produits int8 des experts et du FFN int8 du cœur, mêmes poids, mêmes entrées.

    python precision_int8.py SORTIE.json
"""

import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")
NAMES = ["sortie", "grad_entree", "grad_gate_up", "grad_down"]


def main():
    sys.path.insert(0, ROOT)
    from tests.test_creux import ecarts_int8

    got, core = ecarts_int8()
    report = {n: {"experts_int8": g, "coeur_int8": c, "rapport": g / c} for n, g, c in zip(NAMES, got, core)}
    for n, r in report.items():
        print(f"{n:13s} experts {r['experts_int8']:.4f} ; cœur {r['coeur_int8']:.4f} ; rapport {r['rapport']:.2f}",
              flush=True)
    with open(sys.argv[1], "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    sys.path.append(os.path.join(ROOT, "trainer"))
    from evolution import track, tracker

    mlflow = tracker("minimind-bench-debit", "etude66-precision-int8", {"tolerance": 1.25},
                     {"etude": "66", "verdict": "lecture des valeurs du test"})
    track(mlflow, "log_metrics", {f"{k}_{n}": v for n, r in report.items() for k, v in r.items()})
    track(mlflow, "end_run")


if __name__ == "__main__":
    main()
