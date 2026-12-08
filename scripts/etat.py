#!/usr/bin/env python3
"""État des runs en cours : une ligne par journal actif de out/, puis l'état de la carte.

Usage : scripts/etat.py [minutes]   (journaux écrits depuis moins de 15 min par défaut)

Journal d'entraînement (train_pretrain.py) : pas / total, loss, dernière val_loss, fin estimée (valable pour un
run d'une seule epoch, le cas de toutes nos études).
Autre journal (lanceur d'étude…) : sa dernière ligne.
Pour attendre une fin de run, surveiller cette sortie plutôt que relire les journaux.
"""

import re
import subprocess
import sys
import time
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "out"
TOTAL = re.compile(r"total_steps: (\d+)")
PAS = re.compile(r"\((\d+)/(\d+)\), loss: ([\d.]+).*epoch_time: ([\d.]+)min")
VAL = re.compile(r"step (\d+): val_loss ([\d.]+)")
VRAM_LIBRE = 1500  # MiB : seuil de lancement (veilles de LocalAI)


def ligne_journal(path):
    text = path.read_text(errors="replace")
    age = (time.time() - path.stat().st_mtime) / 60
    nom = path.relative_to(OUT)
    pas = PAS.findall(text)
    if not pas:
        derniere = next((x for x in reversed(text.splitlines()) if x.strip()), "")
        return f"{nom} (écrit il y a {age:.0f} min) : {derniere[:160]}"
    step, iters, loss, eta = pas[-1]
    step, iters, eta = int(step), int(iters), float(eta)
    total = TOTAL.findall(text)
    fin = int(total[-1]) if total else iters
    # epoch_time vaut pour l'epoch entière ; le run s'arrête à total_steps
    reste_h = eta * (fin - step) / max(iters - step, 1) / 60
    val = VAL.findall(text)
    val_txt = f", val_loss {val[-1][1]} (pas {val[-1][0]})" if val else ""
    return f"{nom} : pas {step}/{fin} ({step / fin:.0%}), loss {loss}{val_txt}, fin dans ~{reste_h:.1f} h (écrit il y a {age:.0f} min)"


def commande(cmd):
    """Sortie de la commande, ou une ligne « (… en erreur : …) » : jamais un vide qui passerait pour « rien »."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    except OSError as e:
        return f"({cmd[0]} indisponible : {e.strerror})"
    except subprocess.TimeoutExpired:
        return f"({cmd[0]} sans réponse en 20 s)"
    if r.returncode != 0:
        return f"({cmd[0]} en erreur : {r.stderr.strip()[:100]})"
    return r.stdout.strip()


def main():
    minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 15
    limite = time.time() - minutes * 60
    journaux = sorted(p for p in OUT.rglob("*.log") if p.stat().st_mtime > limite)
    for p in journaux:
        print(ligne_journal(p))
    if not journaux:
        print(f"aucun journal écrit dans out/ depuis {minutes:.0f} min")

    carte = commande(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"])
    if carte[:1].isdigit():
        used, total, util = (x.strip() for x in carte.split(","))
        verdict = "libre pour un lancement" if int(used) < VRAM_LIBRE else "occupée"
        print(f"carte : {used} / {total} MiB, calcul {util} % : {verdict} (seuil {VRAM_LIBRE} MiB)")
    else:
        print(f"carte : {carte}")
    procs = commande(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"])
    for x in procs.splitlines():
        print(f"  {x}")
    pods = commande(["kubectl", "-n", "dagster", "get", "pods", "--no-headers"])
    if pods.startswith("("):
        print(f"dagster : {pods}")
        return
    runs = [x.split() for x in pods.splitlines()]
    runs = [c for c in runs if len(c) >= 5 and c[0].startswith("dagster-run-") and c[2] == "Running"]
    for c in runs:
        print(f"dagster : run {c[0]} en cours depuis {c[4]}")
    if not runs:
        print("dagster : aucun run en cours")


if __name__ == "__main__":
    main()
