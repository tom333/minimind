"""Étude 65, lecture sans verdict : AdamW compilé, lancé dans un fil, bloque-t-il le fil principal (verrou de Python) ?

    CUDA_VISIBLE_DEVICES='' python verrou.py SORTIE.json

Une boucle Python compte ses tours tant qu'un fil travaille : un fil qui dort (référence, il rend le verrou), les noyaux
de model/creux.py (AdamW et requantification, compilés) sur 50M paramètres, puis des opérations ATen ordinaires. Les
débits sont rapportés à la durée réelle de chaque fil, pas à une fenêtre fixe.
"""

import json
import os
import sys
import threading
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
from model.creux import BF16, _adamw, _requant  # noqa: E402


def during(job):
    """Tours par seconde de la boucle du fil principal tant que job tourne dans un fil, et durée de job."""
    done = []
    thread = threading.Thread(target=lambda: done.append(job()))
    n, t = 0, time.perf_counter()
    thread.start()
    while thread.is_alive():
        n += 1
    elapsed = time.perf_counter() - t
    assert done, "le fil a échoué"
    return n / elapsed, elapsed


def main():
    torch.set_num_threads(4)
    p = torch.randn(50_000_000 // 1024, 1024) * 0.02
    g, m, v = (torch.zeros_like(p, dtype=BF16) for _ in range(3))
    q, s = torch.empty_like(p, dtype=torch.int8), torch.empty(p.size(0), 1)
    args = (torch.tensor(1.0), torch.tensor(0.0), torch.tensor(1.0))  # lr nul : rien ne bouge
    _adamw(p, g, m, v, *args)  # compilation hors mesure
    _requant(p, q, s)

    def compiled():
        for _ in range(20):
            _adamw(p, g, m, v, *args)
            _requant(p, q, s)

    def aten():
        for _ in range(20):
            p.add_(1.0).sub_(1.0)

    alone, _ = during(lambda: time.sleep(2.0))
    compiled_rate, compiled_s = during(compiled)
    aten_rate, aten_s = during(aten)
    report = {"tours_par_s_seule": alone, "part_pendant_compile": compiled_rate / alone, "duree_compile_s": compiled_s,
              "part_pendant_aten": aten_rate / alone, "duree_aten_s": aten_s}
    print(json.dumps(report, indent=1), flush=True)
    with open(sys.argv[1], "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
