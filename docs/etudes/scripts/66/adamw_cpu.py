"""Étude 66, levier 1, sans la carte : AdamW et requantification des experts, ancien noyau compilé contre noyau C.

    CUDA_VISIBLE_DEVICES='' python adamw_cpu.py SORTIE.json

Deux blocs du creux à 20 experts (200M paramètres, formes réelles). Pour chaque noyau :
- durée d'une mise à jour sur le processeur, rapportée aux 18 blocs ;
- vitesse d'une boucle Python du fil principal pendant que le calcul tourne dans un fil, rapportée à celle d'un fil
  qui dort.
L'ancien noyau est celui de model/creux.py au commit 071a158.
"""

import json
import os
import statistics
import sys
import threading
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
from model.creux import B1, B2, BF16, adamw_requant


@torch.compile(dynamic=False)
def _adamw(p, g, m, v, decay, step_size, bc2_sqrt):  # model/creux.py au commit 071a158
    gf = g.float()
    m32 = m.float() * B1 + gf * (1 - B1)
    v32 = v.float() * B2 + gf * gf * (1 - B2)
    p.mul_(decay).add_(-step_size * m32 / (v32.sqrt() / bc2_sqrt + 1e-8))
    m.copy_(m32.to(BF16))
    v.copy_(v32.to(BF16))


@torch.compile(dynamic=False)
def _requant(w, q, s):  # model/creux.py au commit 071a158
    scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127
    q.copy_((w / scale).round().clamp(-127, 127).to(torch.int8))
    s.copy_(scale)


def during(job):
    """Tours par seconde de la boucle du fil principal tant que job tourne dans un fil."""
    done = []
    thread = threading.Thread(target=lambda: done.append(job()))
    n, t = 0, time.perf_counter()
    thread.start()
    while thread.is_alive():
        n += 1
    elapsed = time.perf_counter() - t
    assert done, "le fil a échoué"
    return n / elapsed


def main():
    torch.set_num_threads(4)  # comme l'ancien Creux : ses noyaux compilés prenaient ce nombre de fils
    state = []
    for shape in [(20 * 3264, 1024), (20 * 1024, 1632)] * 2:  # gate+up puis down, deux blocs
        p, g = torch.randn(shape) * 0.02, (torch.randn(shape) * 1e-3).to(BF16)
        m, v = torch.zeros(shape, dtype=BF16), torch.zeros(shape, dtype=BF16)
        state.append((p, g, m, v, torch.empty(shape, dtype=torch.int8), torch.empty(shape[0], 1)))
    lr = 6e-4
    decay, step, bc2 = 1 - lr * 0.1, lr / (1 - B1), (1 - B2) ** 0.5
    scalars = [torch.tensor(x) for x in (decay, step, bc2)]

    def compiled():
        for p, g, m, v, q, s in state:
            _adamw(p, g, m, v, *scalars)
            _requant(p, q, s)

    def in_c(threads):
        def run():
            for p, g, m, v, q, s in state:
                adamw_requant(p, g, m, v, q, s, decay, step, bc2, threads)

        return run

    compiled()  # compilation hors mesure
    in_c(4)()
    alone = during(lambda: time.sleep(2.0))
    report = {"parametres_M": sum(s[0].numel() for s in state) / 1e6}
    for name, job in [("compile_4_fils", compiled), ("c_4_fils", in_c(4)), ("c_5_fils", in_c(5)), ("c_6_fils", in_c(6))]:
        times = []
        for _ in range(5):
            t = time.perf_counter()
            job()
            times.append(time.perf_counter() - t)
        share = during(lambda job=job: [job() for _ in range(5)]) / alone
        report[name] = {"s_par_mise_a_jour_18_blocs": statistics.median(times) * 9, "part_boucle_principale": share}
        print(name, report[name], flush=True)
    with open(sys.argv[1], "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "trainer"))
    from evolution import track, tracker

    mlflow = tracker("minimind-bench-debit", "etude66-adamw-cpu", {"parametres_M": report["parametres_M"]},
                     {"etude": "66", "verdict": "mesure du levier 1, sans seuil"})
    track(mlflow, "log_metrics", {f"{k}_{name}": v for name, r in report.items() if isinstance(r, dict) for k, v in r.items()})
    track(mlflow, "end_run")


if __name__ == "__main__":
    main()
