"""Étude 64, P0.a — mise à jour des experts du 2 Md creux sur le processeur (règles : choix.txt).

    CUDA_VISIBLE_DEVICES='' python adamw_cpu.py FILS SORTIE.json      (ETUDE64_ESSAI=1 : tailles minuscules, sans MLflow)

Les experts sont rangés en deux matrices : les gate et up de tous les experts (2 × 1 632 lignes de 1 024 par expert)
et les down (1 024 lignes de 1 632). Une mise à jour = AdamW, puis requantification int8 par ligne (échelle = valeur
absolue maximale / 127). Variantes : F32 (torch.optim.AdamW fusionné, tout en float32) et C10 (maîtres float32,
gradients, m et v en bfloat16, boucle compilée par torch.compile). Sans carte, le tampon int8 n'est pas épinglé :
écrire dans une mémoire épinglée coûte autant au processeur.
"""

import json
import os
import statistics
import sys
import time

import torch

EXPERT = 3 * 1632 * 1024  # paramètres d'un expert : gate, up, down
N_EXPERTS, LAYERS = 360, 18
FULL = N_EXPERTS * EXPERT
T = 20_480 / 9_000  # temps de carte par mise à jour (choix.txt)
BYTES = {"F32": 17, "C10": 11}  # octets par paramètre, copie int8 comprise
TABLE_GB, MARGIN_GB = 2.1, 4.0
LR, B1, B2, EPS, WD = 3e-4, 0.9, 0.95, 1e-8, 0.1
ESSAI = os.environ.get("ETUDE64_ESSAI") == "1"
SIZES = (2, 4) if ESSAI else (N_EXPERTS // 8, N_EXPERTS // 4)


def mem_available_gb():
    with open("/proc/meminfo") as f:
        kb = next(int(x.split()[1]) for x in f if x.startswith("MemAvailable:"))
    return kb * 1024 / 1e9


@torch.compile(dynamic=False)
def requant(w, q, s):
    scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127
    q.copy_((w / scale).round().clamp(-127, 127).to(torch.int8))
    s.copy_(scale)


@torch.compile(dynamic=False)
def adamw_c10(p, g, m, v, step_size, bc2_sqrt):
    gf = g.float()
    m32 = m.float() * B1 + gf * (1 - B1)
    v32 = v.float() * B2 + gf * gf * (1 - B2)
    p.mul_(1 - LR * WD).add_(-step_size * m32 / (v32.sqrt() / bc2_sqrt + EPS))
    m.copy_(m32.to(torch.bfloat16))
    v.copy_(v32.to(torch.bfloat16))


@torch.no_grad()
def measure(variant, n_experts):
    torch.manual_seed(0)
    shapes = [(n_experts * 2 * 1632, 1024), (n_experts * 1024, 1632)]
    ps = [torch.randn(s) * 0.02 for s in shapes]
    qs = [torch.empty(s, dtype=torch.int8) for s in shapes]
    ss = [torch.empty(s[0], 1) for s in shapes]
    impl = "boucle compilée"
    if variant == "F32":
        ps = [torch.nn.Parameter(p) for p in ps]
        for p in ps:
            p.grad = torch.randn_like(p) * 1e-3
        try:
            opt = torch.optim.AdamW(ps, lr=LR, betas=(B1, B2), eps=EPS, weight_decay=WD, fused=True)
            impl = "fused"
        except RuntimeError as e:  # pas de noyau fusionné processeur : foreach, et on le dit
            print(f"AdamW fusionné indisponible ({e}) : foreach", flush=True)
            opt = torch.optim.AdamW(ps, lr=LR, betas=(B1, B2), eps=EPS, weight_decay=WD, foreach=True)
            impl = "foreach"
        update = opt.step
    else:
        gs = [(torch.randn(s) * 1e-3).to(torch.bfloat16) for s in shapes]
        ms = [torch.zeros(s, dtype=torch.bfloat16) for s in shapes]
        vs = [torch.zeros(s, dtype=torch.bfloat16) for s in shapes]
        step = [0]

        def update():
            step[0] += 1
            step_size = torch.tensor(LR / (1 - B1 ** step[0]))
            bc2_sqrt = torch.tensor((1 - B2 ** step[0]) ** 0.5)
            for p, g, m, v in zip(ps, gs, ms, vs):
                adamw_c10(p, g, m, v, step_size, bc2_sqrt)

    times, quant = [], []
    for i in range(7):  # 2 d'échauffement (compilation, création des moments), 5 mesurées
        t0 = time.perf_counter()
        update()
        t1 = time.perf_counter()
        for p, q, s in zip(ps, qs, ss):
            requant(p.detach(), q, s)
        t2 = time.perf_counter()
        if i >= 2:
            times.append(t2 - t0)
            quant.append(t2 - t1)
    n = n_experts * EXPERT
    row = {"variante": variant, "impl": impl, "experts": n_experts, "parametres": n,
           "s_median": statistics.median(times), "s_requant": statistics.median(quant),
           "ns_par_parametre": statistics.median(times) / n * 1e9}
    print(json.dumps(row, ensure_ascii=False), flush=True)
    return row


def main():
    threads, out = int(sys.argv[1]), sys.argv[2]
    torch.set_num_threads(threads)
    avail = mem_available_gb()
    rows = [measure(v, n) for v in ("F32", "C10") for n in SIZES]
    report = {"fils": threads, "memoire_disponible_go": avail, "mesures": rows, "variantes": {}}
    for v in ("F32", "C10"):
        small, big = [r for r in rows if r["variante"] == v]
        ecart = abs(big["ns_par_parametre"] / small["ns_par_parametre"] - 1)
        if v == "C10" and ecart > 0.15:  # règle : mesure à 1/2 avant tout verdict
            big = measure(v, 2 * SIZES[1])
            rows.append(big)
        sec = big["ns_par_parametre"] / 1e9
        n_ram = (avail - TABLE_GB - MARGIN_GB) * 1e9 / BYTES[v]
        report["variantes"][v] = {"ecart_tailles": ecart, "s_pour_1805M": sec * FULL, "n_max_temps": T / sec,
                                  "n_max_ram": n_ram, "n_max": min(T / sec, n_ram),
                                  "tokens_par_maj_pour_cacher_1805M": sec * FULL * 9_000}
    best = max(report["variantes"], key=lambda v: report["variantes"][v]["n_max"])
    n = report["variantes"][best]["n_max"]
    if threads != 5:
        verdict = "sans verdict (la règle porte sur 5 fils)"
    elif n >= FULL:
        verdict = "GO"
    elif n >= 900e6:
        verdict = f"GO RÉDUIT ({int(n // (LAYERS * EXPERT))} experts par couche)"
    else:
        verdict = "NO-GO"
    report.update({"meilleure": best, "n_max": n, "verdict": verdict})
    with open(out, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: report[k] for k in ("meilleure", "n_max", "verdict")}, ensure_ascii=False), flush=True)
    if ESSAI:
        return
    sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "trainer"))
    from evolution import track, tracker

    mlflow = tracker("minimind-bench-debit", f"etude64-p0a-adamw-{threads}fils", {"fils": threads},
                     {"etude": "64", "verdict": verdict})
    metrics = {f"{v}_{k}": x for v, d in report["variantes"].items() for k, x in d.items()}
    metrics.update({"memoire_disponible_go": avail, "n_max": n})
    track(mlflow, "log_metrics", metrics)
    track(mlflow, "end_run")


if __name__ == "__main__":
    main()
