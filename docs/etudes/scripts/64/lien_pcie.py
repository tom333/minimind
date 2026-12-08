"""Étude 64, P1 — le lien entre mémoire vive et carte (règles : choix.txt).

    python lien_pcie.py SORTIE.json
    python lien_pcie.py experts SORTIE.json      (ajout après coup : la couche d'experts seule, trois implémentations)

Copies en mémoire épinglée, temps par événements CUDA. Sous charge : une boucle de produits bfloat16 (FFN partagé du
250M, micro-lot de 4 096 tokens) tourne sur le flux par défaut pendant que des copies montent (blocs de 100 Mo, une
couche d'experts int8) et descendent (blocs de 200 Mo, une couche de gradients bfloat16) sur deux autres flux ; seules
les copies finies avant la fin du calcul comptent. Porte : carte libre (moins de 1 500 Mio pris) et avant 17 h.
"""

import json
import os
import statistics
import subprocess
import sys
import time

import torch
import torch.nn.functional as F

MB = 10**6
GRADS_GB, INT8_GB = 3.61, 1.81  # par mise à jour : gradients des experts (bfloat16), copie int8 (choix.txt)
T = 20_480 / 9_000
REPS = 10
BF16 = torch.bfloat16


def event():
    return torch.cuda.Event(enable_timing=True)


def copies(dst, src, stream, reps):
    """reps copies de src vers dst sur stream ; rend les paires d'événements (début, fin) de chaque copie."""
    evs = []
    with torch.cuda.stream(stream):
        for _ in range(reps):
            a, b = event(), event()
            a.record()
            dst.copy_(src, non_blocking=True)
            b.record()
            evs.append((a, b))
    return evs


def gbps(evs, n_bytes):
    return statistics.median(n_bytes / (a.elapsed_time(b) / 1e3) / 1e9 for a, b in evs)


def buffers(size_mb, direction, pinned=True):
    host = torch.empty(size_mb * MB, dtype=torch.uint8, pin_memory=pinned)
    dev = torch.empty(size_mb * MB, dtype=torch.uint8, device="cuda")
    return (dev, host) if direction == "montant" else (host, dev)


def alone(size_mb, direction, pinned=True):
    dst, src = buffers(size_mb, direction, pinned)
    stream = torch.cuda.Stream()
    copies(dst, src, stream, 2)
    torch.cuda.synchronize()
    evs = copies(dst, src, stream, REPS)
    torch.cuda.synchronize()
    return gbps(evs, size_mb * MB)


X = W1 = W2 = None


def compute(iters):
    for _ in range(iters):
        (X @ W1) @ W2


def compute_ms(iters):
    a, b = event(), event()
    a.record()
    compute(iters)
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b)


def under_load(iters):
    """Une passe : le calcul et les deux sens de copie en même temps. Rend (ms de calcul, Go/s montant, descendant)."""
    up_dst, up_src = buffers(100, "montant")
    down_dst, down_src = buffers(200, "descendant")
    s_up, s_down = torch.cuda.Stream(), torch.cuda.Stream()
    torch.cuda.synchronize()
    c0, c1 = event(), event()
    c0.record()
    up = copies(up_dst, up_src, s_up, 60)
    down = copies(down_dst, down_src, s_down, 40)
    compute(iters)
    c1.record()
    torch.cuda.synchronize()
    end = c0.elapsed_time(c1)
    up = [(a, b) for a, b in up if c0.elapsed_time(b) <= end]
    down = [(a, b) for a, b in down if c0.elapsed_time(b) <= end]
    if len(up) < 5 or len(down) < 5:
        raise RuntimeError(f"trop peu de copies sous charge ({len(up)} montantes, {len(down)} descendantes)")
    return end, gbps(up, 100 * MB), gbps(down, 200 * MB)


EXPERT_KINDS = ("experts", "experts_liste", "experts_bmm", "dense_1632", "partage_3264")


def expert_layer_ms(n_tokens, kind):
    """Aller + retour d'une couche : top-1 parmi 20 experts SwiGLU 1 024 × 1 632, ou un FFN dense (1 632 ou 3 264).
    experts : poids des 20 experts dans un seul tenseur, découpé par expert (le retour recrée alors un gradient
    pleine taille par expert) ; experts_liste : un tenseur par expert ; experts_bmm : produits groupés à capacité fixe
    (1,25 × la part moyenne ; au-delà, le token ne passe pas par l'expert), sans attente du processeur."""
    d, n_exp = 1024, 20
    h = 3264 if kind == "partage_3264" else 1632
    torch.manual_seed(0)
    x = torch.randn(n_tokens, d, device="cuda", dtype=BF16, requires_grad=True)

    def w(*shape):
        return torch.randn(*shape, device="cuda", dtype=BF16).mul_(0.02).requires_grad_()

    router = w(d, n_exp)
    if kind == "experts_liste":
        wg, wu, wd = [w(h, d) for _ in range(n_exp)], [w(h, d) for _ in range(n_exp)], [w(d, h) for _ in range(n_exp)]
    elif kind in ("experts", "experts_bmm"):
        wg, wu, wd = w(n_exp, h, d), w(n_exp, h, d), w(n_exp, d, h)
    else:
        wg, wu, wd = w(h, d), w(h, d), w(d, h)
    cap = int(1.25 * n_tokens / n_exp)

    def step():
        if kind in ("dense_1632", "partage_3264"):
            y = (F.silu(x @ wg.T) * (x @ wu.T)) @ wd.T
        else:
            logits = x @ router
            idx = logits.argmax(-1)
            gate = logits.float().softmax(-1).gather(1, idx[:, None]).to(BF16)
        if kind == "experts_bmm":
            pos = (F.one_hot(idx, n_exp).cumsum(0) - 1).gather(1, idx[:, None]).squeeze(1)
            slot = torch.where(pos < cap, idx * cap + pos, n_exp * cap)  # au-delà de la capacité : ligne poubelle
            xb = x.new_zeros(n_exp * cap + 1, d).index_copy(0, slot, x)[:-1].view(n_exp, cap, d)
            hb = F.silu(torch.bmm(xb, wg.transpose(1, 2))) * torch.bmm(xb, wu.transpose(1, 2))
            yb = torch.bmm(hb, wd.transpose(1, 2)).reshape(n_exp * cap, d)
            y = torch.cat([yb, yb.new_zeros(1, d)])[slot] * gate
        elif kind in ("experts", "experts_liste"):
            order = idx.argsort()
            xs, outs, start = x[order], [], 0
            for e, c in enumerate(torch.bincount(idx, minlength=n_exp).tolist()):
                xe = xs[start : start + c]
                outs.append((F.silu(xe @ wg[e].T) * (xe @ wu[e].T)) @ wd[e].T)
                start += c
            y = torch.zeros_like(x).index_copy(0, order, torch.cat(outs)) * gate
        y.sum().backward()

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    times = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        step()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times)


def gate():
    used = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, check=True).stdout.split()[0])
    if used >= 1500:
        sys.exit(f"carte occupée ({used} Mio pris, seuil 1 500) : P1 non lancé")
    if time.localtime().tm_hour >= 17:
        sys.exit("17 h passées : la carte est à l'autre projet, P1 non lancé")
    return used


def experts_only(out):
    """Ajout après coup (choix.txt) : la couche d'experts seule, trois implémentations face au dense."""
    gate()
    report = {f"{kind}_{n}": expert_layer_ms(n, kind) for n in (4096, 20480) for kind in EXPERT_KINDS}
    print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)
    with open(out, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "trainer"))
    from evolution import track, tracker

    mlflow = tracker("minimind-bench-debit", "etude64-p1-experts", {"capacite": 1.25},
                     {"etude": "64", "verdict": "sans verdict"})
    track(mlflow, "log_metrics", {f"experts_ms_{k}": v for k, v in report.items()})
    track(mlflow, "end_run")


def main():
    global X, W1, W2
    if sys.argv[1] == "experts":
        return experts_only(sys.argv[2])
    out = sys.argv[1]
    used = gate()
    start = time.time()
    report = {"carte_prise_au_depart_mio": used, "seul": {}, "experts_ms": {}}
    for direction in ("montant", "descendant"):
        for size in (10, 100, 200):
            report["seul"][f"{direction}_{size}mo"] = alone(size, direction)
        report["seul"][f"{direction}_100mo_non_epingle"] = alone(100, direction, pinned=False)
    print(json.dumps(report["seul"], ensure_ascii=False), flush=True)

    X = torch.randn(4096, 1024, device="cuda", dtype=BF16)
    W1 = torch.randn(1024, 3264, device="cuda", dtype=BF16) * 0.02
    W2 = torch.randn(3264, 1024, device="cuda", dtype=BF16) * 0.02
    compute_ms(20)
    iters = max(20, int(400 / (compute_ms(20) / 20)))  # ~0,4 s de calcul seul
    alone_ms = statistics.median(compute_ms(iters) for _ in range(3))
    loads = [under_load(iters) for _ in range(3)]
    load_ms = statistics.median(x[0] for x in loads)
    bw_up = statistics.median(x[1] for x in loads)
    bw_down = statistics.median(x[2] for x in loads)
    t = GRADS_GB / bw_down + INT8_GB / bw_up
    slowdown = load_ms / alone_ms - 1
    if t <= 0.25 * T and slowdown <= 0.10:
        verdict = "GO"
    elif t <= 0.5 * T and slowdown <= 0.10:
        verdict = "GO SOUS CONDITION"
    else:
        verdict = "NO-GO"
    report.update({"iterations_calcul": iters, "calcul_seul_ms": alone_ms, "calcul_sous_copies_ms": load_ms,
                   "ralentissement": slowdown, "montant_sous_charge_gbps": bw_up,
                   "descendant_sous_charge_gbps": bw_down, "transfert_par_maj_s": t, "T_s": T, "verdict": verdict})
    print(json.dumps({k: report[k] for k in ("ralentissement", "montant_sous_charge_gbps",
                                             "descendant_sous_charge_gbps", "transfert_par_maj_s", "verdict")},
                     ensure_ascii=False), flush=True)

    for n_tokens in (4096, 20480):
        for kind in ("experts", "dense_1632", "partage_3264"):  # la passe de 10 h 36 ; les autres : mode experts
            report["experts_ms"][f"{kind}_{n_tokens}"] = expert_layer_ms(n_tokens, kind)
    print(json.dumps(report["experts_ms"], ensure_ascii=False), flush=True)
    report["carte_secondes"] = time.time() - start
    with open(out, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)

    sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "trainer"))
    from evolution import track, tracker

    mlflow = tracker("minimind-bench-debit", "etude64-p1-lien", {"iterations_calcul": iters},
                     {"etude": "64", "verdict": verdict})
    metrics = {k: v for k, v in report.items() if isinstance(v, float)}
    metrics.update({f"seul_{k}": v for k, v in report["seul"].items()})
    metrics.update({f"experts_ms_{k}": v for k, v in report["experts_ms"].items()})
    track(mlflow, "log_metrics", metrics)
    track(mlflow, "end_run")


if __name__ == "__main__":
    main()
