"""Étude 63 — pré-test du « départ à chaud » sur de vraies mises à jour du 250M (règles : choix.txt).

    exact DOSSIER               processeur : facteur orthogonal exact de chaque mise à jour (décomposition en 64 bits),
                                lectures du spectre et du gradient frais
    carte SORTIE.json A=DOSSIER B=DOSSIER
                                carte : qualité de chaque méthode en bfloat16 face au facteur exact, puis coût d'un
                                pas d'optimiseur par forme de matrice
    bilan SORTIE.json           processeur : règle de choix.txt, banc de croissance, MLflow

DOSSIER : sortie de trainer/train_pretrain.py --dump_muon_dir (maj00.pt … : gradients reçus par Muon, et l'élan avant
la première mise à jour écrite).
"""

import glob
import json
import math
import os
import statistics
import sys
import time
from collections import defaultdict

import torch
from torch.optim._muon import (
    _zeropower_via_newtonschulz,
)  # le Muon de l'entraînement (torch 2.14.1)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
EVALS = f"{ROOT}/out/evals"
MUON, CONV = (
    (3.4445, -4.775, 2.0315),
    (15 / 8, -10 / 8, 3 / 8),
)  # coefficients de PyTorch ; quintique convergente
BETA, EPS, LR, DECAY = 0.95, 1e-7, 0.003, 0.1
STARTS, AGES = (
    (0, 4, 8),
    (0, 1, 2, 4, 8, 16),
)  # rafraîchissements (n° de mise à jour écrite) ; âges du P
TIMES = sorted({s + j for s in STARTS for j in AGES})
SHAPES = {
    (1024, 1024): 36,
    (512, 1024): 36,
    (1024, 3264): 54,
}  # matrices du 250M (18 couches), côté court en lignes
BF16 = torch.bfloat16


def read(path):
    with open(path) as f:
        return json.load(f)


def cos(a, b):
    """Produit scalaire normalisé ; 0 si la méthode a divergé (valeurs non finies)."""
    a, b = a.float(), b.float()
    c = float((a * b).sum() / (a.norm() * b.norm()))
    return c if math.isfinite(c) else 0.0


def updates(folder):
    """{nom: [U_0, U_1, …]} : la matrice que Muon orthogonalise à chaque mise à jour (élan de Nesterov, reconstruit
    comme torch/optim/_muon.py à partir de l'élan initial et des gradients écrits), côté court en lignes. Et, par
    matrice, les lectures sur le gradient frais à chaque mise à jour."""
    files = sorted(glob.glob(f"{folder}/maj*.pt"))
    bufs = {n[5:]: v for n, v in torch.load(files[0]).items() if n.startswith("elan/")}
    seq, fresh, prev = defaultdict(list), defaultdict(list), {}
    for f in files:
        blob = torch.load(f)
        for n, buf in bufs.items():
            g = blob[n]
            line = {
                "cos_gradient_elan": cos(g, buf),
                "cos_gradients_successifs": cos(g, prev[n]) if n in prev else None,
            }
            buf.lerp_(g, 1 - BETA)
            u = g.lerp(buf, BETA)  # = (1 − β²) g + β² élan d'avant
            line["part_fraiche"] = float((1 - BETA**2) * g.norm() / u.norm())
            fresh[n].append(line)
            seq[n].append(u.T if u.size(0) > u.size(1) else u)
            prev[n] = g
    return seq, fresh


def mean(lines, key):
    values = [line[key] for line in lines if line[key] is not None]
    return sum(values) / len(values)


def exact(folder):
    seq, fresh = updates(folder)
    report = {}
    for n, us in seq.items():
        q, p, spectrum = {}, {}, []
        for t in TIMES:
            w, s, vh = torch.linalg.svd(us[t].double(), full_matrices=False)
            q[t] = (w @ vh).float()
            if t in STARTS:
                p[t] = ((w / s) @ w.T).float()  # (U Uᵀ)^(−1/2) exact
            rows = (
                us[t].abs().sum(1).argsort(descending=True)
            )  # lignes par norme l1 décroissante (choix de Dion2)
            mass = us[t].pow(2).sum(1)[rows].cumsum(0) / us[t].pow(2).sum()
            spectrum.append(
                {
                    "max_sur_mediane": float(s[0] / s.median()),
                    "part_sous_485": float((s < s.norm() / 485).double().mean()),
                    "rang_stable": float(s.norm() ** 2 / s[0] ** 2),
                    **{
                        f"masse_lignes_1_sur_{d}": float(mass[len(mass) // d - 1])
                        for d in (2, 4, 8)
                    },
                }
            )
        torch.save({"q": q, "p": p}, f"{folder}/exact_{n}.pt")
        report[n] = {
            "forme": "x".join(map(str, us[0].shape)),
            **{k: mean(spectrum, k) for k in spectrum[0]},
            **{k: mean(fresh[n], k) for k in fresh[n][0]},
            **{
                f"cos_maj_age{j}": statistics.mean(
                    cos(us[s], us[s + j]) for s in STARTS
                )
                for j in AGES[1:]
            },
        }
        print(n, json.dumps(report[n]), flush=True)
    with open(f"{folder}/exact.json", "w") as f:
        json.dump(report, f, indent=1)


def one(x, coeffs):
    """La garde (plus grande valeur singulière, estimée par 6 itérations de puissance, ramenée à 1,1 si elle le
    dépasse), puis une itération de Newton-Schulz."""
    a, b, c = coeffs
    g = x @ x.T
    v = torch.ones(g.size(0), 1, dtype=g.dtype, device=g.device)
    for _ in range(6):
        v = g @ v
        v = v / v.norm()
    scale = ((v.T @ g @ v).sqrt() / 1.1).clamp(min=1.0)
    x, g = x / scale, g / scale**2
    return torch.addmm(x, torch.addmm(g, g, g, beta=b, alpha=c), x, beta=a)


def refresh(u, dtype=BF16):
    """Muon standard (5 itérations, mêmes opérations que PyTorch) qui garde en plus le produit P de ses polynômes :
    X = P u. Rend (X, P)."""
    x = u.to(dtype)
    scale = x.norm().clamp(min=EPS)
    x = x / scale
    p = torch.eye(x.size(0), dtype=dtype, device=x.device) / scale
    for _ in range(5):
        g = x @ x.T
        gu = torch.addmm(g, g, g, beta=MUON[1], alpha=MUON[2])
        x, p = torch.addmm(x, gu, x, beta=MUON[0]), torch.addmm(p, gu, p, beta=MUON[0])
    return x, p


def quality(folder, device):
    """Une ligne par (matrice, départ, âge, méthode) : cosinus avec le facteur exact de la mise à jour visée, et
    norme rapportée à la sienne (1 = même échelle)."""
    rows = []
    for n, us in updates(folder)[0].items():
        ex = torch.load(f"{folder}/exact_{n}.pt")
        us, q = (
            [u.to(device) for u in us],
            {t: v.to(device) for t, v in ex["q"].items()},
        )
        shape = "x".join(map(str, us[0].shape))
        for s in STARTS:
            ps = {
                "": refresh(us[s])[1],
                "_32": refresh(us[s], torch.float32)[1],
                "_exact": ex["p"][s].to(device),
            }
            for j in AGES:
                u, found = us[s + j], {"meme_q": q[s]}
                for k in range(1, 6):
                    found[f"muon{k}"] = _zeropower_via_newtonschulz(u, MUON, k, EPS)
                for tag, p in ps.items():
                    x0 = p @ u.to(p.dtype)
                    found[f"chaud0{tag}"], found[f"chaud1{tag}"] = x0, one(x0, CONV)
                found["chaud1_muon"] = one(ps[""] @ u.to(BF16), MUON)
                rows += [
                    {
                        "matrice": n,
                        "forme": shape,
                        "depart": s,
                        "age": j,
                        "methode": m,
                        "cos": cos(x, q[s + j]),
                        "norme": float(x.float().norm() / q[s + j].norm()),
                    }
                    for m, x in found.items()
                ]
    return rows


def costs(device, shapes=SHAPES, reps=20):
    """ms d'un pas d'optimiseur complet par matrice (élan, orthogonalisation, decay, ajout aux poids), par forme :
    médiane de `reps` séries de 10 pas enchaînés (la carte n'est attendue qu'en fin de série, comme en entraînement)."""
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)

    def bench(fn):
        times = []
        for i in range(1 + reps):  # la première série chauffe
            sync()
            t = time.perf_counter()
            for _ in range(10):
                fn()
            sync()
            times.append((time.perf_counter() - t) / 10)
        return statistics.median(times[1:]) * 1000

    out = {}
    for m, n in shapes:
        w, buf, g = (torch.randn(m, n, device=device) for _ in range(3))
        p = refresh(g)[1]

        def step(ortho):
            buf.lerp_(g, 1 - BETA)
            x = ortho(g.lerp(buf, BETA))
            w.mul_(1 - LR * DECAY)
            w.add_(x, alpha=-LR)

        def dion(
            share,
        ):  # ma lecture d'arXiv 2512.16928 : lignes choisies par norme l1, mise à jour creuse
            buf.add_(g)
            rows = buf.abs().sum(1).topk(int(share * m)).indices
            x = _zeropower_via_newtonschulz(buf[rows], MUON, 5, EPS)
            w.mul_(1 - LR * DECAY)
            w.index_add_(0, rows, x.float(), alpha=-LR)
            buf[rows] *= BETA

        out[f"{m}x{n}"] = {
            **{
                f"muon{k}": bench(
                    lambda: step(lambda u: _zeropower_via_newtonschulz(u, MUON, k, EPS))
                )
                for k in (5, 4, 2)
            },
            "rafraichissement": bench(lambda: step(lambda u: refresh(u)[0])),
            "chaud0": bench(lambda: step(lambda u: p @ u.to(BF16))),
            "chaud1": bench(lambda: step(lambda u: one(p @ u.to(BF16), CONV))),
            "sans": bench(
                lambda: step(lambda u: u)
            ),  # plancher : élan, decay et ajout seuls
            **{f"dion2_1_sur_{d}": bench(lambda: dion(1 / d)) for d in (2, 4, 8)},
        }
    return out


def summary(rows, key="cos"):
    """{(méthode, âge): (médiane, 10e centile)} des cosinus (ou d'une autre mesure des lignes)."""
    cells = defaultdict(list)
    for r in rows:
        cells[r["methode"], r["age"]].append(r[key])
    return {
        k: (statistics.median(v), sorted(v)[len(v) // 10]) for k, v in cells.items()
    }


def period(summaries, variant):
    """Période tenue K (choix.txt, point 5) : 1 + le plus grand âge tel que tous les âges mesurés jusqu'à lui font au
    moins aussi bien que Muon à 4 itérations, médiane et 10e centile, dans chaque régime."""
    k = 1
    for j in AGES[1:]:
        if not all(
            s[variant, j][i] >= s["muon4", j][i]
            for s in summaries.values()
            for i in (0, 1)
        ):
            break
        k = j + 1
    return k


def bilan(path):
    data, extra = read(path), f"{EVALS}/apres_coup_63.json"
    summaries = {regime: summary(rows) for regime, rows in data["qualite"].items()}
    total = {
        m: sum(count * data["couts"][f"{a}x{b}"][m] for (a, b), count in SHAPES.items())
        for m in next(iter(data["couts"].values()))
    }
    verdict = {}
    for variant in ("chaud0", "chaud1"):
        k = period(summaries, variant)
        verdict[variant] = {
            "periode": k,
            "cout_relatif": (total["rafraichissement"] + (k - 1) * total[variant])
            / (k * total["muon5"]),
        }
    passed = any(
        v["periode"] >= 2 and v["cout_relatif"] <= 0.5 for v in verdict.values()
    )
    report = {
        "verdict": "REUSSI" if passed else "ECHEC",
        "variantes": verdict,
        "ms_par_mise_a_jour_250M": total,
        "qualite": {
            r: {
                f"{m}_age{j}": {"mediane": v[0], "p10": v[1]} for (m, j), v in s.items()
            }
            for r, s in summaries.items()
        },
        "par_forme": {
            r: {
                shape: {
                    f"{m}_age{j}": v[0]
                    for (m, j), v in summary(
                        [x for x in rows if x["forme"] == shape]
                    ).items()
                }
                for shape in sorted({x["forme"] for x in rows})
            }
            for r, rows in data["qualite"].items()
        },
        "normes": {
            r: {f"{m}_age{j}": v[0] for (m, j), v in summary(rows, "norme").items()}
            for r, rows in data["qualite"].items()
        },
        "lectures": data["lectures"],
        "apres_coup": read(extra) if os.path.exists(extra) else {},
        "croissance": [
            read(f) for f in sorted(glob.glob(f"{EVALS}/croissance_63_*.json"))
        ],
    }
    with open(path.replace(".json", "_bilan.json"), "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(
        json.dumps(
            {k: report[k] for k in ("verdict", "variantes", "ms_par_mise_a_jour_250M")},
            indent=1,
        )
    )

    sys.path.append(f"{ROOT}/trainer")
    from evolution import track, tracker

    mlflow = tracker(
        os.environ.get("ETUDE63_MLFLOW", "minimind-bench-debit"),
        "etude63-murs-et-depart-a-chaud",
        {"departs": str(STARTS), "ages": str(AGES), "beta": BETA},
        {"etude": "63", "verdict": report["verdict"]},
    )
    metrics = {f"{v}_{k}": x for v, d in verdict.items() for k, x in d.items()}
    metrics.update({f"ms_250M_{m}": x for m, x in total.items()})
    metrics.update(
        {
            f"{r}_{k}_{stat}": x
            for r, cells in report["qualite"].items()
            for k, d in cells.items()
            for stat, x in d.items()
        }
    )
    track(
        mlflow, "log_metrics", metrics
    )  # deux envois : MLflow refuse plus de 1 000 mesures à la fois
    metrics = {}
    metrics.update(
        {
            f"{r}_{n.split('layers.')[-1]}_{k}": x
            for r, d in data["lectures"].items()
            for n, line in d.items()
            for k, x in line.items()
            if k != "forme"
        }
    )
    for c in report["croissance"]:
        metrics.update(
            {
                f"croissance_{c['hidden']}x{c['layers']}_lot{c['lot']}_{k}": x
                for k, x in c.items()
                if isinstance(x, float)
            }
        )
    for r, d in report[
        "apres_coup"
    ].items():  # lectures après coup, sans verdict (apres_coup.py)
        metrics.update({f"apres_{r}_{k}": x for k, x in d["spectre"].items()})
        metrics.update(
            {
                f"apres_{r}_{m}_{stat}": x
                for m, cell in d["qualite"].items()
                for stat, x in cell.items()
            }
        )
    track(mlflow, "log_metrics", metrics)
    track(mlflow, "end_run")


if __name__ == "__main__":
    if sys.argv[1] == "exact":
        exact(sys.argv[2])
    elif sys.argv[1] == "carte":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        folders = dict(a.split("=") for a in sys.argv[3:])
        result = {"qualite": {}, "lectures": {}}
        with torch.no_grad():
            for regime, folder in folders.items():
                result["qualite"][regime] = quality(folder, device)
                result["lectures"][regime] = read(f"{folder}/exact.json")
                print(regime, "qualité faite", flush=True)
            result["couts"] = costs(device)
        with open(sys.argv[2], "w") as f:
            json.dump(result, f)
    else:
        bilan(sys.argv[2])
