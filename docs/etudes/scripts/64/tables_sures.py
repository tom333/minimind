"""Étude 64, P0.c — les tables décident qui monte (règles : choix.txt).

    CUDA_VISIBLE_DEVICES='' python tables_sures.py SORTIE.json      (ETUDE64_ESSAI=1 : petits échantillons, sans MLflow)
    CUDA_VISIBLE_DEVICES='' python tables_sures.py validation SORTIE_validation.json
                            (ajout de 10:49 : f et p sur toute la validation ; lit SORTIE.json pour L ; verdict amendé)

Tables de comptage : pour chaque contexte de 1, 2 ou 3 tokens, son nombre d'occurrences, le suivant le plus fréquent
et le nombre de celui-ci, comptés sur 200M tokens d'entraînement (blocs de 1M tirés au hasard, graine 64). Un token de
validation est « sûr » si le plus long contexte vu au moins c fois donne un suivant qui en fait au moins une part τ.
Les tokens de validation sont lus par fenêtres, comme le modèle les lit ; les trois premiers de chaque fenêtre, au
contexte incomplet, ne comptent pas. La loss du modèle sur chaque token vient d'un passage avant sur processeur, en
float32.
"""

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
BITS = 14  # 16 031 tokens < 2^14
DOMAINS = {  # cache de tokens, modèle qui lit la validation, fenêtre de ce modèle
    "code": ("dataset/code/session2.jsonl", "out/evolution/fusion_s1_meilleur_1024.pth", 2048),
    "prose": ("dataset/fr_en/pretrain_fr65.jsonl", "out/experts/base-250m-s2-etendu_1024.pth", 340),
}
TAUS, CMINS = (0.9, 0.95, 0.99), (2, 8, 32)
LAYER_SHARE = 327.8 / 344.2  # part des couches dans le calcul actif du creux (choix.txt)
ESSAI = os.environ.get("ETUDE64_ESSAI") == "1"
TRAIN_TOKENS = 2_000_000 if ESSAI else 200_000_000
EVAL_TOKENS = 20_480 if ESSAI else 204_800
BLOCK = 1_000_000


def context_keys(tokens, k, targets):
    """Code du contexte des k tokens qui précèdent chaque position cible (le plus proche dans les bits bas)."""
    c = np.zeros(len(targets), dtype=np.int64)
    for j in range(1, k + 1):
        c |= tokens[targets - j].astype(np.int64) << (BITS * (j - 1))
    return c


def table(tokens, k):
    """Contextes de k tokens (triés), nombre d'occurrences, nombre du suivant le plus fréquent, ce suivant."""
    n = len(tokens)
    keys = tokens[k:].astype(np.int64)  # le suivant dans les bits bas, le contexte au-dessus
    for j in range(1, k + 1):
        keys |= tokens[k - j : n - j].astype(np.int64) << (BITS * j)
    uniq, counts = np.unique(keys, return_counts=True)
    del keys
    ctx = uniq >> BITS
    starts = np.flatnonzero(np.r_[True, ctx[1:] != ctx[:-1]])
    total = np.add.reduceat(counts, starts)
    best = np.maximum.reduceat(counts, starts)
    group = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(counts)]))
    cand = np.flatnonzero(counts == best[group])
    first = cand[np.r_[True, group[cand][1:] != group[cand][:-1]]]
    return ctx[starts], total, best, uniq[first] & ((1 << BITS) - 1)


def lookup(tab, q):
    ctx, total, best, pred = tab
    pos = np.searchsorted(ctx, q).clip(max=len(ctx) - 1)
    hit = ctx[pos] == q
    return np.where(hit, total[pos], 0), best[pos], pred[pos]


def model_losses(weights, windows):
    """Loss du modèle sur chaque token des fenêtres : [fenêtres, fenêtre − 1], la position t prédit le token t + 1."""
    sys.path.append(ROOT)
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

    model = MiniMindForCausalLM(MiniMindConfig(vocab_size=16031, hidden_size=1024, num_hidden_layers=18))
    model.load_state_dict({k: v.float() for k, v in torch.load(f"{ROOT}/{weights}", map_location="cpu").items()})
    model.eval()
    batch = max(1, 4096 // windows.shape[1])
    out = []
    with torch.no_grad():
        for b in range(0, len(windows), batch):
            x = torch.from_numpy(windows[b : b + batch].astype(np.int64))
            logits = model(x).logits[:, :-1].float()
            out.append(F.cross_entropy(logits.transpose(1, 2), x[:, 1:], reduction="none").numpy())
    return np.concatenate(out)


def domain(name, rng):
    cache, weights, width = DOMAINS[name]
    t0 = time.time()
    full = np.load(f"{ROOT}/{cache}.train_rand2000.npy", mmap_mode="r")
    picks = np.sort(rng.choice(len(full) // BLOCK, TRAIN_TOKENS // BLOCK, replace=False)) if not ESSAI else [0, 1]
    train = np.concatenate([full[s * BLOCK : (s + 1) * BLOCK] for s in picks])
    val = np.load(f"{ROOT}/{cache}.val_rand2000.npy")
    n_win = EVAL_TOKENS // width
    windows = val[: n_win * width].reshape(n_win, width)
    targets = (np.arange(n_win)[:, None] * width + np.arange(3, width)[None, :]).ravel()
    found = {}
    for k in (1, 2, 3):
        found[k] = lookup(table(train, k), context_keys(val, k, targets))
    print(f"{name} : tables en {time.time() - t0:.0f} s", flush=True)
    losses = model_losses(weights, windows)[:, 2:].ravel()  # position t prédit t + 1 : cibles 3 … fenêtre − 1
    truth = val[targets].astype(np.int64)
    print(f"{name} : modèle lu en {time.time() - t0:.0f} s, loss moyenne {losses.mean():.3f}", flush=True)
    res = {"tokens_comptes": len(train), "tokens_mesures": len(targets), "loss_moyenne": float(losses.mean())}
    for cmin in CMINS:
        total = np.zeros(len(targets), dtype=np.int64)
        best, pred = np.zeros_like(total), np.zeros_like(total)
        for k in (3, 2, 1):  # le plus long contexte vu au moins cmin fois
            tot, b, p = found[k]
            use = (total == 0) & (tot >= cmin)
            total[use], best[use], pred[use] = tot[use], b[use], p[use]
        conf = best / np.maximum(total, 1)
        for tau in TAUS:
            sure = (total > 0) & (conf >= tau)
            f = float(sure.mean())
            res[f"c{cmin}_t{tau}"] = {
                "f": f,
                "p": float((pred[sure] == truth[sure]).mean()) if sure.any() else 0.0,
                "L": float(losses[sure].sum() / losses.sum()),
                "loss_surs": float(losses[sure].mean()) if sure.any() else 0.0,
                "F": 1 / (1 - f * 0.5 * LAYER_SHARE),
            }
    return res


def full_validation(name, rng):
    """Ajout du 9 décembre à 10:49 (choix.txt), avant tout résultat : f et p sur toute la validation, tables seules
    (mêmes blocs comptés : même graine, même ordre des domaines)."""
    cache = DOMAINS[name][0]
    full = np.load(f"{ROOT}/{cache}.train_rand2000.npy", mmap_mode="r")
    picks = np.sort(rng.choice(len(full) // BLOCK, TRAIN_TOKENS // BLOCK, replace=False))
    train = np.concatenate([full[s * BLOCK : (s + 1) * BLOCK] for s in picks])
    val = np.load(f"{ROOT}/{cache}.val_rand2000.npy")
    targets = np.arange(3, len(val))
    found = {k: lookup(table(train, k), context_keys(val, k, targets)) for k in (1, 2, 3)}
    truth = val[targets].astype(np.int64)
    res = {"tokens_mesures": len(targets)}
    for cmin in CMINS:
        total = np.zeros(len(targets), dtype=np.int64)
        best, pred = np.zeros_like(total), np.zeros_like(total)
        for k in (3, 2, 1):
            tot, b, p = found[k]
            use = (total == 0) & (tot >= cmin)
            total[use], best[use], pred[use] = tot[use], b[use], p[use]
        conf = best / np.maximum(total, 1)
        for tau in TAUS:
            sure = (total > 0) & (conf >= tau)
            f = float(sure.mean())
            res[f"c{cmin}_t{tau}"] = {"f": f, "p": float((pred[sure] == truth[sure]).mean()) if sure.any() else 0.0,
                                      "F": 1 / (1 - f * 0.5 * LAYER_SHARE)}
    return res


def validation(out):
    """f et p de toute la validation, L des 100 fenêtres (etude64_p0c.json) : la règle de P0.c, amendée à 10:49."""
    rng = np.random.default_rng(64)
    report = {name: full_validation(name, rng) for name in DOMAINS}
    with open(out.replace("_validation", "")) as f:
        windows = json.load(f)
    cell, win = report["code"]["c8_t0.95"], windows["code"]["c8_t0.95"]
    ecarts = {k: abs(cell[k] / win[k] - 1) if win[k] else float("inf") for k in ("f", "p")}
    if cell["p"] >= 0.9 and win["L"] <= 0.10 and cell["F"] >= 1.2:
        verdict = "GO"
    elif cell["p"] >= 0.9 and win["L"] <= 0.10 and cell["F"] >= 1.1:
        verdict = "FAIBLE"
    else:
        verdict = "NO-GO"
    report.update({"ecarts_relatifs_avec_100_fenetres": ecarts, "L_100_fenetres": win["L"], "verdict": verdict})
    with open(out, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(json.dumps({"code_c8_t0.95": cell, "L": win["L"], "ecarts": ecarts, "verdict": verdict},
                     ensure_ascii=False), flush=True)
    sys.path.append(f"{ROOT}/trainer")
    from evolution import track, tracker

    mlflow = tracker("minimind-bench-debit", "etude64-p0c-validation-entiere", {"tokens_comptes": TRAIN_TOKENS},
                     {"etude": "64", "verdict": verdict})
    metrics = {f"{d}_{c}_{k}": x for d in DOMAINS for c, cell in report[d].items() if isinstance(cell, dict)
               for k, x in cell.items()}
    metrics.update({f"ecart_{k}": x for k, x in ecarts.items()})
    track(mlflow, "log_metrics", metrics)
    track(mlflow, "end_run")


def main():
    if sys.argv[1] == "validation":
        return validation(sys.argv[2])
    out = sys.argv[1]
    torch.set_num_threads(6)
    rng = np.random.default_rng(64)
    report = {name: domain(name, rng) for name in DOMAINS}
    cell = report["code"]["c8_t0.95"]
    if cell["p"] >= 0.9 and cell["L"] <= 0.10 and cell["F"] >= 1.2:
        verdict = "GO"
    elif cell["p"] >= 0.9 and cell["L"] <= 0.10 and cell["F"] >= 1.1:
        verdict = "FAIBLE"
    else:
        verdict = "NO-GO"
    report["verdict"] = verdict
    with open(out, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(json.dumps({"code_c8_t0.95": cell, "verdict": verdict}, ensure_ascii=False), flush=True)
    if ESSAI:
        return
    sys.path.append(f"{ROOT}/trainer")
    from evolution import track, tracker

    mlflow = tracker("minimind-bench-debit", "etude64-p0c-tables-sures", {"tokens_comptes": TRAIN_TOKENS},
                     {"etude": "64", "verdict": verdict})
    metrics = {f"{d}_{c}_{k}": x for d in DOMAINS for c, cell in report[d].items() if isinstance(cell, dict)
               for k, x in cell.items()}
    metrics.update({f"{d}_loss_moyenne": report[d]["loss_moyenne"] for d in DOMAINS})
    track(mlflow, "log_metrics", metrics)
    track(mlflow, "end_run")


if __name__ == "__main__":
    main()
