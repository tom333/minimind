"""Étude 57 : apprendre ses voisins au moment de répondre (TTT-NN, Hardt et Sun 2024, arXiv 2305.18466). Pour chaque
problème du banc maison : les fonctions de l'index les plus proches de l'énoncé (BM25, corpus/recherche.py), un pas de
gradient par voisin, le plus proche d'abord, optimiseur neuf (AdamW, celui des lignées de la fiche 50) ; l'expert
répond ; ses poids d'origine sont remis. Témoin : autant de fonctions prises au hasard dans l'index. Une quasi-copie
de la solution de référence (ressemblance ≥ 0,9) n'est jamais apprise. Mesures, découpage et verdicts : choix.txt.

    python ttt.py regler     (carte : taux d'apprentissage choisi sur les problèmes 0 à 59, index de 29 909)
    python ttt.py mesurer    (carte : problèmes 60 à 299, loss de la solution de référence sans et avec TTT)
    python ttt.py ecrire     (carte puis bac à sable : 51 candidats par problème après TTT, si la mesure le permet)
    python ttt.py bilan      (processeur : face aux candidats ordinaires et à ceux écrits avec contexte)
    python ttt.py ecrire mbpp ; python ttt.py ecrire humaneval ; python ttt.py bilan mbpp humaneval
                             (bancs publics, seulement si le verdict « TTT aide » du banc maison est vrai)
"""

import difflib
import json
import os
import random
import re
import sys
import time

ROOT = "/data/projets/perso/minimind"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "docs", "etudes", "scripts", "54"))
EVALS = os.environ.get("TTT_EVALS", os.path.join(ROOT, "out", "evals"))  # essais à blanc : un autre dossier
INDEXES = {"30k": os.path.join(ROOT, "dataset", "code", "voir", "fonctions.jsonl"), "tout": "/tmp/minimind_outils/index_tout.jsonl"}
RATES = (3e-6, 1e-5, 3e-5)
NEIGHBORS = int(os.environ.get("TTT_K", 20))
DRAWS = int(os.environ.get("TTT_DRAWS", 50))  # tirages par problème après TTT ; les verdicts se lisent sur les 11 premiers candidats
SIZES = (11, 26, 51)
CLOSE = float(os.environ.get("TTT_CLOSE", 0.5))  # voisin proche : ressemblance à la référence (déclencheur de couverture)
MIN_CLOSE = int(os.environ.get("TTT_MIN_CLOSE", 8))
ORDINARY = {"corpus": 0.061, "mbpp": 0.063, "humaneval": 0.070}  # secondes de carte par réponse ordinaire (fiches 53 et 54)
TUNE, TEST = (0, 60), (60, 300)
LIMIT = int(os.environ.get("TTT_LIMIT", 0))  # essais à blanc : premiers problèmes de chaque partie, sans MLflow
DEVICE = os.environ.get("TTT_DEVICE", "cuda")


def problems(span):
    rows = [json.loads(line) for line in open(os.path.join(ROOT, "dataset", "bancs", "corpus.jsonl"), encoding="utf-8")]
    lo, hi = span
    return list(enumerate(rows))[lo : lo + LIMIT if LIMIT else hi]


def flat(text):
    return " ".join(text.split())


def usable(sources, tok, refs):
    """Les NEIGHBORS premières fonctions de 150 tokens au plus qui ne sont pas une quasi-copie d'une référence."""
    out = []
    for f in sources:
        if len(out) == NEIGHBORS:
            break
        if len(tok(f, add_special_tokens=False).input_ids) <= 150 and all(difflib.SequenceMatcher(None, flat(f), g, autojunk=False).ratio() < 0.9 for g in refs):
            out.append(f)
    return out


def public(bench):
    """Problèmes de MBPP+ ou de HumanEval+, lus comme trainer/verifier.py, avec les fonctions de leur solution de référence."""
    from comparer_rag import references
    from trainer.reecriture import practice

    if bench == "humaneval":
        rows = [json.loads(line) for line in open(os.path.join(ROOT, "dataset", "bancs", "humanevalplus.jsonl"), encoding="utf-8")]
        probs = [{"task_id": r["task_id"], "prompt": r["prompt"], "head": "", "entry_point": r["entry_point"], "test": r["test"] + f"\ncheck({r['entry_point']})\n"} for r in rows]
    else:
        probs = [it | {"entry_point": re.findall(r"^def (\w+)\(", it["prompt"], re.M)[-1]} for half in "AB" for it in practice(half)]
    refs = references(bench)
    probs = list(enumerate(p | {"references": refs[p["task_id"]]} for p in probs))
    return probs[:LIMIT] if LIMIT else probs


def neighbors(name, tok, probs):
    """Par problème : (voisins trouvés, fonctions au hasard), les plus proches d'abord."""
    from corpus.recherche import Index

    index = Index([json.loads(line) for line in open(INDEXES[name], encoding="utf-8")])
    ranked = index.top([p["entry_point"] + " " + p.get("head", "") + p["prompt"].rstrip() for _, p in probs], 3 * NEIGHBORS, [{p["entry_point"]} for _, p in probs])
    out = []
    for (n, p), rows in zip(probs, ranked):
        refs = p["references"] if "references" in p else [flat(p["prompt"] + p["canonical_solution"])]
        chance = random.Random(n).sample(range(len(index.sources)), 3 * NEIGHBORS)
        out.append((usable([index.sources[j] for j in rows], tok, refs), usable([index.sources[j] for j in chance if index.names[j] != p["entry_point"]], tok, refs)))
    return out


class Learner:
    """L'expert, ses poids d'origine gardés à part : adapt() apprend des textes, restore() remet les poids."""

    def __init__(self):
        import torch

        from trainer.reecriture import load_expert

        self.torch = torch
        self.model, self.tok = load_expert(DEVICE)
        self.original = [p.detach().clone() for p in self.model.parameters()]
        self.amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.startswith("cuda"))

    def adapt(self, texts, lr):
        torch = self.torch
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr)
        for text in texts:  # un pas par voisin, le plus proche d'abord
            x = torch.tensor([[self.tok.bos_token_id] + self.tok(text, add_special_tokens=False).input_ids], device=DEVICE)
            with self.amp():
                loss = self.model(x, labels=x).loss
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)

    def restore(self):
        with self.torch.no_grad():
            for p, o in zip(self.model.parameters(), self.original):
                p.copy_(o)

    def loss(self, head, body):
        """Loss moyenne par token du corps sachant l'énoncé (plus bas = mieux)."""
        torch = self.torch
        h = [self.tok.bos_token_id] + self.tok(head, add_special_tokens=False).input_ids
        b = self.tok(body, add_special_tokens=False).input_ids
        x = torch.tensor([h + b], device=DEVICE)
        y = torch.tensor([[-100] * len(h) + b], device=DEVICE)
        with torch.no_grad(), self.amp():
            return self.model(x, labels=y).loss.item()


def reference(p):
    head = p["prompt"].rstrip()
    return head, p["prompt"][len(head) :] + p["canonical_solution"].rstrip() + "\n"


def sign_test(wins, losses):
    from comparer_rag import sign_test as test

    return test(wins, losses)


def track_run(name, params, metrics, tags, path):
    from trainer.evolution import track, tracker
    from trainer.provenance import git_commit

    mlflow = tracker("" if LIMIT else "minimind-evolution", name, params, {"git_commit": git_commit(), "fichiers": os.path.relpath(path, ROOT)})
    track(mlflow, "log_metrics", metrics)
    if tags:
        track(mlflow, "set_tags", tags)
    track(mlflow, "end_run")


def regler():
    learner = Learner()
    probs = problems(TUNE)
    near = neighbors("30k", learner.tok, probs)
    report = {"problèmes": len(probs), "sans TTT": 0.0} | {f"taux {lr:g}": 0.0 for lr in RATES}
    for (_, p), (found, _) in zip(probs, near):
        head, body = reference(p)
        report["sans TTT"] += learner.loss(head, body) / len(probs)
        for lr in RATES:
            learner.adapt(found, lr)
            report[f"taux {lr:g}"] += learner.loss(head, body) / len(probs)
            learner.restore()
    best = min(RATES, key=lambda lr: (report[f"taux {lr:g}"], lr))
    report["taux retenu"] = best
    path = os.path.join(EVALS, "ttt_regler.json")
    json.dump(report, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)
    track_run("ttt_regler", {"neighbors": NEIGHBORS, "problems": len(probs)}, {"loss_base": report["sans TTT"]} | {f"loss_lr_{lr:g}".replace("-", "m"): report[f"taux {lr:g}"] for lr in RATES} | {"lr_kept": best}, None, path)


def mesurer():
    lr = json.load(open(os.path.join(EVALS, "ttt_regler.json"), encoding="utf-8"))["taux retenu"]
    learner = Learner()
    probs = problems(TEST)
    sets = {}
    for name in INDEXES:
        if not os.path.exists(INDEXES[name]):
            continue
        pairs = neighbors(name, learner.tok, probs)
        sets[f"voisins {name}"] = [found for found, _ in pairs]
        if name == "30k":
            sets["hasard 30k"] = [chance for _, chance in pairs]
    at = {lr: "voisins 30k"} | {rate: f"voisins 30k, taux {rate:g}" for rate in RATES if rate != lr}  # les voisins de 30k, à chaque taux
    plan = [(name, texts, lr) for name, texts in sets.items()] + [(at[rate], sets["voisins 30k"], rate) for rate in RATES if rate != lr]
    per = {"sans TTT": []} | {name: [] for name, _, _ in plan}
    seconds = 0.0
    for n, (_, p) in enumerate(probs):
        head, body = reference(p)
        per["sans TTT"].append(learner.loss(head, body))
        for name, texts, rate in plan:
            began = time.time()
            learner.adapt(texts[n], rate)
            seconds += time.time() - began
            per[name].append(learner.loss(head, body))
            learner.restore()
    mean = lambda values: sum(values) / len(values)
    report = {"problèmes": len(probs), "taux": lr, "voisins": NEIGHBORS, "secondes de TTT par problème": seconds / (len(probs) * len(plan)), "loss moyenne de la référence": {name: mean(v) for name, v in per.items()}}

    def versus(a, b):
        wins, losses = sum(x < y for x, y in zip(per[a], per[b])), sum(x > y for x, y in zip(per[a], per[b]))
        return {"plus bas": wins, "plus haut": losses, "p": sign_test(wins, losses)}

    report["problème par problème"] = {f"{a} contre {b}": versus(a, b) for a in per for b in ("sans TTT", "hasard 30k") if a != b and a != "sans TTT"}
    best = min((name for name in sets if name.startswith("voisins")), key=lambda name: report["loss moyenne de la référence"][name])
    gate = report["problème par problème"][f"{best} contre hasard 30k"]
    report["index retenu"] = best.split()[1]
    report["on écrit"] = bool(gate["plus bas"] > gate["plus haut"] and gate["p"] < 0.05 and report["loss moyenne de la référence"][best] < report["loss moyenne de la référence"]["sans TTT"])
    # lecture par proximité : ressemblance à la référence du plus proche des voisins appris (index de 30k)
    close = []
    for (_, p), texts in zip(probs, sets["voisins 30k"]):
        ref = flat(p["prompt"] + p["canonical_solution"])
        close.append(max((difflib.SequenceMatcher(None, flat(f), ref, autojunk=False).ratio() for f in texts), default=0.0))
    columns = ["sans TTT"] + [at[rate] for rate in RATES] + ["hasard 30k"]
    slices = {"< 0,3": [n for n, s in enumerate(close) if s < 0.3], "0,3 à 0,5": [n for n, s in enumerate(close) if 0.3 <= s < 0.5], "0,5 et plus": [n for n, s in enumerate(close) if s >= 0.5]}
    report["par proximité du voisin (index de 30k)"] = {label: {"problèmes": len(idx)} | ({c: mean([per[c][n] for n in idx]) for c in columns} if idx else {}) for label, idx in slices.items()}
    # déclencheur de couverture pour MBPP+ (choix.txt, point 5)
    idx = [n for n, s in enumerate(close) if s >= CLOSE]
    cover = {"problèmes avec un voisin proche": len(idx), "par taux": {}, "MBPP+ mesuré": False, "taux": None}
    if len(idx) >= MIN_CLOSE:
        base = mean([per["sans TTT"][n] for n in idx])
        for rate in RATES:
            drop = 1 - mean([per[at[rate]][n] for n in idx]) / base
            lower = sum(per[at[rate]][n] < per["sans TTT"][n] for n in idx)
            cover["par taux"][f"{rate:g}"] = {"baisse moyenne": drop, "problèmes en baisse": lower}
            if drop >= 0.10 and lower >= 0.75 * len(idx) and (cover["taux"] is None or drop > cover["par taux"][f"{cover['taux']:g}"]["baisse moyenne"]):
                cover["MBPP+ mesuré"], cover["taux"] = True, rate
    report["couverture"] = cover
    report["ressemblance du voisin le plus proche"] = close
    report["par problème"] = per
    path = os.path.join(EVALS, "ttt_mesure.json")
    json.dump(report, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k not in ("par problème", "ressemblance du voisin le plus proche")}, ensure_ascii=False, indent=1), flush=True)
    names = {"sans TTT": "base", "voisins 30k": "near_30k", "voisins tout": "near_all", "hasard 30k": "random_30k"}
    metric = lambda k: names.get(k) or "near_30k_lr_" + k.split("taux ")[1].replace("-", "m")
    metrics = {f"loss_{metric(k)}": v for k, v in report["loss moyenne de la référence"].items()} | {"ttt_seconds_per_problem": report["secondes de TTT par problème"], "close_problems": len(idx)}
    track_run("ttt_mesure", {"lr": lr, "neighbors": NEIGHBORS, "problems": len(probs)}, metrics, {"on_ecrit": str(report["on écrit"]), "index_retenu": report["index retenu"], "mbpp_pour_la_couverture": str(cover["MBPP+ mesuré"]), "taux_de_couverture": str(cover["taux"])}, path)


def settings(bench, measure):
    """(taux, index) de l'écriture pour ce banc, ou None si choix.txt ne la permet pas."""
    if bench == "corpus":
        return (measure["taux"], measure["index retenu"]) if measure["on écrit"] else None
    verdict = os.path.join(EVALS, "ttt_bilan.json")
    if os.path.exists(verdict) and json.load(open(verdict, encoding="utf-8"))["verdict"]["TTT aide"]:
        return measure["taux"], measure["index retenu"]  # TTT aide sur le banc maison : les deux bancs publics
    if bench == "mbpp" and measure["couverture"]["MBPP+ mesuré"]:
        return measure["couverture"]["taux"], "30k"  # déclencheur de couverture : MBPP+ seul
    return None


def ecrire(bench="corpus"):
    measure = json.load(open(os.path.join(EVALS, "ttt_mesure.json"), encoding="utf-8"))
    chosen = settings(bench, measure)
    if chosen is None and LIMIT:  # essais à blanc : on écrit quand même
        chosen = (measure["taux"], measure["index retenu"])
    if chosen is None:
        print(f"{bench} : choix.txt ne permet pas d'écrire (porte fermée) : rien à faire", flush=True)
        return
    rate, index = chosen
    print(f"{bench} : taux {rate:g}, index {index}", flush=True)
    from trainer.evolution import write
    from trainer.verifier import EQ, examples, run_chunks

    learner = Learner()
    torch = learner.torch
    probs = problems(TEST) if bench == "corpus" else public(bench)
    near = neighbors(index, learner.tok, probs)
    rows, began, count = [], time.time(), 1 + DRAWS
    for (n, p), (found, _) in zip(probs, near):
        prompt = p["prompt"].rstrip()
        learner.adapt(found, rate)
        greedy = write(learner.model, learner.tok, [prompt], 256, DEVICE, 96, torch.bfloat16)
        torch.manual_seed(n)
        drawn = write(learner.model, learner.tok, [prompt] * DRAWS, 256, DEVICE, 96, torch.bfloat16, 0.8)
        learner.restore()
        rows.append({"id": p["task_id"], "head": p.get("head", ""), "prompt": prompt, "test": p["test"], "checks": examples(prompt, p["entry_point"]), "candidates": greedy + drawn, "neighbors": len(found)})
    seconds = (time.time() - began) / len(rows)
    print(f"écriture : {seconds:.2f} s par problème (TTT et {count} candidats)", flush=True)
    del learner
    if DEVICE.startswith("cuda"):
        torch.cuda.empty_cache()
    jobs = [(i, j) for i, r in enumerate(rows) if r["checks"] for j in range(count)]
    ok = run_chunks([rows[i]["head"] + rows[i]["prompt"] + rows[i]["candidates"][j] + "\n" + EQ + "\n".join(rows[i]["checks"]) + "\n" for i, j in jobs], 5, workers=4)
    for r in rows:
        r["examples_ok"] = [False] * count
    for (i, j), good in zip(jobs, ok):
        rows[i]["examples_ok"][j] = good
    jobs = [(i, j) for i, r in enumerate(rows) for j in range(count) if not r["checks"] or r["examples_ok"][j]]
    ok = run_chunks([rows[i]["head"] + rows[i]["prompt"] + rows[i]["candidates"][j] + "\n\n" + rows[i]["test"] for i, j in jobs], 20, workers=4)
    for r in rows:
        r["passed"] = [False] * count
    for (i, j), good in zip(jobs, ok):
        rows[i]["passed"][j] = good
    path = os.path.join(EVALS, f"verifier_{bench}_ttt.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in ("id", "candidates", "examples_ok", "passed", "neighbors")} | {"seconds": seconds, "rate": rate, "index": index}, ensure_ascii=False) + "\n")
    print(f"{bench} : {len(rows)} problèmes écrits et jugés : glouton {sum(r['passed'][0] for r in rows)}, plafond {sum(any(r['passed']) for r in rows)}", flush=True)


def bilan(*benches):
    from comparer_rag import ascii_name, ceiling, first, pairs, rows

    house = not benches
    paths = {b: os.path.join(EVALS, f"verifier_{b}_ttt.jsonl") for b in benches or ("corpus",)}
    benches = tuple(b for b, p in paths.items() if os.path.exists(p))  # bancs publics : ceux qui ont été écrits
    if not benches:
        print("rien n'a été écrit (choix.txt ne le permettait pas) : pas de bilan", flush=True)
        return
    wide = "contexte, passe à 100 tirages"
    per, report = {}, {}
    for bench in benches:
        ttt = rows(paths[bench])
        stem = os.path.join(EVALS, f"verifier_{bench}_")
        runs = {"TTT": ttt, "ordinaire": rows(stem + "k100.jsonl"), "contexte (spread1)": rows(stem + "spread1.jsonl"), wide: rows(stem + "spread1_k100.jsonl")}
        ids = list(ttt)
        seconds = next(iter(ttt.values()))["seconds"]
        equal = min(101, max(11, round(seconds / ORDINARY[bench])))  # candidats ordinaires que paie le même temps de carte
        out = {"problèmes": len(ids), "secondes de carte par problème, TTT": seconds, "taux": next(iter(ttt.values())).get("rate"), "index": next(iter(ttt.values())).get("index")}
        for name, run in runs.items():
            width = len(next(iter(run.values()))["passed"])
            got = {"glouton": [bool(run[i]["passed"][0]) for i in ids]}
            for n in SIZES + (101,):
                if n <= width:
                    got[f"premier {n}"] = [bool(first(pairs(run[i], n))) for i in ids]
                    got[f"plafond {n}"] = [ceiling(pairs(run[i], n)) for i in ids]
            out[name] = {k: sum(v) for k, v in got.items()} | {"tirages justes (10 premiers)": sum(sum(run[i]["passed"][1:11]) for i in ids)}
            for k, v in got.items():
                per.setdefault((name, k), []).extend(v)
        whole = [bool(first(pairs(ttt[i], len(ttt[i]["passed"])))) for i in ids]
        same = [bool(first(pairs(runs["ordinaire"][i], equal))) for i in ids]
        per.setdefault(("TTT", "coût égal"), []).extend(whole)
        per.setdefault(("ordinaire", "coût égal"), []).extend(same)
        out["à coût égal"] = {"premier, TTT et tous ses candidats": sum(whole), "candidats ordinaires au même temps de carte (au plus 101)": equal, "premier, ces candidats ordinaires": sum(same)}
        report[bench] = out

    def versus(a, b):
        wins, losses = sum(x and not y for x, y in zip(per[a], per[b])), sum(y and not x for x, y in zip(per[a], per[b]))
        return {"gagnés": wins, "perdus": losses, "p": sign_test(wins, losses)}

    keys = [k for name, k in per if name == "TTT"]
    for other in ("ordinaire", "contexte (spread1)", wide):
        report[f"TTT contre {other}"] = {k: versus(("TTT", k), (other, k)) for k in keys if (other, k) in per}
    helps = report["TTT contre ordinaire"]["premier 11"]
    if house:
        beats = report["TTT contre contexte (spread1)"]["premier 11"]
        report["verdict"] = {"TTT aide": helps["gagnés"] > helps["perdus"] and helps["p"] < 0.05, "TTT fait mieux que le contexte": beats["gagnés"] > beats["perdus"] and beats["p"] < 0.05}
    else:
        report["verdict"] = {"TTT aide sur les bancs publics": helps["gagnés"] > helps["perdus"] and helps["p"] < 0.05}
    name = "ttt_bilan" if house else "ttt_bilan_" + "_".join(benches)
    path = os.path.join(EVALS, f"{name}.json")
    json.dump(report, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)
    metrics = {}
    for bench in benches:
        metrics[f"{bench}_ttt_seconds_per_problem"] = report[bench]["secondes de carte par problème, TTT"]
        for run, values in report[bench].items():
            if isinstance(values, dict):
                metrics |= {ascii_name(f"{bench} {run} {k}"): v for k, v in values.items() if isinstance(v, (int, float))}
    track_run(name, {"benches": " ".join(benches), "draws": DRAWS}, metrics, {ascii_name(k): str(v) for k, v in report["verdict"].items()}, path)


if __name__ == "__main__":
    {"regler": regler, "mesurer": mesurer, "ecrire": ecrire, "bilan": bilan}[sys.argv[1]](*sys.argv[2:])
