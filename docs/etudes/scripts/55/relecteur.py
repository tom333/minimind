"""Étude 55 : l'expert juge ses propres candidats, à la manière de Coder-Reviewer (Zhang et al. 2022,
arXiv 2211.16490). Coder : log p(candidat | énoncé), tel que l'expert l'a écrit. Reviewer : log p(docstring | code),
le code (énoncé sans sa docstring + candidat sans ses lignes de commentaire) écrit d'abord, puis l'en-tête de la
fonction répété après « # write the docstring for the above function », puis la docstring, seule notée.
Candidats : ceux des passes à 100 tirages (fiches 52 et 53) qui passent les exemples de l'énoncé, textes identiques
réunis, dans l'ordre de la table du juge de la fiche 53 (out/evals/table_juge_<banc>_fuzz.json) ; aucun : réponse
gloutonne, comme pour toutes les règles.

    python relecteur.py noter corpus mbpp humaneval   (carte : out/evals/relecteur_<banc>.json)
    python relecteur.py juger                         (processeur : règle choisie sur le banc maison, puis bancs publics)
"""

import json
import math
import os
import re
import sys
import time

ROOT = "/data/projets/perso/minimind"
sys.path.insert(0, ROOT)
ASK = "\n\n\n# write the docstring for the above function\n"
MODEL_RULES = [
    "n.coder-reviewer",
    "coder-reviewer",
    "reviewer",
    "n.coder",
    "coder",
]  # ordre = départage
BENCHES = {
    "corpus": "corpus.jsonl",
    "mbpp": "mbppplus.jsonl",
    "humaneval": "humanevalplus.jsonl",
}


def prompts(bench):
    """Énoncé exact donné à l'expert par trainer/verifier.py, par identifiant (en texte)."""
    if bench == "mbpp":
        from trainer.reecriture import practice

        return {
            str(it["task_id"]): it["prompt"].rstrip()
            for half in "AB"
            for it in practice(half)
        }
    path = os.path.join(ROOT, "dataset", "bancs", BENCHES[bench])
    return {
        str(r["task_id"]): r["prompt"].rstrip()
        for r in map(json.loads, open(path, encoding="utf-8"))
    }


def split(prompt):
    """(code avant la docstring de la dernière fonction, en-tête de cette fonction, guillemets, docstring) ou None."""
    defs = list(re.finditer(r"^def \w+\(", prompt, re.M))
    if not defs:
        return None
    start = defs[-1].start()
    q = re.search(r'"""|\'\'\'', prompt[start:])
    if not q:
        return None
    opening = start + q.start()
    closing = prompt.find(q.group(0), opening + 3)
    if closing < 0 or prompt[closing + 3 :].strip():
        return None
    line = prompt.rfind("\n", 0, opening) + 1
    return (
        prompt[:line].rstrip("\n"),
        prompt[start:line].rstrip("\n"),
        prompt[line:opening] + q.group(0),
        prompt[opening + 3 : closing],
    )


def uncommented(text):
    return "\n".join(
        line for line in text.split("\n") if not line.strip().startswith("#")
    )


def candidates(bench):
    """Par problème (ordre de la table) : textes distincts qui passent les exemples, ordre de première apparition."""
    table = json.load(
        open(
            os.path.join(ROOT, "out", "evals", f"table_juge_{bench}_fuzz.json"),
            encoding="utf-8",
        )
    )
    runs = {
        str(r["id"]): r
        for r in map(
            json.loads,
            open(
                os.path.join(ROOT, "out", "evals", f"verifier_{bench}_k100.jsonl"),
                encoding="utf-8",
            ),
        )
    }
    out = []
    for row in table["problems"]:
        r = runs[str(row["id"])]
        texts = list(
            dict.fromkeys(c for c, ok in zip(r["candidates"], r["examples_ok"]) if ok)
        )
        expert = [c for c in row["candidates"] if c["source"] == "expert"]
        assert len(texts) == len(expert), row["id"]
        out.append((row, texts, expert))
    return out[: int(os.environ.get("RELECTEUR_LIMIT", 0)) or None]  # limite : essais à blanc


def logprobs(model, tok, pairs, device, budget=8192):
    """Somme des log-probabilités de chaque suite sachant son début, et nombre de tokens de la suite."""
    import torch

    seqs = [
        (
            [tok.bos_token_id] + tok(a, add_special_tokens=False).input_ids,
            tok(b, add_special_tokens=False).input_ids,
        )
        for a, b in pairs
    ]
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]) + len(seqs[i][1]))
    out, at = [None] * len(seqs), 0
    while at < len(order):
        width = len(seqs[order[at]][0]) + len(seqs[order[at]][1])
        rows = [order[at]]
        while at + len(rows) < len(order):
            nxt = order[at + len(rows)]
            w = max(width, len(seqs[nxt][0]) + len(seqs[nxt][1]))
            if (len(rows) + 1) * w > budget:
                break
            rows.append(nxt)
            width = w
        at += len(rows)
        x = torch.zeros(len(rows), width, dtype=torch.long)
        for k, i in enumerate(rows):
            ids = seqs[i][0] + seqs[i][1]
            x[k, : len(ids)] = torch.tensor(
                ids
            )  # complété à droite : l'attention causale ne voit pas la fin
        with (
            torch.no_grad(),
            torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")
            ),
        ):
            logits = model(x.to(device)).logits
        for k, i in enumerate(rows):
            a, b = seqs[i]
            pos = torch.arange(len(a) - 1, len(a) - 1 + len(b), device=logits.device)
            lp = (
                logits[k, pos]
                .float()
                .log_softmax(-1)
                .gather(-1, torch.tensor(b, device=logits.device)[:, None])
            )
            out[i] = (lp.sum().item(), len(b))
    return out


def noter(benches, device="cuda"):
    from trainer.reecriture import load_expert

    model, tok = load_expert(device)
    for bench in benches:
        start = time.time()
        texts = prompts(bench)
        pairs, where, missing = [], [], 0
        for n, (row, cands, _) in enumerate(candidates(bench)):
            prompt = texts[str(row["id"])]
            parts = split(prompt)
            missing += parts is None
            for c, text in enumerate(cands):
                pairs.append((prompt, text))
                where.append((n, c, "coder"))
                if parts:
                    code, header, opening, doc = parts
                    pairs.append(
                        (
                            code + uncommented(text) + ASK + header + "\n" + opening,
                            doc + opening.strip(),
                        )
                    )
                    where.append((n, c, "reviewer"))
        scores = logprobs(model, tok, pairs, device)
        result = {}
        for (n, c, kind), s in zip(where, scores):
            result.setdefault(str(n), {}).setdefault(str(c), {})[kind] = s
        path = os.path.join(ROOT, "out", "evals", f"relecteur_{bench}.json")
        json.dump(
            {"bench": bench, "missing_docstring": missing, "scores": result},
            open(path, "w", encoding="utf-8"),
        )
        print(
            f"{bench} : {len(pairs)} suites notées en {(time.time() - start) / 60:.2f} min ; énoncés sans docstring lisible : {missing}",
            flush=True,
        )


def sign_test(wins, losses):
    n, k = wins + losses, min(wins, losses)
    return (
        1.0
        if n == 0
        else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
    )




def vote_rules():
    """accord et consensus fuzz domaine de la fiche 53 (docs/etudes/scripts/53/juges.py), recopiés à l'identique."""
    src = open(
        os.path.join(ROOT, "docs", "etudes", "scripts", "53", "juges.py"),
        encoding="utf-8",
    ).read()
    names = {}
    code = "\n".join(
        re.findall(
            r"^def (?:outputs|domain|accord|consensus)\(.*?(?=^\S)", src, re.M | re.S
        )
    )
    exec(compile("import json\n" + code, "juges53", "exec"), names)
    return {
        "accord": lambda row: names["accord"](row),
        "consensus fuzz domaine": lambda row: names["consensus"](
            row, keep=names["domain"](row)
        ),
    }


def choose(rule, row, expert, scores):
    if rule == "premier":
        return 0
    if rule in ("accord", "consensus fuzz domaine"):
        return VOTES[rule]({**row, "candidates": expert})
    value = []
    for c in range(len(expert)):
        s = scores[str(c)]
        coder, n = s["coder"]
        reviewer, m = s.get("reviewer", (0.0, 1))
        value.append(
            {
                "coder": coder,
                "n.coder": coder / max(n, 1),
                "reviewer": reviewer,
                "coder-reviewer": coder + reviewer,
                "n.coder-reviewer": coder / max(n, 1) + reviewer / max(m, 1),
            }[rule]
        )
    return max(range(len(expert)), key=lambda c: (value[c], -c))


def judge(bench):
    scores = json.load(
        open(
            os.path.join(ROOT, "out", "evals", f"relecteur_{bench}.json"),
            encoding="utf-8",
        )
    )["scores"]
    rules = ["premier", "accord", "consensus fuzz domaine"] + MODEL_RULES
    got = {rule: {} for rule in rules}
    chance = ceiling = 0.0
    for n, (row, cands, expert) in enumerate(candidates(bench)):
        pid = str(row["id"])
        if not expert:
            for rule in rules:
                got[rule][pid] = bool(row["greedy"])
            chance += bool(row["greedy"])
            ceiling += bool(row["greedy"])
            continue
        for rule in rules:
            got[rule][pid] = bool(
                expert[choose(rule, row, expert, scores[str(n)])]["right"]
            )
        chance += sum(c["count"] * c["right"] for c in expert) / sum(
            c["count"] for c in expert
        )
        ceiling += any(c["right"] for c in expert)
    return got, round(chance, 1), int(ceiling)


def juger():
    from trainer.evolution import track, tracker
    from trainer.provenance import git_commit

    report, per = {}, {}
    for bench in ("corpus", "mbpp", "humaneval"):
        got, chance, ceiling = judge(bench)
        per[bench] = got
        report[bench] = {"hasard": chance, "plafond": ceiling} | {
            rule: sum(v.values()) for rule, v in got.items()
        }
        print(bench, report[bench], flush=True)
        if bench == "corpus":  # la règle se choisit ici, avant toute mesure publique
            kept = max(
                MODEL_RULES, key=lambda r: (report["corpus"][r], -MODEL_RULES.index(r))
            )
            note = f"{time.strftime('%Y-%m-%d %H:%M:%S')} règle retenue sur le banc maison : {kept}\n"
            open(
                os.path.join(ROOT, "out", "nuit", "relecteur_choix.txt"),
                "a",
                encoding="utf-8",
            ).write(note)
            print(note, flush=True)
    report["règle retenue"] = kept
    for ref in ("premier", "consensus fuzz domaine"):
        wins = sum(
            per[b][kept][i] and not per[b][ref][i]
            for b in ("mbpp", "humaneval")
            for i in per[b][kept]
        )
        losses = sum(
            per[b][ref][i] and not per[b][kept][i]
            for b in ("mbpp", "humaneval")
            for i in per[b][kept]
        )
        report[f"somme publique : {kept} contre {ref}"] = {
            "gagnés": wins,
            "perdus": losses,
            "p": sign_test(wins, losses),
        }
    for b in ("corpus",):
        for ref in ("premier", "consensus fuzz domaine"):
            wins = sum(per[b][kept][i] and not per[b][ref][i] for i in per[b][kept])
            losses = sum(per[b][ref][i] and not per[b][kept][i] for i in per[b][kept])
            report[f"banc maison : {kept} contre {ref}"] = {
                "gagnés": wins,
                "perdus": losses,
                "p": sign_test(wins, losses),
            }
    verdict = report[f"somme publique : {kept} contre premier"]
    vote = report[f"somme publique : {kept} contre consensus fuzz domaine"]
    report["verdict"] = {
        "le relecteur aide": verdict["gagnés"] > verdict["perdus"]
        and verdict["p"] < 0.05,
        "le relecteur bat le vote": vote["gagnés"] > vote["perdus"]
        and vote["p"] < 0.05,
    }
    path = os.path.join(ROOT, "out", "evals", "relecteur_comparaison.json")
    json.dump(report, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    mlflow = tracker(
        "" if os.environ.get("RELECTEUR_LIMIT") else "minimind-evolution",
        "relecteur_comparaison",
        {"rules": ", ".join(MODEL_RULES), "kept": kept},
        {"git_commit": git_commit(), "fichiers": os.path.relpath(path, ROOT)},
    )
    metrics = {}
    for bench in ("corpus", "mbpp", "humaneval"):
        for rule, value in report[bench].items():
            metrics[re.sub(r"[^0-9A-Za-z]+", "_", f"{bench} {rule}").strip("_")] = value
    track(mlflow, "log_metrics", metrics)
    track(mlflow, "set_tags", {k: str(v) for k, v in report["verdict"].items()})
    track(mlflow, "end_run")


if __name__ == "__main__":
    if sys.argv[1] == "noter":
        noter(sys.argv[2:], os.environ.get("RELECTEUR_DEVICE", "cuda"))
    else:
        VOTES = vote_rules()
        juger()
