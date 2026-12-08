"""
Le système vérifie son propre code, sans entraînement : l'expert code écrit plusieurs corps candidats (sa réponse
gloutonne, puis k tirages), chacun est exécuté dans le bac à sable sur les exemples que donne l'énoncé (lignes >>> de
la docstring ou « f(x) ==> y » pour HumanEval+, l'assert d'exemple pour MBPP+), et le système garde le premier qui les
passe ; la réponse gloutonne s'il n'y a pas d'exemple ou si aucun candidat ne les passe. Les tests cachés ne servent
qu'à noter : le choix du système, et chaque candidat (plafond : au moins un candidat juste).

Avec --batch, les tirages sont écrits par lots (trainer/evolution.py:write : cache écrit sur place, une écriture finie
quitte le lot, arrêt aussi quand une ligne se répète quatre fois), et --passing_only ne note aux tests cachés que les
candidats qui passent les exemples de l'énoncé (tous, pour un problème sans exemple) : de quoi tirer 100 candidats par
problème. Chaque programme distinct n'est exécuté qu'une fois.

Usage : cd trainer && python verifier.py humaneval|mbpp [--k 10] [--device cuda]
        python verifier.py mbpp --k 100 --batch 96 --dtype bfloat16 --max_new 256 --workers 6 --passing_only --name verifier_mbpp_k100
        python verifier.py corpus|modules|bogues --k 100 --batch 96 …   (bancs maison de corpus/banc_corpus.py, corpus/modules.py et corpus/bogues.py ; --batch obligatoire : la
                                                           réponse gloutonne y est écrite avec les tirages)
        python verifier.py mbpp --k 10 --batch 96 --retrieve 2 …   (les 2 fonctions de l'index les plus proches de
                                                           l'énoncé sont écrites avant lui ; réponse gloutonne réécrite)
        python verifier.py mbpp --k 10 --batch 96 --weights ../out/evolution/niches_s1_temoin7_1024.pth …
                                                          (une lignée de la fiche 50 écrit à la place de l'expert,
                                                           réponse gloutonne comprise)
        python verifier.py bogues --k 0 --batch 96 --max_new 512 --rope ../out/evolution/rope_s1_meilleur.json …
                                                          (tables RoPE d'un génome de trainer/genes_rope.py, ou d'un
                                                           schéma connu : identite, pi, ntk, yarn ; réponse gloutonne
                                                           comprise ; avec --min_tokens 1793 à l'étude 60)
        python verifier.py bogues --k 0 --batch 96 --max_new 512 --min_tokens 1793 --window 1792 …
                                                          (énoncés de plus de 1 792 tokens seulement, dont le modèle ne
                                                           lit que les 1 792 derniers ; les programmes notés gardent
                                                           l'énoncé entier)
        python verifier.py bogues --k 100 --batch 96 --max_new 512 --problems ../docs/etudes/scripts/62/paires.txt …
                                                          (les seuls problèmes listés, un identifiant par ligne : les
                                                           paires de marches de l'étude 62)
"""

import argparse
import ast
import builtins
import difflib
import doctest
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from trainer.bac_a_sable import run_programs
from trainer.eval_humaneval import STOPS, cut

ROOT = os.path.join(os.path.dirname(__file__), "..")
EQ = """
def _eq(a, b):
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and abs(a - b) <= 1e-6 * max(1.0, abs(b))
    return a == b or (isinstance(a, tuple) and list(a) == b)
"""


def examples(prompt, entry):
    """Vérifications tirées de l'énoncé (jamais des tests cachés) : instructions assert exécutables. Un exemple est gardé
    s'il est du Python valide qui n'appelle que la fonction et des fonctions de base, avec une sortie littérale."""
    allowed = {entry} | set(dir(builtins))
    uncomment = lambda text: re.sub(r"\s+#.*$", "", text.strip())

    def plain(code, mode):
        try:
            tree = ast.parse(code, mode=mode)
        except SyntaxError:
            return False
        return all(n.id in allowed for n in ast.walk(tree) if isinstance(n, ast.Name))

    pairs = []
    try:
        found = doctest.DocTestParser().get_examples(prompt)
    except ValueError:  # docstring mal indenté (fichier entier du banc « bogues ») : pas d'exemple doctest lisible
        found = []
    for e in found:
        want = "\n".join(
            line
            for line in e.want.split("\n")
            if '"""' not in line and "'''" not in line
        )
        pairs.append((uncomment(e.source), uncomment(want)))
    arrow = re.compile(
        rf"^\s*({re.escape(entry)}\(.*\))\s*(?:==>|=>|==|->|➞|should return|returns?)\s*(.+?)\s*$",
        re.M,
    )
    pairs += [
        (m.group(1), uncomment(m.group(2)).rstrip(".")) for m in arrow.finditer(prompt)
    ]
    # MBPP+ : l'assert d'exemple de la docstring (gardé s'il compile)
    checks = [uncomment(line) for line in re.findall(r"^\s+(assert .+)$", prompt, re.M)]
    checks = [c for c in checks if plain(c, "exec")]
    for src, want in pairs:
        try:
            ast.literal_eval(want)  # la sortie attendue doit être une valeur littérale
        except (ValueError, SyntaxError):
            continue
        if plain(src, "eval"):
            checks.append(f"assert _eq({src}, {want})")
    return checks


def sample(model, tok, prompt, k, max_new, device, temperature=0.8, top_p=0.95):
    """k complétions de code tirées en un seul lot, coupées aux marques d'arrêt."""
    ids = [tok.bos_token_id] + tok(prompt, add_special_tokens=False).input_ids
    stop = lambda text: any(s in text for s in STOPS)
    return [cut(t) for t in sample_ids(model, tok, ids, k, max_new, device, temperature, top_p, stop)]


@torch.no_grad()
def sample_ids(model, tok, ids, k, max_new, device, temperature=0.8, top_p=0.95, stop=None):
    """k suites de ids tirées en un seul lot (même contexte, cache partagé par ligne), jusqu'à EOS ou stop(texte)."""
    res = model(
        torch.tensor([ids] * k, device=device), use_cache=True, logits_to_keep=1
    )
    out, done = [[] for _ in range(k)], [False] * k
    for i in range(max_new):
        probs = (res.logits[:, -1].float() / temperature).softmax(-1)
        sorted_p, order = probs.sort(-1, descending=True)
        sorted_p[(sorted_p.cumsum(-1) - sorted_p) > top_p] = (
            0  # top-p : le plus petit ensemble de masse top_p
        )
        nxt = order.gather(-1, torch.multinomial(sorted_p, 1))
        for row, t in enumerate(nxt[:, 0].tolist()):
            if not done[row]:
                done[row] = t == tok.eos_token_id
                out[row] += [] if done[row] else [t]
        if stop and i % 8 == 7:
            done = [d or stop(tok.decode(o)) for d, o in zip(done, out)]
        if all(done):
            break
        res = model(
            nxt, past_key_values=res.past_key_values, use_cache=True, logits_to_keep=1
        )
    return [tok.decode(o) for o in out]


def run_chunks(programs, timeout, size=200, workers=1):
    """Programmes exécutés dans le bac à sable par paquets (les tests de HumanEval+ peuvent être gros), `workers`
    conteneurs à la fois ; chaque programme distinct n'est exécuté qu'une fois."""
    unique = list(dict.fromkeys(programs))
    chunks = [unique[i : i + size] for i in range(0, len(unique), size)]
    with ThreadPoolExecutor(workers) as pool:
        parts = pool.map(lambda chunk: run_programs(chunk, timeout), chunks)
        results = dict(zip(unique, (ok for part in parts for ok in part)))
    return [results[p] for p in programs]


def context(p, j):
    """Fonctions de l'index écrites avant l'énoncé pour le candidat j (0 : glouton) ; vide sans --retrieve."""
    return p["contexts"][j] if "contexts" in p else ""


def last_tokens(tok, text, window):
    """Ce que lit un modèle à fenêtre bornée : les `window` derniers tokens du texte (sans BOS), ou le texte entier s'il
    est plus court ou si `window` vaut 0."""
    if not window:
        return text
    ids = tok(text, add_special_tokens=False).input_ids
    return tok.decode(ids[-window:]) if len(ids) > window else text


if __name__ == "__main__":
    from trainer.reecriture import load_expert, load_jsonl, practice

    parser = argparse.ArgumentParser()
    parser.add_argument("bench", choices=["humaneval", "mbpp", "corpus", "modules", "bogues"])
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--limit", type=int, default=0, help="nombre de problèmes (0 = tous)"
    )
    parser.add_argument("--batch", type=int, default=0, help="tirages écrits par lots de cette taille (0 : un lot de k tirages par problème, comme à la fiche 45)")
    parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"], help="précision de l'écriture par lots sur la carte")
    parser.add_argument("--max_new", type=int, default=384, help="tokens écrits au plus par tirage")
    parser.add_argument("--workers", type=int, default=1, help="conteneurs du bac à sable lancés à la fois")
    parser.add_argument("--passing_only", action="store_true", help="tests cachés pour les seuls candidats qui passent les exemples de l'énoncé (tous, sans exemple)")
    parser.add_argument("--name", default="", help="nom du fichier de sortie (out/evals/<nom>.jsonl) et du run MLflow ; vide : verifier_<banc>, sans suivi")
    parser.add_argument("--retrieve", type=int, default=0, help="fonctions de l'index (corpus/recherche.py) écrites avant l'énoncé, la plus proche en dernier ; 0 : aucune")
    parser.add_argument("--index", default=os.path.join(ROOT, "dataset", "code", "voir", "fonctions.jsonl"), help="index de --retrieve")
    parser.add_argument("--context_tokens", type=int, default=150, help="--retrieve : une fonction plus longue (en tokens) est passée")
    parser.add_argument("--random_context", action="store_true", help="--retrieve : témoin, 20 fonctions de l'index tirées au hasard (graine : rang du problème) à la place des plus proches")
    parser.add_argument("--spread", action="store_true", help="--retrieve : chaque candidat reçoit d'autres voisins (le glouton les premiers, puis les suivants, en boucle)")
    parser.add_argument("--query", default="enonce", choices=["enonce", "nom3", "brouillon", "reference"], help="--retrieve : requête = nom + énoncé ; nom3 : les mots du nom comptent trois fois ; brouillon : + la réponse gloutonne ordinaire, écrite d'abord ; reference : la solution cachée (banc maison, plafond d'une meilleure requête, les quasi-copies ne sont pas montrées)")
    parser.add_argument("--index_size", type=int, default=0, help="--retrieve : ne garder que ce nombre de fonctions de l'index, tirées au hasard (graine 0) ; 0 : toutes")
    parser.add_argument("--weights", default="", help="poids chargés à la place de l'expert (une lignée de la fiche 50) ; leur réponse gloutonne est écrite ici, avec les tirages")
    parser.add_argument("--seed", type=int, default=0, help="--batch : graine des tirages (une autre graine donne d'autres tirages des mêmes énoncés)")
    parser.add_argument("--rope", default="", help="tables RoPE à la place de celles de l'expert : génome écrit par trainer/genes_rope.py (.json) ou schéma connu (identite, pi, ntk, yarn : allongement ×4), pour tous les problèmes : avec --min_tokens 1793, les seuls énoncés longs (étude 60) ; réponse gloutonne réécrite")
    parser.add_argument("--min_tokens", type=int, default=0, help="seulement les problèmes dont l'énoncé a au moins ce nombre de tokens (sans BOS) ; 0 : tous")
    parser.add_argument("--problems", default="", help="fichier d'identifiants, un par ligne : seulement ces problèmes, dans l'ordre du banc (étude 62) ; vide : tous")
    parser.add_argument("--window", type=int, default=0, help="le modèle ne lit que les --window derniers tokens de son texte (énoncé, et fonctions de --retrieve) ; les programmes notés gardent l'énoncé entier ; réponse gloutonne réécrite ; 0 : tout")
    parser.add_argument("--mlflow_experiment", default="minimind-evolution", help="expérience MLflow du run --name (serveur MINIMIND_MLFLOW_URI) ; vide : pas de suivi")
    args = parser.parse_args()
    if (args.bench in ("corpus", "modules", "bogues") or args.retrieve or args.weights or args.rope or args.window) and not args.batch:
        parser.error("corpus, modules, bogues, --retrieve, --weights, --rope, --window : --batch obligatoire")
    if args.query == "reference" and args.bench != "corpus":
        parser.error("--query reference : banc maison seulement")
    start = time.time()
    model, tok = load_expert(args.device, args.weights) if args.weights else load_expert(args.device)
    if args.rope:  # tables RoPE d'un génome (trainer/genes_rope.py) ou d'un schéma connu, à la place de celles de l'expert
        from trainer.genes_rope import install, load_genome

        install(model, load_genome(args.rope, model))

    def written(prompts, temperature=0.0):
        """Écriture par lots (evolution.write) de ce que lit le modèle : chaque texte réduit à ses --window derniers
        tokens."""
        from trainer.evolution import write

        return write(model, tok, [last_tokens(tok, p, args.window) for p in prompts], args.max_new, args.device, args.batch, getattr(torch, args.dtype), temperature)

    if (
        args.bench == "humaneval"
    ):  # réponses gloutonnes déjà écrites par le même expert, sur la même carte
        rows = [
            json.loads(line)
            for line in open(
                os.path.join(ROOT, "dataset", "bancs", "humanevalplus.jsonl")
            )
        ]
        greedy = {
            r["task_id"]: r["completion"]
            for r in load_jsonl(
                os.path.join(
                    ROOT, "out", "evals", "humanevalplus_reecriture-depart.jsonl"
                )
            )
        }
        probs = [
            {
                "id": r["task_id"],
                "prompt": r["prompt"].rstrip(),
                "head": "",
                "entry": r["entry_point"],
                "test": r["test"] + f"\ncheck({r['entry_point']})\n",
                "greedy": greedy[r["task_id"]],
            }
            for r in rows
        ]
    elif args.bench in ("corpus", "modules", "bogues"):  # bancs maison (corpus/banc_corpus.py, modules.py, bogues.py) : réponse gloutonne écrite ici
        probs = [
            {"id": r["task_id"], "prompt": r["prompt"].rstrip(), "head": "", "entry": r["entry_point"], "test": r["test"], "greedy": None, "reference": r["prompt"] + r["canonical_solution"]}
            for r in map(json.loads, open(os.path.join(ROOT, "dataset", "bancs", f"{args.bench}.jsonl"), encoding="utf-8"))
        ]
    else:
        probs = []
        for half in "AB":
            base = load_jsonl(
                os.path.join(ROOT, "out", "reecriture", f"base_{half}.jsonl")
            )
            for it, b in zip(practice(half), base):
                probs.append(
                    {
                        "id": it["task_id"],
                        "prompt": it["prompt"].rstrip(),
                        "head": it["head"],
                        "entry": "",
                        "test": it["test"],
                        "greedy": b["completion"],
                    }
                )
    if args.problems:  # liste fixée d'avance ; un identifiant absent du banc est une erreur
        keep = set(open(args.problems, encoding="utf-8").read().split())
        unknown = keep - {p["id"] for p in probs}
        if unknown:
            parser.error(f"--problems : {len(unknown)} identifiants absents du banc {args.bench}, dont {min(unknown)}")
        probs = [p for p in probs if p["id"] in keep]
    if args.min_tokens:  # énoncés longs seulement
        probs = [p for p in probs if len(tok(p["prompt"], add_special_tokens=False).input_ids) >= args.min_tokens]
    probs = probs[: args.limit] if args.limit else probs
    if args.weights or args.rope or args.window:  # les réponses gloutonnes déjà écrites sont celles de l'expert tel quel : celles-ci sont écrites ici
        for p in probs:
            p["greedy"] = None
    drafted, drafting = 0, 0.0  # --query brouillon : brouillons écrits ici, et leurs minutes de carte
    if args.retrieve:  # l'énoncé est précédé des fonctions de l'index les plus proches ; la réponse gloutonne est réécrite
        from corpus.recherche import Index

        functions = [json.loads(line) for line in open(args.index, encoding="utf-8")]
        if args.index_size:  # courbe de taille : un sous-ensemble tiré au hasard
            import random

            functions = random.Random(0).sample(functions, args.index_size)
        index = Index(functions)
        entries = [p["entry"] or re.findall(r"^def (\w+)\(", p["prompt"], re.M)[-1] for p in probs]
        queries = [e + " " + p["head"] + p["prompt"] for e, p in zip(entries, probs)]
        if args.query == "brouillon":  # la réponse gloutonne ordinaire, écrite d'abord sans contexte, complète la requête
            began = time.time()
            drafts = [p for p in probs if p["greedy"] is None]
            for p, text in zip(drafts, written([p["prompt"] for p in drafts])):
                p["greedy"] = text
            drafted, drafting = len(drafts), (time.time() - began) / 60
            queries = [q + "\n" + p["greedy"] for q, p in zip(queries, probs)]
        if args.query == "reference":  # plafond d'une meilleure requête : la solution cachée cherche ses voisins
            queries = [p["reference"] for p in probs]
        ranked = index.top(queries, 20, [{e} for e in entries], entries if args.query == "nom3" else None)
        if args.random_context:  # témoin : mêmes longueurs, même index, sans rapport avec l'énoncé
            import random

            ranked = [random.Random(n).sample(range(len(index.sources)), 20) for n in range(len(probs))]
        for p, rows in zip(probs, ranked):
            near = [index.sources[j] for j in rows if len(tok(index.sources[j], add_special_tokens=False).input_ids) <= args.context_tokens]
            if args.query == "reference":  # un voisin qui est presque la solution n'est jamais montré
                flat = " ".join(p["reference"].split())
                near = [f for f in near if difflib.SequenceMatcher(None, " ".join(f.split()), flat, autojunk=False).ratio() < 0.9]
            r = args.retrieve
            picks = [[near[(j * r + i) % len(near)] for i in range(r)] if args.spread and near else near[:r] for j in range(args.k + 1)]
            p["contexts"] = ["".join(f.rstrip() + "\n\n\n" for f in reversed(pick)) for pick in picks]  # un par candidat, glouton en tête
            p["prompt"] = p["prompt"].lstrip("\n")  # deux lignes vides entre la dernière fonction et l'énoncé
            p["greedy"] = None
    name = args.name or f"verifier_{args.bench}"
    out_path = os.path.join(ROOT, "out", "evals", f"{name}.jsonl")
    mlflow = None
    if args.name:  # pas d'artefact : chemin du fichier en tag
        from trainer.evolution import track, tracker
        from trainer.provenance import git_commit

        tags = {"git_commit": git_commit(), "fichiers": os.path.relpath(out_path, ROOT)}
        mlflow = tracker(args.mlflow_experiment, name, vars(args), tags)
    if args.batch:
        began = time.time()
        missing = [p for p in probs if p["greedy"] is None]
        for p, text in zip(missing, written([context(p, 0) + p["prompt"] for p in missing])):
            p["greedy"] = text
        torch.manual_seed(args.seed)
        prompts = [context(p, 1 + d) + p["prompt"] for p in probs for d in range(args.k)]
        drawn = written(prompts, 0.8)
        writing = (time.time() - began) / 60 + drafting  # carte seule : ni chargement, ni index
        print(f"écriture : {writing:.2f} min pour {len(missing) + drafted} réponses gloutonnes et {len(prompts)} tirages", flush=True)
        if mlflow:
            track(mlflow, "log_metric", "writing_minutes", writing)
    for n, p in enumerate(probs):
        if args.batch:
            p["candidates"] = [p["greedy"]] + drawn[n * args.k : (n + 1) * args.k]
        else:
            torch.manual_seed(n)
            p["candidates"] = [p["greedy"]] + sample(
                model, tok, p["prompt"], args.k, args.max_new, args.device
            )
        entry = p["entry"] or re.findall(r"^def (\w+)\(", p["prompt"], re.M)[-1]
        p["checks"] = examples(p["prompt"], entry)
    del model  # la carte est rendue avant les exécutions
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
    print(f"tirages faits en {(time.time() - start) / 60:.0f} min", flush=True)
    # 1. vérification par les exemples de l'énoncé
    jobs = [
        (i, j)
        for i, p in enumerate(probs)
        if p["checks"]
        for j in range(len(p["candidates"]))
    ]
    ok = run_chunks(
        [
            probs[i]["head"]
            + context(probs[i], j)
            + probs[i]["prompt"]
            + probs[i]["candidates"][j]
            + "\n"
            + EQ
            + "\n".join(probs[i]["checks"])
            + "\n"
            for i, j in jobs
        ],
        5,
        workers=args.workers,
    )
    for p in probs:
        p["examples_ok"] = [False] * len(p["candidates"])
    for (i, j), good in zip(jobs, ok):
        probs[i]["examples_ok"][j] = good
    # 2. notes par les tests cachés, pour chaque candidat
    jobs = [
        (i, j)
        for i, p in enumerate(probs)
        for j in range(len(p["candidates"]))
        if not (args.passing_only and p["checks"]) or p["examples_ok"][j]
    ]
    ok = run_chunks(
        [
            probs[i]["head"]
            + context(probs[i], j)
            + probs[i]["prompt"]
            + probs[i]["candidates"][j]
            + "\n\n"
            + probs[i]["test"]
            for i, j in jobs
        ],
        20,
        workers=args.workers,
    )
    for p in probs:
        p["passed"] = [False] * len(p["candidates"])
    for (i, j), good in zip(jobs, ok):
        probs[i]["passed"][j] = good
    for p in probs:
        p["choice"] = next((j for j, good in enumerate(p["examples_ok"]) if good), 0)
    n = len(probs)
    greedy_ok = sum(p["passed"][0] for p in probs)
    system_ok = sum(p["passed"][p["choice"]] for p in probs)
    ceiling = sum(any(p["passed"]) for p in probs)
    false_pos = sum(
        p["examples_ok"][p["choice"]] and not p["passed"][p["choice"]] for p in probs
    )
    print(
        f"{args.bench} : glouton {100 * greedy_ok / n:.1f} % ({greedy_ok}/{n}) ; système qui vérifie {100 * system_ok / n:.1f} % "
        f"({system_ok}/{n}) ; plafond (un candidat juste parmi {args.k + 1}) {100 * ceiling / n:.1f} % ({ceiling}/{n}) ; "
        f"problèmes avec exemples {sum(bool(p['checks']) for p in probs)} ; choix différent du glouton {sum(p['choice'] > 0 for p in probs)} ; "
        f"exemples passés mais tests cachés ratés {false_pos} ; en {(time.time() - start) / 60:.0f} min",
        flush=True,
    )
    if mlflow:
        measures = {"problems": n, "greedy": greedy_ok, "system": system_ok, "ceiling": ceiling, "false_positives": false_pos}
        measures |= {"with_examples": sum(bool(p["checks"]) for p in probs), "minutes": (time.time() - start) / 60}
        track(mlflow, "log_metrics", measures)
        track(mlflow, "end_run")
    with open(out_path, "w", encoding="utf-8") as f:
        for p in probs:
            f.write(
                json.dumps(
                    {
                        k: p[k]
                        for k in (
                            "id",
                            "checks",
                            "candidates",
                            "examples_ok",
                            "passed",
                            "choice",
                            "contexts",
                        )
                        if k in p
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
