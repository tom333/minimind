"""
HumanEval+ (164) et MBPP+ (362) en un jet glouton, pour plusieurs modèles : même protocole que eval_humaneval.py et
reecriture.py (énoncé .rstrip(), BOS, 384 tokens, arrêt aux marques puis coupe), mais écrit par lots (complétés à
gauche ; en float32, même texte qu'un par un). Un modèle est un fichier de poids ou un individu d'une population
d'evolution.py (« population.pt#3 »). Note : pass@1, plus haut = mieux ; réponses dans out/evals/banc_code_<nom>.jsonl ;
avec --mlflow_experiment, un run MLflow par modèle (humaneval_plus, mbpp_plus en %, tag git_commit).

Usage : python trainer/banc_code.py nom=poids.pth@fiche.json nom=population.pt#3@fiche.json … [--device cuda]
        [--limit 0] [--compare] (compare : texte identique aux réponses gloutonnes déjà enregistrées de l'expert)
        [--mlflow_experiment minimind-evolution]
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT)

import torch
from transformers import AutoTokenizer

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer import evolution
from trainer.bac_a_sable import run_programs
from trainer.eval_experts import load_weights
from trainer.eval_humaneval import STOPS
from trainer.provenance import git_commit
from trainer.reecriture import load_jsonl, practice

evolution.finished = lambda text: any(s in text for s in STOPS)  # comme complete() : pas d'arrêt sur les lignes répétées

parser = argparse.ArgumentParser()
parser.add_argument("models", nargs="+")
parser.add_argument("--device", default="cuda")
parser.add_argument("--limit", type=int, default=0)
parser.add_argument("--batch", type=int, default=32)
parser.add_argument("--threads", type=int, default=4)
parser.add_argument("--compare", action="store_true")
parser.add_argument("--mlflow_experiment", default="", help="expérience MLflow (serveur MINIMIND_MLFLOW_URI), un run par modèle ; vide : pas d'envoi")
parser.add_argument("--ancestor", default=os.path.join(ROOT, "out", "experts", "expert-code-edu-s1_1024.pth"), help="poids de départ (forme du modèle) pour les individus d'une population")
args = parser.parse_args()
torch.set_num_threads(args.threads)
loaded = {}  # le fichier de population, chargé une fois (8 Go en float32)
he = [json.loads(line) for line in open(os.path.join(ROOT, "dataset", "bancs", "humanevalplus.jsonl"))]
mb = practice("A") + practice("B")
if args.limit:
    he, mb = he[: args.limit], mb[: args.limit]
for spec in args.models:
    name, path = spec.split("=", 1)
    path, _, fiche = path.partition("@")
    start, meta = time.time(), json.load(open(fiche))
    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "dataset", meta["tokenizer"]))
    model = MiniMindForCausalLM(MiniMindConfig(vocab_size=len(tok), **meta.get("config", {})))
    base, _, index = path.partition("#")
    if index:
        if base not in loaded:
            loaded.clear()
            loaded[base] = torch.load(base, map_location="cpu", weights_only=False)
        model.load_state_dict(load_weights(args.ancestor))
        with torch.no_grad():
            for p, w in zip(model.parameters(), loaded[base]["individuals"][int(index)]["weights"]):
                p.copy_(w)
    else:
        model.load_state_dict(load_weights(path))
    model = model.to(args.device).eval()
    texts = evolution.write(model, tok, [p["prompt"].rstrip() for p in he] + [it["prompt"].rstrip() for it in mb], 384, args.device, args.batch)
    the, tmb = texts[: len(he)], texts[len(he) :]
    if args.compare:
        ref_he = [r["completion"] for r in load_jsonl(os.path.join(ROOT, "out", "evals", "humanevalplus_reecriture-depart.jsonl"))]
        ref_mb = [r["completion"] for half in "AB" for r in load_jsonl(os.path.join(ROOT, "out", "reecriture", f"base_{half}.jsonl"))]
        print(f"texte identique à la référence : HumanEval+ {sum(a == b for a, b in zip(the, ref_he))}/{len(the)}, MBPP+ {sum(a == b for a, b in zip(tmb, ref_mb))}/{len(tmb)}", flush=True)
    ok_he = run_programs([p["prompt"].rstrip() + c + "\n\n" + p["test"] + f"\ncheck({p['entry_point']})\n" for p, c in zip(he, the)])
    ok_mb = run_programs([it["head"] + it["prompt"].rstrip() + c + "\n\n" + it["test"] for it, c in zip(mb, tmb)])
    with open(os.path.join(ROOT, "out", "evals", f"banc_code_{name}.jsonl"), "w", encoding="utf-8") as f:
        for p, c, ok in zip(he + mb, the + tmb, ok_he + ok_mb):
            f.write(json.dumps({"task_id": p["task_id"], "completion": c, "passed": ok}, ensure_ascii=False) + "\n")
    print(f"{name} : HumanEval+ {100 * sum(ok_he) / len(ok_he):.1f} % ({sum(ok_he)}/{len(ok_he)}), MBPP+ {100 * sum(ok_mb) / len(ok_mb):.1f} % ({sum(ok_mb)}/{len(ok_mb)}) ; {(time.time() - start) / 60:.1f} min", flush=True)
    params = {"model": spec, "device": args.device, "batch": args.batch, "limit": args.limit}
    mlflow = evolution.tracker(args.mlflow_experiment, name, params, {"git_commit": git_commit(), "modele": path})
    evolution.track(mlflow, "log_metrics", {"humaneval_plus": 100 * sum(ok_he) / len(ok_he), "mbpp_plus": 100 * sum(ok_mb) / len(ok_mb)})
    evolution.track(mlflow, "end_run")
    del model
