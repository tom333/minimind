"""
Réécrire les poids sans entraînement, d'après Fan et al. 2026 (« Language Models Can Rewrite Their Own Weights ») :
un échec visible (les réponses qui ne s'arrêtent pas avant la limite de tokens), la direction qui le porte dans l'état
caché d'une couche (moyenne des réponses qui bouclent moins moyenne de celles qui finissent), retirée en partie des deux
matrices par lesquelles la couche écrit sa sortie : W ← W − α·u·uᵀ·W (rang 1, sans gradient).

Problèmes d'entraînement : MBPP+ mis au format de HumanEval+ (signature de la solution de référence, énoncé et premier
exemple en docstring), coupé en deux moitiés : A pour chercher, B pour confirmer. Notes : programmes de test d'EvalPlus
exécutés dans le bac à sable. Test apparié : la même question avant et après la modification (décodage glouton).
Le test final (HumanEval+, demandes en français) n'est jamais lu ici.

Usage : cd trainer && python reecriture.py base A|B        réponses et états cachés du modèle de départ
        python reecriture.py grille                        scénario « script » : grille couches × forces sur A,
                                                           confirmation sur B, modification retenue ou retrait
"""

import argparse
import json
import math
import os
import random
import re
import sys
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from trainer.bac_a_sable import run_programs
from trainer.eval_humaneval import complete

ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(ROOT, "dataset", "bancs", "mbppplus.jsonl")
OUT = os.path.join(ROOT, "out", "reecriture")
EXPERT = os.path.join(ROOT, "out", "experts", "expert-code-edu-s1_1024.pth")
MAX_NEW = 384  # même budget que le test final HumanEval+


def practice(half):
    """Les problèmes MBPP+ d'une moitié (A : rangs pairs, B : rangs impairs), au format de HumanEval+."""
    items = []
    for i, row in enumerate(json.loads(line) for line in open(DATA, encoding="utf-8")):
        if "AB"[i % 2] != half:
            continue
        name = re.search(r"assertion\((\w+)\(\*inp\)", row["test"]).group(1)
        sig = re.search(rf"^def {name}\(.*\):", row["code"], re.M)
        if not sig:
            continue
        imports = "".join(
            line + "\n"
            for line in row["code"].split("\n")
            if line.startswith(("import ", "from "))
        )
        prompt = f'{imports}\n\n{sig.group(0)}\n    """{row["prompt"]}\n    {row["test_list"][0]}\n    """\n'
        head = "".join(line + "\n" for line in row["test_imports"])
        items.append(
            {
                "task_id": row["task_id"],
                "prompt": prompt,
                "head": head,
                "test": row["test"],
            }
        )
    return items


def answers(model, tok, items, device):
    """Réponses gloutonnes, notées dans le bac à sable ; « finie » si une marque d'arrêt arrive avant la limite."""
    texts = [
        complete(model, tok, it["prompt"].rstrip(), MAX_NEW, device) for it in items
    ]
    passed = run_programs(
        [
            it["head"] + it["prompt"].rstrip() + c + "\n\n" + it["test"]
            for it, c in zip(items, texts)
        ]
    )
    done = [
        len(tok(c, add_special_tokens=False).input_ids) < MAX_NEW - 12 for c in texts
    ]
    return [
        {"task_id": it["task_id"], "completion": c, "passed": p, "finished": d}
        for it, c, p, d in zip(items, texts, passed, done)
    ]


@torch.no_grad()
def hidden_means(model, tok, items, results, device):
    """État caché moyen de chaque couche sur les tokens de chaque réponse (lecture forcée) : tenseur (réponses, couches, dim)."""
    layers, means = model.model.layers, []
    for it, r in zip(items, results):
        prompt = [tok.bos_token_id] + tok(
            it["prompt"].rstrip(), add_special_tokens=False
        ).input_ids
        ids = prompt + tok(r["completion"], add_special_tokens=False).input_ids
        seen = []
        hooks = [
            layer.register_forward_hook(
                lambda m, a, out: seen.append(
                    out[0][0, len(prompt) - 1 :].float().mean(0).cpu()
                )
            )
            for layer in layers
        ]
        model(torch.tensor([ids], device=device))
        for h in hooks:
            h.remove()
        means.append(torch.stack(seen))
    return torch.stack(means)


def directions(means, results):
    """Pour chaque couche : direction unité des réponses qui finissent vers celles qui bouclent, et séparation (écart
    des moyennes projetées divisé par l'écart type commun : plus grand = les deux sortes de réponses se distinguent mieux)."""
    loop = torch.tensor([not r["finished"] for r in results])
    diff = means[loop].mean(0) - means[~loop].mean(0)
    u = diff / diff.norm(dim=-1, keepdim=True)
    proj = torch.einsum("nld,ld->nl", means, u)
    spread = torch.sqrt((proj[loop].var(0) + proj[~loop].var(0)) / 2)
    return u, (proj[loop].mean(0) - proj[~loop].mean(0)) / spread


@torch.no_grad()
def edit(model, changes):
    """Applique [(couche, α, u)] : W ← W − α·u·uᵀ·W sur les matrices de sortie de l'attention et du MLP de la couche.
    Rend les tenseurs d'origine (pour revenir en arrière avec restore)."""
    saved = []
    for layer, alpha, u in changes:
        block = model.model.layers[layer]
        for w in (block.self_attn.o_proj.weight, block.mlp.down_proj.weight):
            saved.append((w, w.detach().clone()))
            v = u.to(w.device, w.dtype)
            w -= alpha * torch.outer(v, v @ w)
    return saved


@torch.no_grad()
def restore(saved):
    for w, original in saved:
        w.copy_(original)


def paired(base, new):
    """Test apparié sur les mêmes problèmes : écart de réussite δ (points), erreur type, faux → juste, juste → faux, boucles."""
    d = [int(n["passed"]) - int(b["passed"]) for b, n in zip(base, new)]
    m = len(d)
    delta = sum(d) / m
    se = math.sqrt(sum((x - delta) ** 2 for x in d) / (m * (m - 1))) if m > 1 else 0.0
    return {
        "delta": 100 * delta,
        "se": 100 * se,
        "faux_juste": d.count(1),
        "juste_faux": d.count(-1),
        "reussis": sum(n["passed"] for n in new),
        "boucles_avant": sum(not b["finished"] for b in base),
        "boucles_apres": sum(not n["finished"] for n in new),
        "n": m,
    }


def load_expert(device, path=EXPERT):
    from transformers import AutoTokenizer

    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    from trainer.eval_experts import load_weights

    tok = AutoTokenizer.from_pretrained(
        os.path.join(ROOT, "dataset", "code", "tokenizer_fr65_16k_code")
    )
    model = MiniMindForCausalLM(
        MiniMindConfig(vocab_size=len(tok), hidden_size=1024, num_hidden_layers=18)
    )
    model.load_state_dict(load_weights(path))
    return model.to(device).eval(), tok


def save_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["base", "grille", "essai", "appliquer"])
    parser.add_argument("half", nargs="?", default="A")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--changes",
        default="[]",
        help='essai : [[couche, α, "boucle" | "boucle@L" | fichier.pt | fichier.pt#L], …]',
    )
    parser.add_argument(
        "--subset", default="tri", help="essai : tri (problèmes de tri de A), A ou B"
    )
    parser.add_argument(
        "--name", default="essai", help="essai : nom des réponses enregistrées"
    )
    parser.add_argument(
        "--modif", default="", help="appliquer : modification enregistrée (.pt)"
    )
    args = parser.parse_args()
    os.makedirs(OUT, exist_ok=True)
    model, tok = load_expert(args.device)
    start = time.time()
    if args.action == "appliquer":  # poids modifiés, pour le test final
        changes = torch.load(os.path.join(OUT, args.modif))["changes"]
        edit(model, changes)
        name = os.path.splitext(args.modif)[0]
        path = os.path.join(
            ROOT, "out", "experts", f"expert-code-edu-s1-{name}_1024.pth"
        )
        torch.save({k: v.half().cpu() for k, v in model.state_dict().items()}, path)
        print(
            f"poids modifiés écrits : {path} ({len(changes)} modification(s))",
            flush=True,
        )
        sys.exit(0)
    if (
        args.action == "essai"
    ):  # une passe de test apparié, pour le scénario où j'édite moi-même
        base_a = load_jsonl(os.path.join(OUT, "base_A.jsonl"))
        u, _ = directions(torch.load(os.path.join(OUT, "hidden_A.pt")), base_a)
        changes = []
        for layer, alpha, spec in json.loads(args.changes):
            if spec.startswith("boucle"):
                vec = u[int(spec.split("@")[1]) if "@" in spec else layer]
            else:
                path, _, row = spec.partition("#")  # fichier.pt#L : ligne L d'une matrice (couches, dim)
                vec = torch.load(os.path.join(OUT, path))
                vec = vec[int(row)] if row else vec
            changes.append((layer, alpha, vec / vec.norm()))
        if args.subset == "B":
            items, base = practice("B"), load_jsonl(os.path.join(OUT, "base_B.jsonl"))
        else:
            items, base = practice("A"), base_a
            if args.subset == "tri":
                keep = [
                    i for i, r in enumerate(base) if r["passed"] or not r["finished"]
                ]
                rest = [i for i in range(len(base)) if i not in keep]
                keep = sorted(keep + random.Random(0).sample(rest, min(30, len(rest))))
                items, base = [items[i] for i in keep], [base[i] for i in keep]
        edit(model, changes)
        new = answers(model, tok, items, args.device)
        save_jsonl(os.path.join(OUT, f"essai_{args.name}.jsonl"), new)
        torch.save({"changes": changes}, os.path.join(OUT, f"modif_{args.name}.pt"))
        stats = paired(base, new)
        with open(os.path.join(OUT, "session_editeur.log"), "a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "nom": args.name,
                        "subset": args.subset,
                        "changes": json.loads(args.changes),
                        **stats,
                    }
                )
                + "\n"
            )
        print(json.dumps(stats), f"en {(time.time() - start) / 60:.1f} min", flush=True)
        sys.exit(0)
    if (
        args.action == "base"
    ):  # réponses du modèle de départ et états cachés moyens (diagnostic de départ)
        items = practice(args.half)
        results = answers(model, tok, items, args.device)
        save_jsonl(os.path.join(OUT, f"base_{args.half}.jsonl"), results)
        torch.save(
            hidden_means(model, tok, items, results, args.device),
            os.path.join(OUT, f"hidden_{args.half}.pt"),
        )
        print(
            f"moitié {args.half} : {sum(r['passed'] for r in results)}/{len(results)} réussis, "
            f"{sum(not r['finished'] for r in results)} réponses à court de tokens, en {(time.time() - start) / 60:.0f} min",
            flush=True,
        )
    else:  # scénario « script » : grille aveugle de couches et de forces, 20 passes sur A, confirmation sur B
        items_a, base_a = practice("A"), load_jsonl(os.path.join(OUT, "base_A.jsonl"))
        u, sep = directions(torch.load(os.path.join(OUT, "hidden_A.pt")), base_a)
        print(
            "séparation par couche :",
            " ".join(f"{i}:{s:.2f}" for i, s in enumerate(sep.tolist())),
            flush=True,
        )
        # problèmes de tri : tous ceux que le départ réussit ou qui bouclent, et 30 autres échecs tirés au hasard
        keep = [i for i, r in enumerate(base_a) if r["passed"] or not r["finished"]]
        rest = [i for i in range(len(base_a)) if i not in keep]
        keep = sorted(keep + random.Random(0).sample(rest, min(30, len(rest))))
        sub, sub_base = [items_a[i] for i in keep], [base_a[i] for i in keep]
        grid = []
        for layer in (0, 4, 8, 12, 16):
            for alpha in (0.05, 0.1, 0.2, 0.4):
                saved = edit(model, [(layer, alpha, u[layer])])
                stats = paired(sub_base, answers(model, tok, sub, args.device))
                restore(saved)
                grid.append({"couche": layer, "alpha": alpha, **stats})
                print(json.dumps(grid[-1]), flush=True)
        save_jsonl(os.path.join(OUT, "grille_script.jsonl"), grid)
        # règle fixée d'avance : pas de perte de réussite, moins de boucles ; meilleur = plus de réussis, puis moins de boucles
        ok = [
            g
            for g in grid
            if g["delta"] >= 0 and g["boucles_apres"] < g["boucles_avant"]
        ]
        if not ok:
            print("aucune modification ne satisfait la règle : retrait", flush=True)
            sys.exit(0)
        best = max(ok, key=lambda g: (g["reussis"], -g["boucles_apres"]))
        items_b, base_b = practice("B"), load_jsonl(os.path.join(OUT, "base_B.jsonl"))
        saved = edit(model, [(best["couche"], best["alpha"], u[best["couche"]])])
        stats_b = paired(base_b, answers(model, tok, items_b, args.device))
        print("confirmation sur B :", json.dumps({**best, "B": stats_b}), flush=True)
        if (
            stats_b["delta"] >= 0
            and stats_b["boucles_apres"] < stats_b["boucles_avant"]
        ):
            torch.save(
                {"changes": [(best["couche"], best["alpha"], u[best["couche"]])]},
                os.path.join(OUT, "modif_script.pt"),
            )
            print(
                f"modification retenue : couche {best['couche']}, α {best['alpha']}",
                flush=True,
            )
        else:
            print("la confirmation sur B ne la soutient pas : retrait", flush=True)
        print(f"en {(time.time() - start) / 60:.0f} min", flush=True)
