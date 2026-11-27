"""
Experts : que valent des modèles spécialisés, seuls, routés, ou en collaboration ?

Chaque expert est une copie d'un même modèle de base qui a continué son entraînement sur une partie du corpus (langue
ou source ; option --part de train_pretrain.py). Sur les cinq jeux de test, en bits par octet (plus bas = mieux) :
  - chaque modèle seul (dont les témoins : la base, ou la base prolongée sur tout le corpus à calcul égal) ;
  - routage idéal    : pour chaque bloc de texte, l'expert qui le prédit le mieux (borne d'un routeur parfait) ;
  - routage causal   : à chaque token, l'expert qui a le mieux prédit le début du bloc (un seul expert écrit) ;
  - mélange bayésien : les experts pondérés par leur réussite sur le début du bloc (tous calculent) ;
  - moyenne          : moyenne simple des probabilités des experts ;
  - moyenne géom.    : moyenne des log-probabilités, renormalisée (« produit d'experts ») ;
  - combineur appris : un petit FFN en sortie lit l'état final de chaque expert et pondère leurs probabilités, token
                       par token (option --gate_data : tokens hors test sur lesquels il est entraîné, experts figés).
Les quatre dernières sont une collaboration : tous les experts lisent le texte, donc le coût par token est multiplié
par leur nombre.

Une fusion se mesure comme un modèle seul : « a.pth+b.pth » = moyenne des poids de plusieurs modèles de même forme
(un seul modèle lu par token).

Usage : cd trainer && python eval_experts.py temoin=a.pth fr=b.pth en=c.pth --experts fr,en
        (poids.pth@fiche.json pour une forme autre que le 71M ; fiche = {"tokenizer": …, "config": {…}})
"""

import argparse
import json
import math
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from trainer.eval_cross import DATA_DIR, SEQ, TEST_DIR


def load_weights(path):
    """Poids d'un modèle, en float32 ; « a.pth+b.pth » : moyenne des poids de plusieurs modèles de même forme."""
    parts = [torch.load(p, map_location="cpu") for p in path.split("+")]
    return {k: sum(sd[k].float() for sd in parts) / len(parts) for k in parts[0]}


@torch.no_grad()
def read(models, b, device, group=()):
    """Un lot lu par chaque modèle : log-probabilité du vrai token [modèles, lot, SEQ−1], états finaux [lot, SEQ−1,
    largeur] (un par modèle), et moyenne sur le groupe des log-probabilités de tout le vocabulaire (None sans
    groupe). Une seule table de vocabulaire en mémoire à la fois."""
    target = b[:, 1:].unsqueeze(-1)
    true, states, mean = [], [], None
    with torch.autocast(device, dtype=torch.bfloat16):
        for i, m in enumerate(models):
            out = m(b)
            logp = F.log_softmax(out.logits[:, :-1].float(), dim=-1)
            true.append(logp.gather(-1, target).squeeze(-1))
            states.append(out.hidden_states[:, :-1].float())
            if i in group:
                mean = logp / len(group) if mean is None else mean + logp / len(group)
    return torch.stack(true), states, mean


def gated(gate, states, logp):
    """Mélange pondéré par le combineur : états finaux des experts → un poids par expert ; logp [experts, lot, T]."""
    return torch.logsumexp(F.log_softmax(gate(torch.cat(states, dim=-1)), dim=-1) + logp.permute(1, 2, 0), dim=-1)


def train_gate(experts, blocks, device, batch_size=16):
    """Combineur appris : un petit FFN qui lit l'état final de chaque expert (figé) et rend un poids par expert pour
    le token suivant, entraîné une passe sur des blocs hors test à maximiser la probabilité du mélange. Sa dernière
    couche part de zéro : au départ, c'est la moyenne simple."""
    torch.manual_seed(0)
    gate = nn.Sequential(nn.Linear(sum(m.config.hidden_size for m in experts), 256), nn.GELU(), nn.Linear(256, len(experts))).to(device)
    nn.init.zeros_(gate[-1].weight), nn.init.zeros_(gate[-1].bias)
    opt = torch.optim.AdamW(gate.parameters(), lr=1e-3)
    losses = []
    for b in blocks[torch.randperm(len(blocks))].split(batch_size):
        b = b.to(device)
        true, states, _ = read(experts, b, device)
        loss = -gated(gate, states, true).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    n = max(1, len(losses) // 10)
    print(f"combineur appris : {len(losses)} pas, loss du mélange {sum(losses[:n]) / n:.3f} (début) → {sum(losses[-n:]) / n:.3f} (fin)", flush=True)
    return gate.eval()


@torch.no_grad()
def expert_scores(models, group, blocks, device, gate=None, batch_size=16):
    """Log-probabilité du vrai token selon chaque modèle [modèles, blocs, SEQ−1], selon la moyenne géométrique
    renormalisée des modèles du groupe d'experts [blocs, SEQ−1], et selon le combineur appris s'il est fourni."""
    single, geometric, learned = [], [], []
    for b in blocks.split(batch_size):
        b = b.to(device)
        true, states, mean = read(models, b, device, group)
        single.append(true.cpu())
        geometric.append(F.log_softmax(mean, dim=-1).gather(-1, b[:, 1:, None]).squeeze(-1).cpu())
        if gate is not None:
            learned.append(gated(gate, [states[g] for g in group], true[group]).cpu())
    return torch.cat(single, dim=1), torch.cat(geometric), torch.cat(learned) if learned else None


def combine(logp):
    """logp [experts, blocs, T] → log-probabilité du vrai token pour chaque façon de combiner les experts."""
    k = logp.size(0)
    before = (
        logp.cumsum(-1) - logp
    )  # réussite de chaque expert sur le début du bloc (sans le token courant)
    best_block = logp.sum(-1).argmax(0)  # [blocs]
    causal = before.argmax(
        0, keepdim=True
    )  # [1, blocs, T] ; au premier token : le premier expert
    return {
        "routage idéal": logp.gather(
            0, best_block.view(1, -1, 1).expand(1, -1, logp.size(-1))
        )[0],
        "routage causal": logp.gather(0, causal)[0],
        "mélange bayésien": torch.logsumexp(F.log_softmax(before, dim=0) + logp, dim=0),
        "moyenne": torch.logsumexp(logp, dim=0) - math.log(k),
    }


if __name__ == "__main__":
    from transformers import AutoTokenizer

    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "models", nargs="+", help="nom=poids.pth ou nom=poids.pth@fiche.json"
    )
    parser.add_argument(
        "--experts",
        required=True,
        help="noms des modèles qui forment le groupe d'experts, ex. fr,en",
    )
    parser.add_argument(
        "--tokenizer_path", default="../dataset/fr_en/tokenizer_fr65_16k"
    )
    parser.add_argument(
        "--gate_data",
        default="",
        help="cache de tokens hors test (.npy) : entraîne dessus le combineur appris et ajoute sa colonne",
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer_path)
    names, models = [], []
    for spec in args.models:
        name, path = spec.split("=", 1)
        path, _, fiche = path.partition("@")
        meta = json.load(open(fiche)) if fiche else {}
        assert not fiche or os.path.samefile(
            os.path.join(DATA_DIR, meta["tokenizer"]), args.tokenizer_path
        ), "même tokenizer pour tous"
        model = MiniMindForCausalLM(
            MiniMindConfig(vocab_size=len(tok), **meta.get("config", {}))
        )
        model.load_state_dict(load_weights(path))
        names.append(name)
        models.append(model.to(args.device).eval())
    group = [names.index(n) for n in args.experts.split(",")]
    gate = None
    if args.gate_data:
        held_out = torch.from_numpy(np.load(args.gate_data).astype(np.int64))
        gate = train_gate([models[g] for g in group], held_out[: len(held_out) // SEQ * SEQ].view(-1, SEQ), args.device)
    bos, eos = tok.bos_token_id, tok.eos_token_id
    rows = {}
    for f in sorted(os.listdir(TEST_DIR)):
        texts = [
            json.loads(line)["text"]
            for line in open(os.path.join(TEST_DIR, f), encoding="utf-8")
        ]
        ids = [
            t
            for doc in tok(texts, add_special_tokens=False).input_ids
            for t in [bos] + doc + [eos]
        ]
        blocks = torch.tensor(ids[: len(ids) // SEQ * SEQ]).view(-1, SEQ)
        n_bytes = sum(len(t.encode("utf-8")) for t in texts) * (
            blocks.numel() / len(ids)
        )
        bpb = lambda lp: -lp.sum().item() / math.log(2) / n_bytes
        single, geometric, learned = expert_scores(models, group, blocks, args.device, gate)
        row = {n: bpb(single[i]) for i, n in enumerate(names)}
        row.update({k: bpb(v) for k, v in combine(single[group]).items()})
        row["moyenne géom."] = bpb(geometric)
        if gate is not None:
            row["combineur appris"] = bpb(learned)
        chosen = (
            single[group].sum(-1).argmax(0)
        )  # expert retenu par le routage idéal, bloc par bloc
        row["choix du routage idéal"] = " ".join(
            f"{names[g]} {(chosen == i).float().mean().item():.0%}"
            for i, g in enumerate(group)
        )
        rows[f[:-6]] = row
        print(
            f"{f[:-6]} : "
            + "  ".join(
                f"{k} {v:.3f}" if isinstance(v, float) else f"{k} [{v}]"
                for k, v in row.items()
            ),
            flush=True,
        )
    cols = [k for k in next(iter(rows.values())) if k != "choix du routage idéal"]
    print("\n" + f"{'jeu de test (bits/octet)':26}" + "".join(f"{c:>18}" for c in cols))
    for t, row in rows.items():
        print(f"{t:26}" + "".join(f"{row[c]:18.3f}" for c in cols))
