"""
Couture (Branch-Train-Stitch, Zhang et al., EMNLP 2025) : une base et ses experts, tous gelés, reliés par des couches
de couture qui font passer leurs états cachés de l'un à l'autre. Seules les coutures apprennent.

Tous les modèles lisent le même texte, bloc par bloc. Tous les `every` blocs, une couture ; les deux sortes alternent,
et la dernière, après le dernier bloc, ramène les experts dans la base, dont la sortie est celle de l'ensemble :
  - base → experts : chaque expert mêle à son état une projection de celui de la base, h_i ← (1 − g_i)·h_i + g_i·W_i·h_0,
    avec une porte sigmoïde g_i par dimension ;
  - experts → base : la base mêle à son état une projection de celui de chaque expert, h_0 ← g_0·h_0 + Σ g_i·W_i·h_i,
    avec une porte softmax entre modèles, par dimension ; chaque expert repart de sa projection, h_i ← W_i·h_i.
Les portes ne lisent que l'état de la base : rien ne leur dit la langue ni le domaine du texte.

L'article ne donne ni l'initialisation ni le taux de dropout des portes. Ici : projections à l'identité (les experts
sont des copies de la base, elle lit leurs états sans conversion) et portes à zéro, soit un mélange à parts égales au
départ ; pas de dropout ; l'état de la base est normalisé avant la porte (comme pour les portes de la boucle).
Modèles sans boucle, sans DeepCrossAttention et sans tables de n-grammes.

Mesure : loss de validation par langue (trainer/eval_detail.py) de chaque modèle seul, puis de l'ensemble cousu avant
et après l'entraînement des coutures ; part de chaque modèle dans les portes, par langue (plus bas = mieux pour la loss).

Usage : cd trainer && python couture.py base=a.pth fr=b.pth en=c.pth   (le premier modèle est la base ;
        poids.pth@fiche.json pour une forme autre que le 71M, comme eval_experts.py)
"""

import argparse
import json
import math
import os
import sys
import time
from types import SimpleNamespace

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from trainer.eval_detail import SEQ, VAL_DOCS, _val_tokens_and_sources, detailed_eval
from trainer.eval_experts import load_weights


class Stitch(nn.Module):
    """Une couche de couture entre la base et n experts de même largeur."""

    def __init__(self, dim, n, into_hub):
        super().__init__()
        self.into_hub = into_hub
        self.proj = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(n)])
        self.gate = nn.Linear(dim, dim * (n + 1 if into_hub else n))
        for p in self.proj:
            nn.init.eye_(p.weight)
        nn.init.zeros_(self.gate.weight), nn.init.zeros_(self.gate.bias)

    def forward(self, hub, experts):
        """États [lot, longueur, largeur] de la base et de chaque expert → les mêmes après couture, et les portes
        [lot, longueur, largeur, modèles] (experts → base : base puis experts ; base → experts : experts)."""
        dim = hub.size(-1)
        g = self.gate(F.rms_norm(hub, (dim,))).unflatten(-1, (dim, -1))
        if self.into_hub:
            g = g.softmax(-1)
            experts = [p(h) for p, h in zip(self.proj, experts)]
            hub = g[..., 0] * hub + sum(g[..., i + 1] * h for i, h in enumerate(experts))
        else:
            g = g.sigmoid()
            experts = [(1 - g[..., i]) * h + g[..., i] * p(hub) for i, (p, h) in enumerate(zip(self.proj, experts))]
        return hub, experts, g


class Stitched(nn.Module):
    """La base (premier modèle) et ses experts, gelés, cousus tous les `every` blocs."""

    def __init__(self, models, every=2, mix_heads=False):
        super().__init__()
        self.models = nn.ModuleList(models).requires_grad_(False)
        self.config = models[0].config
        # sortie : la tête de la base seule, ou un mélange appris (par token) des têtes de tous les modèles, chacune
        # lisant l'état propre de son modèle ; porte à zéro au départ, soit des parts égales
        self.mix = nn.Linear(self.config.hidden_size, len(models)) if mix_heads else None
        if self.mix is not None:
            nn.init.zeros_(self.mix.weight), nn.init.zeros_(self.mix.bias)
        after = range(self.config.num_hidden_layers, 0, -every) if every else []  # du dernier bloc au premier : experts → base, puis base → experts, … (0 : aucune couture)
        self.stitches = nn.ModuleDict(
            {str(j): Stitch(self.config.hidden_size, len(models) - 1, into_hub=k % 2 == 0) for k, j in enumerate(after)}
        )

    def forward(self, input_ids):
        """Rend les scores de la base (logits) et les portes de chaque couture ({bloc qui la précède: portes})."""
        hub = self.models[0]
        pos = hub.model.freqs_cos[: input_ids.size(1)], hub.model.freqs_sin[: input_ids.size(1)]
        states, gates = [m.model.embed_tokens(input_ids) for m in self.models], {}
        last = self.config.num_hidden_layers
        for j in range(1, last + 1):
            states = [m.model.layers[j - 1](h, pos)[0] for m, h in zip(self.models, states)]
            if j == last:
                own = states[1:]  # états propres des experts, avant que la dernière couture ne les projette vers la base
            if str(j) in self.stitches:
                hub_state, expert_states, gates[j] = self.stitches[str(j)](states[0], states[1:])
                states = [hub_state, *expert_states]
        logits = hub.lm_head(hub.model.norm(states[0]))
        if self.mix is not None:  # log du mélange des probabilités : log Σ g_i p_i
            heads = [logits] + [m.lm_head(m.model.norm(h)) for m, h in zip(self.models[1:], own)]
            g = self.mix(hub.model.norm(states[0])).float().log_softmax(-1)  # état final de la base, tel que sa tête le lit
            logits = torch.logsumexp(torch.stack([h.float().log_softmax(-1) for h in heads], -1) + g.unsqueeze(-2), -1)
            gates[last + 1] = g.exp().unsqueeze(-2)  # [lot, longueur, 1, modèles], comme les portes des coutures
        return SimpleNamespace(logits=logits, gates=gates)


def train(model, blocks, device, batch_size=32, lr=3e-4):
    """Entraîne les coutures une passe sur des blocs de tokens [blocs, longueur] (modèles gelés) : AdamW sans decay,
    montée linéaire du taux d'apprentissage sur le premier dixième des pas, puis cosinus."""
    params = [p for p in model.parameters() if p.requires_grad]  # coutures (et mélange des têtes) : les modèles sont gelés
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    steps, start = math.ceil(len(blocks) / batch_size), time.time()
    for step, b in enumerate(blocks.split(batch_size), start=1):
        for group in opt.param_groups:
            group["lr"] = lr * min(step / (0.1 * steps), 0.5 * (1 + math.cos(math.pi * step / steps)))
        b = b.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled="cuda" in device):
            logits = model(b).logits[:, :-1].float()
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), b[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 50 == 0 or step == steps:
            speed = step * b.numel() / (time.time() - start) / 1e3
            print(f"pas {step}/{steps} : loss {loss.item():.4f}, {speed:.1f}k tokens/s", flush=True)


@torch.no_grad()
def gate_shares(model, blocks, groups, device, batch_size=32):
    """Part de chaque modèle dans les portes de chaque couture, moyenne sur les dimensions et sur les tokens de chaque
    groupe (`groups` : n° de groupe de chaque token, comme `blocks`) → {bloc: [groupes, modèles]}."""
    n_groups, sums = int(groups.max()) + 1, {}
    for b, s in zip(blocks.split(batch_size), groups.split(batch_size)):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled="cuda" in device):
            gates = model(b.to(device)).gates
        for j, g in gates.items():
            g = g.float().mean(2).cpu()  # [lot, longueur, modèles]
            sums[j] = sums.get(j, 0) + torch.stack([g[s == i].sum(0) for i in range(n_groups)])
    counts = torch.bincount(groups.flatten(), minlength=n_groups).unsqueeze(-1)
    return {j: total / counts for j, total in sums.items()}


if __name__ == "__main__":
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", help="nom=poids.pth ou nom=poids.pth@fiche.json ; le premier est la base, les suivants ses experts")
    parser.add_argument("--data_path", default="../dataset/fr_en/pretrain_fr65.jsonl", help="corpus dont les tokens sont en cache (.npy) : entraînement des coutures et validation")
    parser.add_argument("--max_tokens", default=10_000_000, type=int, help="tokens lus pour entraîner les coutures, en blocs tirés au hasard dans tout le corpus")
    parser.add_argument("--batch_size", default=32, type=int)
    parser.add_argument("--learning_rate", default=3e-4, type=float)
    parser.add_argument("--every", default=2, type=int, help="une couture tous les N blocs ; 0 : aucune (avec --mix_heads 1, seul le mélange des sorties apprend)")
    parser.add_argument("--mix_heads", default=0, type=int, help="1 : la sortie mêle les têtes de tous les modèles (porte apprise par token)")
    parser.add_argument("--save", default="", help="fichier où sauver les paramètres appris (coutures, mélange des têtes)")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    names, models = [], []
    for spec in args.models:
        name, path = spec.split("=", 1)
        path, _, fiche = path.partition("@")
        weights = load_weights(path)
        config = json.load(open(fiche))["config"] if fiche else {}
        model = MiniMindForCausalLM(MiniMindConfig(vocab_size=weights["lm_head.weight"].size(0), **config))
        model.load_state_dict(weights)
        names.append(name)
        models.append(model)
    stitched = Stitched(models, args.every, bool(args.mix_heads)).to(args.device)
    learned = sum(p.numel() for p in stitched.stitches.parameters())
    print(f"coutures après les blocs {sorted(map(int, stitched.stitches))} : {learned / 1e6:.1f}M paramètres appris, {sum(p.numel() for p in stitched.models.parameters()) / 1e6:.0f}M gelés", flush=True)

    langs = json.load(open(f"{args.data_path}.val_rand{VAL_DOCS}.langs.json"))
    val_blocks, val_groups, group_names = _val_tokens_and_sources(args.data_path, langs)

    def measure(name, model):
        m = detailed_eval(model, args.device, batch_size=args.batch_size, data=args.data_path, doc_groups=langs)  # lots de la taille de l'entraînement : trois têtes de sortie tiennent en mémoire
        print(f"{name} : loss {m['val_loss']:.3f}  " + "  ".join(f"{g} {m[f'loss_src_{g}']:.3f}" for g in group_names), flush=True)
        return m

    alone = [measure(f"{name} seul", model) for name, model in zip(names, models)]
    share = torch.bincount(val_groups[:, 1:].flatten()) / val_groups[:, 1:].numel()
    routed = sum(share[i].item() * min(m[f"loss_src_{g}"] for m in alone) for i, g in enumerate(group_names))
    print(f"meilleur modèle par langue (routage) : loss {routed:.3f}")
    measure("couture avant entraînement", stitched)

    tokens = np.load(f"{args.data_path}.train_rand{VAL_DOCS}.npy", mmap_mode="r")
    picks = torch.randperm(len(tokens) // SEQ, generator=torch.Generator().manual_seed(0))[: args.max_tokens // SEQ]
    blocks = torch.from_numpy(np.stack([tokens[i * SEQ : (i + 1) * SEQ] for i in picks.tolist()]).astype(np.int64))
    start = time.time()
    train(stitched, blocks, args.device, args.batch_size, args.learning_rate)
    print(f"coutures entraînées sur {blocks.numel() / 1e6:.1f}M tokens en {(time.time() - start) / 60:.1f} min")
    if args.save:
        torch.save({k: v.cpu() for k, v in stitched.state_dict().items() if not k.startswith("models.")}, args.save)
    measure("couture après entraînement", stitched)

    for j, shares in sorted(gate_shares(stitched, val_blocks, val_groups, args.device, args.batch_size).items()):
        into_hub = str(j) not in stitched.stitches or stitched.stitches[str(j)].into_hub  # au-delà du dernier bloc : le mélange des têtes
        kind = ("sortie, part de la tête de chaque modèle" if str(j) not in stitched.stitches else
                "experts → base, part de chaque modèle dans l'état de la base" if into_hub else "base → experts, part de la base dans l'état de chaque expert")
        rows = [f"{g} [" + "  ".join(f"{c} {v:.2f}" for c, v in zip(names if into_hub else names[1:], row.tolist())) + "]" for g, row in zip(group_names, shares)]
        print(f"portes après le bloc {j} ({kind}) : " + "   ".join(rows))
