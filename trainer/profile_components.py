"""
Où part le calcul d'un pas d'entraînement, composant par composant ?

Méthode par retrait : on mesure un pas complet (avant + arrière + optimiseur), puis on neutralise un
composant à la fois (attention, FFN, couche de sortie + loss) et on mesure ce que son retrait fait gagner
en temps et en mémoire. Les parts ne s'additionnent pas exactement (la compilation fusionne des
opérations voisines), mais elles donnent l'ordre de grandeur de chaque poste.
Il mesure aussi les trois phases d'un pas, chronométrées séparément : l'aller (prédiction et erreur), le retour
(corrections de tous les poids) et la mise à jour (optimiseur).
Usage : cd trainer && python profile_components.py [--vocab_size 16000] [--use_compile 1] [--int8 all]
        [--hidden_size 1024 --num_hidden_layers 10 --batch_size 32]
"""

import argparse
import os
import sys
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn.functional as F

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

parser = argparse.ArgumentParser()
parser.add_argument("--vocab_size", type=int, default=16000)
parser.add_argument("--batch_size", type=int, default=64)
parser.add_argument("--seq", type=int, default=340)
parser.add_argument("--use_compile", type=int, default=1)
parser.add_argument("--int8", default="", help="produits des blocs en entiers 8 bits (model/int8.py) : all, fwd_dx, fwd")
parser.add_argument("--hidden_size", type=int, default=768)
parser.add_argument("--num_hidden_layers", type=int, default=8)
args = parser.parse_args()
STEPS, WARMUP = 20, 8


class Zero(torch.nn.Module):
    """Remplace un sous-bloc : renvoie zéro, donc le résiduel laisse passer l'entrée inchangée."""

    def __init__(self, returns_cache):
        super().__init__()
        self.returns_cache = returns_cache

    def forward(self, x, *a, **k):
        out = torch.zeros_like(x)
        return (out, None) if self.returns_cache else out


def measure(remove=None, optimizer=True, phased=False):
    torch.manual_seed(0)
    model = MiniMindForCausalLM(MiniMindConfig(vocab_size=args.vocab_size, hidden_size=args.hidden_size,
                                               num_hidden_layers=args.num_hidden_layers, int8=args.int8)).cuda()
    for block in model.model.layers:
        if remove == "attention":
            block.self_attn = Zero(returns_cache=True)
        if remove == "ffn":
            block.mlp = Zero(returns_cache=False)
    muon = [
        p
        for n, p in model.named_parameters()
        if p.dim() == 2 and "embed_tokens" not in n
    ]
    ids = {id(p) for p in muon}
    opts = [
        torch.optim.AdamW(
            [p for p in model.parameters() if id(p) not in ids],
            lr=7e-4,
            weight_decay=0.1,
        )
    ]
    if muon:
        opts.append(torch.optim.Muon(muon, lr=0.01, weight_decay=0.1))

    def loss_fn(x):
        hidden = model.model(x)[0]
        if remove == "sortie":  # ni projection vers le vocabulaire, ni cross-entropy
            return hidden.float().pow(2).mean()
        logits = model.lm_head(hidden)
        return F.cross_entropy(
            logits[:, :-1].reshape(-1, logits.size(-1)).float(), x[:, 1:].reshape(-1)
        )

    fn = torch.compile(loss_fn) if args.use_compile else loss_fn
    x = torch.randint(0, args.vocab_size, (args.batch_size, args.seq), device="cuda")
    torch.cuda.reset_peak_memory_stats()
    phases = [0.0, 0.0, 0.0]  # aller, retour, mise à jour (secondes cumulées, carte attendue après chaque phase)

    def tick(k, since):
        if phased:
            torch.cuda.synchronize()
            phases[k] += time.perf_counter() - since
        return time.perf_counter()

    for i in range(WARMUP + STEPS):
        if i == WARMUP:
            torch.cuda.synchronize()
            phases = [0.0, 0.0, 0.0]
            t0 = time.perf_counter()
        t = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = fn(x)
        t = tick(0, t)
        loss.backward()
        t = tick(1, t)
        if optimizer:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for o in opts:
                o.step()
        for o in opts:
            o.zero_grad(set_to_none=True)
        tick(2, t)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / STEPS * 1000
    if phased:
        return [p / STEPS * 1000 for p in phases]
    mem = torch.cuda.max_memory_allocated() / 2**30
    n = sum(p.numel() for p in model.parameters()) / 1e6
    model = opts = None  # libère la mémoire GPU avant la mesure suivante
    torch.cuda.empty_cache()
    return ms, mem, n


if __name__ == "__main__":
    full_ms, full_mem, n = measure()
    tokens = args.batch_size * args.seq
    print(
        f"Modèle {n:.1f}M paramètres, vocabulaire {args.vocab_size}, batch {args.batch_size} x {args.seq}, compile={args.use_compile}"
    )
    print(
        f"pas complet : {full_ms:.0f} ms, {tokens / full_ms:.1f}k tokens/s, mémoire max {full_mem:.1f} Go\n"
    )
    forward, backward, update = measure(phased=True)
    total = forward + backward + update
    print(f"phases (chronométrées une à une) : aller {forward:.0f} ms ({forward / total:.0%}), retour {backward:.0f} ms "
          f"({backward / total:.0%}), mise à jour {update:.0f} ms ({update / total:.0%}) ; retour / aller = {backward / forward:.2f}\n")
    print(
        f"{'poste retiré':32} {'temps gagné':>12} {'part du pas':>12} {'mémoire gagnée':>15}"
    )
    for name, kw in [
        (f"FFN ({args.num_hidden_layers} blocs)", dict(remove="ffn")),
        (f"attention ({args.num_hidden_layers} blocs)", dict(remove="attention")),
        ("sortie : projection + loss", dict(remove="sortie")),
        ("optimiseur (Muon + AdamW)", dict(optimizer=False)),
    ]:
        ms, mem, _ = measure(**kw)
        print(
            f"{name:32} {full_ms - ms:9.0f} ms {(full_ms - ms) / full_ms:11.0%} {full_mem - mem:12.1f} Go"
        )
