"""Étude 65, lecture sans verdict : où passe le temps d'une mise à jour du creux.

    python debit.py EXPERTS SORTIE.json        (EXPERTS = 0 : le cœur seul, dans le même montage)

Même montage que P2a : la Fusion (int8), le creux, 10 × 2 048 tokens par mise à jour, les 18 blocs recalculés,
loss par tranches, attention et FFN compilés bloc par bloc, Muon 0,003 + AdamW comme en session. 12 mises à jour
sur des tokens tirés au hasard, les 4 premières écartées. La carte est synchronisée entre les phases, ce qui défait
un peu de recouvrement côté carte ; le fil d'AdamW, lui, tourne comme à l'entraînement. Par mise à jour (médianes) :
aller, retour, pas des optimiseurs du cœur, attente à la frontière (copies et fil d'AdamW), total ; et la durée du pas
d'AdamW des experts dans son fil.
"""

import json
import os
import statistics
import sys
import time

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")
sys.path.insert(0, ROOT)
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM  # noqa: E402

WARMUP, UPDATES = 4, 8


def main():
    experts, out_path = int(sys.argv[1]), sys.argv[2]
    model = MiniMindForCausalLM(MiniMindConfig(hidden_size=1024, num_hidden_layers=18, vocab_size=16031, int8="all"))
    weights = torch.load(f"{ROOT}/out/evolution/fusion_s1_meilleur_1024.pth", map_location="cpu")
    model.load_state_dict(weights, strict=False)
    del weights
    model = model.cuda()
    model.model.recompute, model.loss_chunk = 18, 4096
    creux, cpu = None, []
    if experts:
        from model.creux import Creux

        creux = Creux(model, experts, threads=4)
        run = creux._cpu_update

        def timed(*args):
            t = time.perf_counter()
            run(*args)
            cpu.append(time.perf_counter() - t)

        creux._cpu_update = timed
    for block in model.model.layers:
        block.self_attn.compile()
        block.mlp.compile()
    muon = [p for n, p in model.named_parameters() if p.dim() == 2 and "embed_tokens" not in n and "lm_head" not in n and "mem_" not in n]
    ids = {id(p) for p in muon}
    opts = [
        torch.optim.AdamW([p for p in model.parameters() if id(p) not in ids], lr=2e-4, weight_decay=0.1),
        torch.optim.Muon(muon, lr=0.003, weight_decay=0.1),
    ]
    phases = {k: [] for k in ("aller", "retour", "optimiseurs", "frontiere", "total")}
    for i in range(WARMUP + UPDATES):
        x = torch.randint(0, 16031, (10, 2048), device="cuda")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            res = model(x, labels=x)
            loss = res.loss + res.aux_loss
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        loss.backward()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        if creux:
            creux.update(6e-4)
        torch.cuda.synchronize()
        t4 = time.perf_counter()
        if i >= WARMUP:
            for k, v in zip(phases, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0)):
                phases[k].append(v)
        del res, loss
    report = {"experts": experts, **{f"{k}_s": statistics.median(v) for k, v in phases.items()}}
    if cpu:
        report["adamw_experts_s"] = statistics.median(cpu[WARMUP:])
    report["tokens_par_s"] = x.numel() / report["total_s"]
    print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)
    with open(out_path, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
