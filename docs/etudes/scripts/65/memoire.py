"""Étude 65, diagnostic sans verdict : où part la mémoire de la carte au premier aller-retour du creux.

    python memoire.py EXPERTS LOT SORTIE.json       (EXPERTS = 0 : le dense ; LOT : séquences de 2 048 par micro-lot)

Comme la passe P2a : la Fusion en configuration de session (int8), le creux, les 18 blocs recalculés, la loss par
tranches de 4 096, attention et FFN compilés bloc par bloc. Un aller-retour, l'historique de l'allocateur ouvert.
Mesures : mémoire tenue après chargement, après l'aller (ce qui est gardé pour le retour), pics de l'aller et du
retour. En cas de débordement, ou au pic sinon, liste des allocations vivantes regroupées par ligne de notre code.
"""

import json
import os
import sys
from collections import Counter

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")
sys.path.insert(0, ROOT)
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM  # noqa: E402

GIO = 2**30


def live_by_line():
    """Blocs alloués à cet instant, regroupés par la première ligne de notre code dans leur pile d'allocation."""
    sizes = Counter()
    for segment in torch.cuda.memory._snapshot()["segments"]:
        for block in segment["blocks"]:
            if block["state"] != "active_allocated":
                continue
            ours = [f for f in block.get("frames", []) if "/minimind/" in f["filename"] and "/.venv/" not in f["filename"]]
            where = f"{os.path.relpath(ours[0]['filename'], ROOT)}:{ours[0]['line']} {ours[0]['name']}" if ours else "(hors de notre code)"
            sizes[where] += block["size"]
    return [(where, round(size / GIO, 3)) for where, size in sizes.most_common(15)]


def main():
    experts, batch, out_path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    report = {"experts": experts, "lot": batch, "tokens": batch * 2048}
    config = MiniMindConfig(hidden_size=1024, num_hidden_layers=18, vocab_size=16031, int8="all")
    model = MiniMindForCausalLM(config)
    weights = torch.load(f"{ROOT}/out/evolution/fusion_s1_meilleur_1024.pth", map_location="cpu")
    model.load_state_dict(weights, strict=False)
    del weights
    model = model.cuda()
    model.model.recompute, model.loss_chunk = 18, 4096
    if experts:
        from model.creux import Creux

        Creux(model, experts, threads=4)
    for block in model.model.layers:
        block.self_attn.compile()
        block.mlp.compile()
    report["tenue_depart_Gio"] = torch.cuda.memory_allocated() / GIO
    torch.cuda.memory._record_memory_history(max_entries=200_000, stacks="python")
    x = torch.randint(0, 16031, (batch, 2048), device="cuda")
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            res = model(x, labels=x)
            loss = res.loss + res.aux_loss
        torch.cuda.synchronize()
        report["tenue_apres_aller_Gio"] = torch.cuda.memory_allocated() / GIO
        report["pic_aller_Gio"] = torch.cuda.max_memory_allocated() / GIO
        report["vivant_apres_aller"] = live_by_line()
        torch.cuda.reset_peak_memory_stats()
        loss.backward()
        torch.cuda.synchronize()
        report["pic_retour_Gio"] = torch.cuda.max_memory_allocated() / GIO
    except torch.OutOfMemoryError:
        report["deborde"] = True
        report["vivant_au_debordement"] = live_by_line()
    print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)
    with open(out_path, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
