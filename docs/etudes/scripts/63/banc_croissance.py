"""Étude 63 — banc de croissance : où sont les deux murs sur la carte, à une taille donnée ?

Un pas d'entraînement dans les conditions des sessions réelles (micro-lots de 2 × 2 048 tokens, produits en entiers
8 bits, bfloat16, torch.compile, Muon sur les matrices des blocs + AdamW sur le reste, cumul de 5), pour un modèle de
largeur et de profondeur données. Mesure le temps d'un micro-pas (aller + retour), celui d'une mise à jour (écrêtage +
optimiseurs) et la mémoire (poids seuls ; après une mise à jour, gradients rendus ; maximum). Une taille qui ne tient
pas en mémoire est notée telle quelle, avec l'étape où elle casse. Un processus par taille (mémoire propre).
Usage : cd trainer && python ../docs/etudes/scripts/63/banc_croissance.py 1024 18 sortie.json [LOT CUMUL]
        (LOT CUMUL : séquences par micro-lot et micro-lots par mise à jour, 2 et 5 par défaut ; 1 et 10 = mêmes
        tokens par mise à jour, moitié moins d'activations en mémoire)
"""

import json
import os
import statistics
import sys
import time

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
)

import torch  # noqa: E402

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM  # noqa: E402

VOCAB, SEQ = 16031, 2048
BATCH, ACC = (
    int(v) for v in sys.argv[4:6] or (2, 5)
)  # séquences par micro-lot, micro-lots par mise à jour
WARMUP, UPDATES = (
    2,
    4,
)  # mises à jour d'échauffement (compilation comprise), puis mesurées
GIO = 2**30


def run(hidden, layers):
    out = {
        "hidden": hidden,
        "layers": layers,
        "lot": BATCH,
        "tokens_par_micro_pas": BATCH * SEQ,
        "cumul": ACC,
    }
    micro, update, stage = [], [], "construction"
    try:
        model = MiniMindForCausalLM(
            MiniMindConfig(
                vocab_size=VOCAB,
                hidden_size=hidden,
                num_hidden_layers=layers,
                int8="all",
            )
        ).cuda()
        muon = [
            p
            for n, p in model.named_parameters()
            if p.dim() == 2 and "embed_tokens" not in n and "lm_head" not in n
        ]
        ids = {id(p) for p in muon}
        opts = [
            torch.optim.AdamW(
                [p for p in model.parameters() if id(p) not in ids],
                lr=2e-4,
                weight_decay=0.1,
            ),
            torch.optim.Muon(muon, lr=0.003, weight_decay=0.1),
        ]
        out["params_M"] = sum(p.numel() for p in model.parameters()) / 1e6
        out["muon_M"] = sum(p.numel() for p in muon) / 1e6
        out["mem_poids_Gio"] = torch.cuda.memory_allocated() / GIO
        fn = torch.compile(model)
        x = torch.randint(0, VOCAB, (BATCH, SEQ), device="cuda")
        for i in range(WARMUP + UPDATES):
            for _ in range(ACC):
                stage = "aller-retour"
                torch.cuda.synchronize()
                t = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    res = fn(x, labels=x)
                    loss = (res.loss + res.aux_loss) / ACC
                loss.backward()
                torch.cuda.synchronize()
                micro.append(time.perf_counter() - t)
            stage = "mise à jour"
            del (
                res,
                loss,
            )  # le graphe du dernier micro-pas ne compte pas dans la mémoire tenue
            t = time.perf_counter()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for o in opts:
                o.step()
            for o in opts:
                o.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            update.append(time.perf_counter() - t)
            if i == 0:
                out["mem_tenue_Gio"] = (
                    torch.cuda.memory_allocated() / GIO
                )  # poids + états des optimiseurs
                out["octets_par_param"] = torch.cuda.memory_allocated() / (
                    out["params_M"] * 1e6
                )
    except (
        RuntimeError
    ) as e:  # torch.OutOfMemoryError en est une ; toute autre erreur remonte
        if "out of memory" not in str(e):
            raise
        out["casse"] = stage
    out["mem_max_Gio"] = torch.cuda.max_memory_allocated() / GIO
    out["mem_reservee_max_Gio"] = torch.cuda.max_memory_reserved() / GIO
    if len(update) == WARMUP + UPDATES:
        fb, up = (
            statistics.median(micro[WARMUP * ACC :]),
            statistics.median(update[WARMUP:]),
        )
        out.update(ms_micro_pas=fb * 1000, ms_mise_a_jour=up * 1000)
        for tokens in (
            20480,
            4096,
        ):  # tokens par mise à jour : celui des sessions, et un cinquième
            step = tokens / (BATCH * SEQ) * fb + up
            out[f"tokens_s_maj{tokens}"] = tokens / step
            out[f"part_optimiseur_maj{tokens}"] = up / step
    return out


if __name__ == "__main__":
    result = run(int(sys.argv[1]), int(sys.argv[2]))
    print(json.dumps(result, ensure_ascii=False))
    with open(sys.argv[3], "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
