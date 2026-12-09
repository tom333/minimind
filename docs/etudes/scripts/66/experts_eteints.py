"""Étude 66, lecture sans verdict prévue le 9 décembre à 19:48 (choix.txt) : val_loss du creux final de P2b avec ses
experts, puis experts éteints (down des experts mis à zéro, leur sortie est nulle), sur la validation de P2b.

    python experts_eteints.py SORTIE.json

Même montage que le run (cœur int8 « all », 20 experts, produits int8, lots de 10 × 2 048, loss par tranches de 4 096),
sans compilation. Contrôle : avec ses experts, le creux doit redonner la val_loss finale du run (0,9736) à 0,002 près
(cœur sauvé en float16, blocs non compilés) ; sinon la lecture est fausse.
"""

import json
import os
import sys

import torch
from torch.utils.data import DataLoader

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
sys.path.insert(0, ROOT)
from dataset.lm_dataset import PackedPretrainDataset  # noqa: E402
from model.creux import Creux  # noqa: E402
from model.model_minimind import MiniMindConfig  # noqa: E402
from trainer.diffusion import set_causal  # noqa: E402
from trainer.trainer_utils import init_model  # noqa: E402

DATA = f"{ROOT}/dataset/code/suite/code_suite.jsonl"
TOKENIZER = f"{ROOT}/dataset/code/tokenizer_fr65_16k_code"
WEIGHTS = f"{ROOT}/out/etude66/p2b"
RUN_VAL_LOSS, TOLERANCE = 0.9736, 0.002


@torch.no_grad()
def val_loss(model, loader):
    model.eval()
    losses = []
    for input_ids, labels in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses.append(model(input_ids.cuda(), labels=labels.cuda()).loss.item())
    return sum(losses) / len(losses)


def main():
    from transformers import AutoTokenizer

    vocab = len(AutoTokenizer.from_pretrained(TOKENIZER))
    config = MiniMindConfig(hidden_size=1024, num_hidden_layers=18, use_moe=False, value_embeds=0, x0_mix=False,
                            unet_skips=False, int8="all", int_bits=8, int_hadamard=False, hidden_act="silu",
                            ffn_glu=True, subln=False, ffn_shared=False, mod_capacity=0.0, vocab_size=vocab)
    model, tokenizer = init_model(config, "none", tokenizer_path=TOKENIZER, device="cuda")
    creux = Creux(model, 20, threads=4, int8=True)
    state = torch.load(f"{WEIGHTS}/p2b-creux_1024.pth", map_location="cuda")
    model.load_state_dict({k: v.float() for k, v in state.items()})  # strict : cœur et routeurs du run
    saved = torch.load(f"{WEIGHTS}/p2b-creux_1024_experts.pt", map_location="cpu", mmap=True)
    assert len(saved) == len(creux.layers), (len(saved), len(creux.layers))
    for layer, masters in zip(creux.layers, saved):
        for p, s in zip(layer.master, masters):
            p.copy_(s)
    model.loss_chunk = 4096
    set_causal(model, True)
    loader = DataLoader(PackedPretrainDataset(None, tokenizer, 2048, cache_path=f"{DATA}.val_rand2000.npy"), batch_size=10)

    report = {}
    for name in ("avec_experts", "experts_eteints"):
        if name == "experts_eteints":
            for layer in creux.layers:
                layer.master[1].zero_()  # down nul : la sortie des experts est nulle
        creux._cpu_update(0, 0.0)  # copies int8 des maîtres (lr nul : maîtres inchangés)
        creux._upload()
        creux.stream.synchronize()
        report[name] = val_loss(model, loader)
        print(f"{name:16s} val_loss {report[name]:.4f}", flush=True)
    report["controle_ok"] = abs(report["avec_experts"] - RUN_VAL_LOSS) <= TOLERANCE
    report["apport_des_experts"] = report["experts_eteints"] - report["avec_experts"]
    print(f"contrôle (run : {RUN_VAL_LOSS}) : {'bon' if report['controle_ok'] else 'ÉCHEC, lecture fausse'} ; "
          f"apport des experts {report['apport_des_experts']:+.4f}", flush=True)
    with open(sys.argv[1], "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    sys.path.append(os.path.join(ROOT, "trainer"))
    from evolution import track, tracker

    mlflow = tracker("minimind-pretrain", "etude66-p2b-experts-eteints", {"tolerance_controle": TOLERANCE},
                     {"etude": "66", "verdict": "lecture sans verdict", "controle": str(report["controle_ok"])})
    track(mlflow, "log_metrics", {k: v for k, v in report.items() if isinstance(v, float)})
    track(mlflow, "end_run")


if __name__ == "__main__":
    main()
