"""
Loss des réponses sur des conversations tenues à part, au gabarit de conversation : seuls les tokens des réponses de
l'assistant sont notés, comme à l'ajustement (dataset/lm_dataset.py, SFTDataset). Sert à comparer un modèle avant et
après ajustement, ou plusieurs ajustements entre eux. Plus bas = mieux.

Usage : cd trainer && python eval_reponses.py nom=poids.pth@fiche.json … [--data ../dataset/code/principes/principes_test.jsonl]
"""

import argparse
import json
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn.functional as F


@torch.no_grad()
def answer_loss(model, dataset, device, batch=8):
    """Loss moyenne par token des réponses, sur tout le jeu de conversations."""
    total, count = 0.0, 0
    for i in range(0, len(dataset), batch):
        items = [dataset[j] for j in range(i, min(i + batch, len(dataset)))]
        x = torch.stack([a for a, _ in items]).to(device)
        y = torch.stack([b for _, b in items]).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled="cuda" in device):
            logits = model(x).logits[:, :-1].float()
        target = y[:, 1:]
        total += F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            target.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        ).item()
        count += (target != -100).sum().item()
    return total / count


if __name__ == "__main__":
    from transformers import AutoTokenizer

    from dataset.lm_dataset import SFTDataset
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    from trainer.eval_experts import load_weights

    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", help="nom=poids.pth@fiche.json")
    parser.add_argument(
        "--data", default="../dataset/code/principes/principes_test.jsonl"
    )
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    data_dir = os.path.join(os.path.dirname(__file__), "..", "dataset")
    for spec in args.models:
        name, path = spec.split("=", 1)
        path, _, fiche = path.partition("@")
        meta = json.load(open(fiche))
        tok = AutoTokenizer.from_pretrained(os.path.join(data_dir, meta["tokenizer"]))
        model = MiniMindForCausalLM(
            MiniMindConfig(vocab_size=len(tok), **meta.get("config", {}))
        )
        model.load_state_dict(load_weights(path))
        model = model.to(args.device).eval()
        loss = answer_loss(
            model, SFTDataset(args.data, tok, max_length=args.max_length), args.device
        )
        print(f"{name} : loss des réponses {loss:.4f}", flush=True)
        del model
        torch.cuda.empty_cache()
