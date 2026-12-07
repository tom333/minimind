"""Contrôle de l'écriture par lots sur la carte, après la panne de la nuit du 7 au 8 décembre (`.view` refusé sur la
sortie de scaled_dot_product_attention, corrigé par `.reshape`) : l'expert écrit 48 tokens pour 6 énoncés (4 tâches de
la niche « données », 2 tâches « bogues » de moins de 1 792 tokens), par lots de 3 puis un à un, en bfloat16. Code 0 si
l'écriture va au bout ; rend aussi la part des réponses identiques entre les deux (le bfloat16 peut en changer
quelques-unes). Sans MLflow : un contrôle, pas une mesure.

    python docs/etudes/scripts/61/controle_ecriture.py     (carte)
"""

import json
import os
import sys

ROOT = "/data/projets/perso/minimind"
sys.path.insert(0, ROOT)
DEVICE = os.environ.get("CONTROLE_DEVICE", "cuda")  # essai à blanc : cpu


def main():
    import torch

    from trainer.evolution import write
    from trainer.reecriture import load_expert

    model, tok = load_expert(DEVICE)
    data = [json.loads(line)["prompt"] for line, _ in zip(open(os.path.join(ROOT, "dataset", "code", "voir", "taches_donnees.jsonl"), encoding="utf-8"), range(4))]
    bugs = [r["prompt"] for r in map(json.loads, open(os.path.join(ROOT, "dataset", "bancs", "bogues.jsonl"), encoding="utf-8")) if r["tokens"] < 1792][:2]
    prompts = data + bugs
    batched = write(model, tok, prompts, 48, DEVICE, 3, torch.bfloat16)
    alone = [write(model, tok, [p], 48, DEVICE, 1, torch.bfloat16)[0] for p in prompts]
    same = sum(a == b for a, b in zip(batched, alone))
    print(f"écriture par lots sur la carte : {len(prompts)} énoncés écrits ; réponses identiques par lots et une à une : {same} sur {len(prompts)}", flush=True)


if __name__ == "__main__":
    main()
