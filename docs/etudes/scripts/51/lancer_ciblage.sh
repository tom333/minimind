#!/bin/bash
# Essai A : acquis ciblé de la lignée corriger 6 (masques ciblé / taille / hasard à 10 % et 30 %), puis bancs publics.
cd /data/projets/perso/minimind/trainer || exit 1
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 1500 ] || { echo "carte occupée, rien lancé"; exit 1; }
E=../out/experts/expert-code-edu-s1_1024.pth F=../out/experts/fiche_250m_code.json
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ../.venv/bin/python -u ciblage.py $E@$F ../out/evolution/niches_s1_population.pt 6 \
  --device cuda --dtype bfloat16 --batch 96 --name cible_corriger6 > ../out/evolution/cible_corriger6.log 2>&1 || { echo "ciblage en échec"; exit 1; }
cd .. && P=out/evolution/cible_corriger6_population.pt F=out/experts/fiche_250m_code.json
.venv/bin/python -u trainer/banc_code.py c6_cible10=$P#0@$F c6_taille10=$P#1@$F c6_hasard10=$P#2@$F c6_cible30=$P#3@$F c6_taille30=$P#4@$F c6_hasard30=$P#5@$F \
  --device cuda --mlflow_experiment minimind-evolution > out/evals/banc_cible_corriger6.log 2>&1
echo "fin $(date '+%H:%M')"
