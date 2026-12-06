#!/bin/bash
# 100 tirages de l'expert par problème du banc maison (dataset/bancs/corpus.jsonl) : écriture sur la carte, puis
# exécutions dans le bac à sable (processeur). Ne part que si la carte est libre.
cd /data/projets/perso/minimind/trainer || exit 1
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 1500 ] || { echo "carte occupée, rien lancé"; exit 1; }
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ../.venv/bin/python -u verifier.py corpus --k 100 --batch 96 --dtype bfloat16 --max_new 256 \
  --workers 4 --passing_only --name verifier_corpus_k100 > ../out/evals/verifier_corpus_k100.log 2>&1 &
P=$!
until grep -q "tirages faits" ../out/evals/verifier_corpus_k100.log 2>/dev/null || ! kill -0 $P 2>/dev/null; do sleep 10; done
echo "corpus : écriture finie $(date '+%H:%M') (carte rendue)"
wait $P; echo "corpus terminé (code $?) $(date '+%H:%M')"
