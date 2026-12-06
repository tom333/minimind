#!/bin/bash
# 100 candidats par problème sur HumanEval+ puis MBPP+ : les écritures se suivent sur la carte, les exécutions
# (processeur) de HumanEval+ tournent pendant l'écriture de MBPP+.
cd /data/projets/perso/minimind/trainer || exit 1
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 1500 ] || { echo "carte occupée, rien lancé"; exit 1; }
run() {
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ../.venv/bin/python -u verifier.py "$1" --k 100 --batch 96 --dtype bfloat16 --max_new 256 \
    --workers 4 --passing_only --name "verifier_$1_k100" > "../out/evals/verifier_$1_k100.log" 2>&1
}
run humaneval &
H=$!
until grep -q "tirages faits" ../out/evals/verifier_humaneval_k100.log 2>/dev/null || ! kill -0 $H 2>/dev/null; do sleep 10; done
echo "humaneval : écriture finie $(date '+%H:%M')"
run mbpp &
M=$!
until grep -q "tirages faits" ../out/evals/verifier_mbpp_k100.log 2>/dev/null || ! kill -0 $M 2>/dev/null; do sleep 10; done
echo "mbpp : écriture finie $(date '+%H:%M') (carte rendue)"
wait $H; echo "humaneval terminé (code $?) $(date '+%H:%M')"
wait $M; echo "mbpp terminé (code $?) $(date '+%H:%M')"
