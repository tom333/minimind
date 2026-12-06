#!/bin/bash
# Étude 59, lancée le 7 décembre 2026 avec l'accord de l'utilisateur : fusion évolutive des acquis de niches_s1
# (trainer/fusion.py, 3,7 h puis la note finale), puis le meilleur génome écrit sur le banc maison, MBPP+ et HumanEval+
# (protocole de l'étude 58), bilan.py (verdicts de choix.txt), puis bancs standards (eval_bench.py) du meilleur et de
# l'ancêtre. Attend une carte libre (< 1500 Mo à deux relevés espacés d'une minute) ; aucune passe ne démarre après
# 15 h 45 (la carte sert à un autre projet après 17 h). Journal : out/nuit/etude59.log.
ROOT=/data/projets/perso/minimind
LOG=$ROOT/out/nuit/etude59.log
FICHE=../out/experts/fiche_250m_code.json
ANCESTOR=../out/experts/expert-code-edu-s1_1024.pth
BEST=../out/evolution/fusion_s1_meilleur_1024.pth
cd $ROOT/trainer || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "$(date '+%H:%M:%S') $*" >> $LOG; }
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
now() { echo $(( 10#$(date +%H%M) )); }
mlflow_ok() {
  timeout 120 ../.venv/bin/python -I -c "
import mlflow, os
mlflow.set_tracking_uri(os.environ.get('MINIMIND_MLFLOW_URI', 'https://mlflow.tgu.ovh'))
assert mlflow.get_experiment_by_name('minimind-evolution').experiment_id == '116'" > /dev/null 2>&1
}
gate() {  # nom de la passe : heure, puis MLflow
  if [ "$(now)" -ge 1545 ]; then say "SAUTÉE $1 : 15 h 45 passées"; return 1; fi
  for i in 1 2 3; do mlflow_ok && return 0; sleep 60; done
  say "SAUTÉE $1 : MLflow injoignable"; return 1
}
run() {  # banc
  local name=verifier_$1_fusion
  gate $name || return
  say "début $name"
  ../.venv/bin/python -u verifier.py $1 --k 10 --batch 96 --dtype bfloat16 --max_new 256 --workers 4 --passing_only \
    --weights $BEST --name $name > ../out/evals/$name.log 2>&1
  say "fin $name (code $?)"
}
say "attente d'une carte libre"
while :; do
  [ "$(now)" -ge 1100 ] && { say "carte jamais libre avant 11 h : rien n'est lancé"; exit 1; }
  if [ "$(used)" -lt 1500 ]; then
    sleep 60
    [ "$(used)" -lt 1500 ] && break
  fi
  sleep 60
done
gate fusion_s1 || exit 1
say "carte libre ($(used) Mo) : début fusion_s1"
../.venv/bin/python -u fusion.py $ANCESTOR@$FICHE ../out/evolution/niches_s1_population.pt --device cuda \
  --dtype bfloat16 --hours 3.7 --name fusion_s1 > ../out/evolution/fusion_s1.log 2>&1
code=$?
say "fin fusion_s1 (code $code)"
{ [ $code -eq 0 ] && [ -f $BEST ]; } || { say "pas de note finale : aucune mesure"; exit 1; }
for bench in corpus mbpp humaneval; do run $bench; done
../.venv/bin/python -u ../docs/etudes/scripts/59/bilan.py > $ROOT/out/nuit/fusion_bilan.log 2>&1
say "fin bilan (code $?)"
for spec in fusion_s1=$BEST@$FICHE expert_code_edu_s1=$ANCESTOR@$FICHE; do
  gate bench_${spec%%=*} || continue
  say "début bench_${spec%%=*}"
  ../.venv/bin/python -u eval_bench.py $spec > ../out/evals/bench_${spec%%=*}.log 2>&1
  say "fin bench_${spec%%=*} (code $?)"
done
say "FINI"
