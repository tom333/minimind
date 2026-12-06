#!/bin/bash
# Étude 58, lancée le 7 décembre 2026 après la veille LocalAI du matin, avec l'accord de l'utilisateur : attend 8 h 05
# et une carte libre (< 1500 Mo à deux relevés espacés d'une minute), vérifie MLflow, puis chaque lignée écrit sur MBPP+
# et HumanEval+ (verdicts), puis sur le banc maison (lecture sans verdict). Aucune passe ne démarre après 15 h 45 (la
# carte sert à un autre projet après 17 h). Journal : out/nuit/etude58.log.
ROOT=/data/projets/perso/minimind
LOG=$ROOT/out/nuit/etude58.log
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
declare -A WEIGHTS=([predire7]=7 [corriger2]=2 [ecrire4]=4)
run() {  # banc, lignée
  local name=verifier_$1_$2
  if [ "$(now)" -ge 1545 ]; then say "SAUTÉE $name : 15 h 45 passées"; return; fi
  for i in 1 2 3; do mlflow_ok && break; sleep 60; done
  mlflow_ok || { say "SAUTÉE $name : MLflow injoignable"; return; }
  say "début $name"
  ../.venv/bin/python -u verifier.py $1 --k 10 --batch 96 --dtype bfloat16 --max_new 256 --workers 4 --passing_only \
    --weights ../out/evolution/niches_s1_temoin${WEIGHTS[$2]}_1024.pth --name $name > ../out/evals/$name.log 2>&1
  say "fin $name (code $?)"
}
say "attente : 8 h 05 passées et carte libre"
while :; do
  [ "$(now)" -ge 1545 ] && { say "carte jamais libre avant 15 h 45 : rien n'est lancé"; exit 1; }
  if [ "$(now)" -ge 805 ] && [ "$(used)" -lt 1500 ]; then
    sleep 60
    [ "$(used)" -lt 1500 ] && break
  fi
  sleep 60
done
say "carte libre ($(used) Mo) : début"
for bench in mbpp humaneval; do for l in predire7 corriger2 ecrire4; do run $bench $l; done; done
../.venv/bin/python -u ../docs/etudes/scripts/58/lignees.py mbpp humaneval > $ROOT/out/nuit/lignees_public.log 2>&1
say "fin lignees mbpp humaneval (code $?)"
for l in predire7 corriger2 ecrire4; do run corpus $l; done
../.venv/bin/python -u ../docs/etudes/scripts/58/lignees.py corpus > $ROOT/out/nuit/lignees_corpus.log 2>&1
say "fin lignees corpus (code $?)"
say "FINI"
