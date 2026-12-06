#!/bin/bash
# Étude 59, suite : DS-1000 (pandas et numpy, 439 problèmes) écrit par l'expert, le meilleur génome de la fusion (s'il a
# sa note finale) et la lignée corriger2, une fois lancer.sh fini ; aucune écriture ne démarre après 15 h 45 (la carte
# sert à un autre projet après 17 h). Notation ensuite dans le bac à sable, sans carte. Journal : out/nuit/etude59.log.
ROOT=/data/projets/perso/minimind
LOG=$ROOT/out/nuit/etude59.log
PY=$ROOT/.venv/bin/python
cd $ROOT/docs/etudes/scripts/59 || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "$(date '+%H:%M:%S') ds1000 : $*" >> $LOG; }
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
now() { echo $(( 10#$(date +%H%M) )); }
mlflow_ok() {
  timeout 120 $PY -I -c "
import mlflow, os
mlflow.set_tracking_uri(os.environ.get('MINIMIND_MLFLOW_URI', 'https://mlflow.tgu.ovh'))
assert mlflow.get_experiment_by_name('minimind-evolution').experiment_id == '116'" > /dev/null 2>&1
}
gate() {  # nom : heure, carte libre, MLflow
  if [ "$(now)" -ge 1545 ]; then say "SAUTÉE $1 : 15 h 45 passées"; return 1; fi
  for i in 1 2 3; do [ "$(used)" -lt 1500 ] && mlflow_ok && return 0; sleep 60; done
  say "SAUTÉE $1 : carte occupée ou MLflow injoignable"; return 1
}
until grep -q "FINI\|aucune mesure\|rien n'est lancé" $LOG; do
  [ "$(now)" -ge 1545 ] && { say "lancer.sh pas fini à 15 h 45 : rien n'est lancé"; exit 1; }
  sleep 60
done
declare -A WEIGHTS=([expert]="" [fusion]=$ROOT/out/evolution/fusion_s1_meilleur_1024.pth [corriger2]=$ROOT/out/evolution/niches_s1_temoin2_1024.pth)
NAMES="expert fusion corriger2"
grep -q "aucune mesure" $LOG && NAMES="expert corriger2"
written=""
for name in $NAMES; do
  gate ds1000_$name || continue
  say "début écriture $name"
  $PY -u ds1000.py ecrire $name ${WEIGHTS[$name]} > $ROOT/out/evals/ds1000_$name.log 2>&1
  code=$?
  say "fin écriture $name (code $code)"
  [ $code -eq 0 ] && written="$written $name"
done
for name in $written; do
  for i in 1 2 3; do mlflow_ok && break; sleep 60; done
  $PY -u ds1000.py noter $name >> $ROOT/out/evals/ds1000_$name.log 2>&1
  say "fin notation $name (code $?)"
done
say "FINI"
