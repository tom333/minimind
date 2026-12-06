#!/bin/bash
# Étude 59, suite, une fois lancer_ds1000.sh fini : étalonnage de la niche « analyse de données » (200 tâches de
# corpus/donnees.py), puis première lecture du banc « une fonction dans un vrai module » (MODULES_LIMIT premiers
# problèmes), chaque fois par l'expert puis par le meilleur génome de la fusion (s'il a sa note finale) ; aucune passe
# ne démarre après 15 h 45 (la carte sert à un autre projet après 17 h). Journal : out/nuit/etude59.log.
ROOT=/data/projets/perso/minimind
LOG=$ROOT/out/nuit/etude59.log
PY=$ROOT/.venv/bin/python
LIMIT=${MODULES_LIMIT:-100}
cd $ROOT/trainer || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "$(date '+%H:%M:%S') modules : $*" >> $LOG; }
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
until grep -q "ds1000 : FINI\|ds1000 : lancer.sh pas fini" $LOG; do
  [ "$(now)" -ge 1545 ] && { say "DS-1000 pas fini à 15 h 45 : rien n'est lancé"; exit 1; }
  sleep 60
done
[ -s $ROOT/dataset/bancs/modules.jsonl ] || { say "banc absent : rien n'est lancé"; exit 1; }
declare -A WEIGHTS=([expert]="" [fusion]="--weights ../out/evolution/fusion_s1_meilleur_1024.pth")
NAMES="expert fusion"
grep -q "aucune mesure" $LOG && NAMES="expert"
for name in $NAMES; do
  gate etalonnage_donnees_$name || continue
  say "début etalonnage_donnees_$name"
  $PY -u ../docs/etudes/scripts/59/etalonner_donnees.py $name ${WEIGHTS[$name]#--weights } > ../out/evals/etalonnage_donnees_$name.log 2>&1
  say "fin etalonnage_donnees_$name (code $?)"
done
for name in $NAMES; do
  gate verifier_modules_$name || continue
  say "début verifier_modules_$name"
  $PY -u verifier.py modules --k 10 --batch 96 --dtype bfloat16 --max_new 256 --workers 4 --passing_only --limit $LIMIT \
    ${WEIGHTS[$name]} --name verifier_modules_$name > ../out/evals/verifier_modules_$name.log 2>&1
  say "fin verifier_modules_$name (code $?)"
done
$PY -u ../docs/etudes/scripts/59/modules_bilan.py > $ROOT/out/nuit/modules_bilan.log 2>&1
say "fin bilan (code $?)"
say "FINI"
