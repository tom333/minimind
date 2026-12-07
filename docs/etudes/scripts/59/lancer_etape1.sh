#!/bin/bash
# Étape 1 (accord du 7 décembre : « oui, ajoute l'étape 1 »), après la série de l'étude 60 (processus $AVANT), sur la
# carte rendue jusqu'à $FIN (hhmm) : DS-1000 réécrit par l'expert avec la nouvelle écriture par lots (vitesse et réponses
# gloutonnes face à l'écriture d'avant : sdpa_ds1000.py) ; étalonnage de la niche « analyse de données » (expert, puis
# meilleur génome de la fusion) ; première lecture du banc « modules » ($LIMIT premiers problèmes, expert puis fusion ;
# modules_bilan.py, aussi sans les problèmes déjà vus à l'entraînement). Une passe ne démarre que si sa durée prévue
# tient avant $FIN, carte libre et MLflow joignable. Notation DS-1000 et comparaison à la fin, dans le bac à sable,
# sans carte. Journal : out/nuit/etape1.log.
# $DEBUT (hhmm, facultatif) : rien ne démarre avant cette heure.
#     AVANT=<pid du lanceur de l'étude 60> DEBUT=2030 FIN=0630 bash docs/etudes/scripts/59/lancer_etape1.sh
ROOT=/data/projets/perso/minimind
LOG=$ROOT/out/nuit/etape1.log
PY=$ROOT/.venv/bin/python
FUSION=$ROOT/out/evolution/fusion_s1_meilleur_1024.pth
FIN=${FIN:?FIN obligatoire : heure où la carte doit être rendue, hhmm}
LIMIT=${MODULES_LIMIT:-100}
cd $ROOT/trainer || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "$(date '+%H:%M:%S') $*" >> $LOG; }
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
END=$(date -d "${FIN:0:2}:${FIN:2:2}" +%s) || exit 1
[ $END -le $(date +%s) ] && END=$(( END + 86400 ))  # FIN déjà passée aujourd'hui : demain
mlflow_ok() {
  timeout 120 $PY -I -c "
import mlflow, os
mlflow.set_tracking_uri(os.environ.get('MINIMIND_MLFLOW_URI', 'https://mlflow.tgu.ovh'))
assert mlflow.get_experiment_by_name('minimind-evolution').experiment_id == '116'" > /dev/null 2>&1
}
gate() {  # nom de la passe, minutes prévues : heure, carte libre, MLflow
  if [ $(( $(date +%s) + $2 * 60 )) -gt $END ]; then say "SAUTÉE $1 : moins de $2 min avant $FIN"; return 1; fi
  for i in 1 2 3; do [ "$(used)" -lt 1500 ] && mlflow_ok && return 0; sleep 60; done
  say "SAUTÉE $1 : carte occupée ou MLflow injoignable"; return 1
}
if [ -n "$AVANT" ]; then
  say "attente de la fin du lanceur de l'étude 60 (processus $AVANT)"
  while kill -0 $AVANT 2>/dev/null; do sleep 60; done
fi
if [ -n "$DEBUT" ]; then  # jamais avant que la carte soit rendue, même si l'étude 60 s'arrête tôt
  BEGIN=$(date -d "${DEBUT:0:2}:${DEBUT:2:2}" +%s) || exit 1
  while [ $(date +%s) -lt $BEGIN ]; do sleep 60; done
fi
say "début de l'étape 1, carte rendue à $(date -d @$END '+%d/%m %H h %M')"
ds1000=0
if gate ds1000_expert_sdpa 40; then
  say "début écriture DS-1000 expert_sdpa"
  (cd $ROOT/docs/etudes/scripts/59 && $PY -u ds1000.py ecrire expert_sdpa > $ROOT/out/evals/ds1000_expert_sdpa.log 2>&1)
  code=$?
  say "fin écriture DS-1000 expert_sdpa (code $code)"
  [ $code -eq 0 ] && ds1000=1
fi
for name in expert fusion; do
  gate etalonnage_donnees_$name 15 || continue
  say "début etalonnage_donnees_$name"
  if [ $name = fusion ]; then weights=$FUSION; else weights=""; fi
  $PY -u ../docs/etudes/scripts/59/etalonner_donnees.py $name $weights > ../out/evals/etalonnage_donnees_$name.log 2>&1
  say "fin etalonnage_donnees_$name (code $?)"
done
for name in expert fusion; do
  gate verifier_modules_$name 20 || continue
  say "début verifier_modules_$name"
  if [ $name = fusion ]; then weights="--weights $FUSION"; else weights=""; fi
  $PY -u verifier.py modules --k 10 --batch 96 --dtype bfloat16 --max_new 256 --workers 4 --passing_only --limit $LIMIT \
    $weights --name verifier_modules_$name > ../out/evals/verifier_modules_$name.log 2>&1
  say "fin verifier_modules_$name (code $?)"
done
[ -s ../out/evals/verifier_modules_expert.jsonl ] && { $PY -u ../docs/etudes/scripts/59/modules_bilan.py > $ROOT/out/nuit/modules_bilan.log 2>&1; say "fin bilan des modules (code $?)"; }
if [ $ds1000 -eq 1 ]; then  # bac à sable, sans carte
  for i in 1 2 3; do mlflow_ok && break; sleep 60; done
  (cd $ROOT/docs/etudes/scripts/59 && $PY -u ds1000.py noter expert_sdpa >> $ROOT/out/evals/ds1000_expert_sdpa.log 2>&1)
  say "fin notation DS-1000 expert_sdpa (code $?)"
  $PY -u ../docs/etudes/scripts/59/sdpa_ds1000.py > $ROOT/out/evals/ds1000_sdpa.log 2>&1
  say "fin comparaison de l'écriture (code $?)"
fi
say "FINI"
