#!/bin/bash
# Relance du 8 décembre après la panne de la nuit (écriture par lots refusée sur la carte ; correction 748fa0f).
# Accord de l'utilisateur : « lance après la veille matinale ». Attend une carte libre (veille LocalAI finie : moins de
# 1 500 Mo deux fois à une minute d'écart), contrôle l'écriture par lots sur la carte (controle_ecriture.py ; arrêt
# s'il échoue), puis :
#  1. étude 60 : les trois passes « bogues » (V3, V4 de choix.txt), puis bilan.py ;
#  2. étape 1 (docs/etudes/scripts/59/lancer_etape1.sh, avec ses propres portes ; journal out/nuit/etape1.log) ;
#  3. règle 2 de l'étude 61 (adoption.py : la fusion devient-elle le point de départ ?).
# Une passe ne démarre que si sa durée prévue tient avant $FIN, carte libre et MLflow joignable. Journal :
# out/nuit/relance.log.
#     FIN=1700 bash docs/etudes/scripts/61/relancer.sh      (FIN obligatoire, hhmm)
ROOT=/data/projets/perso/minimind
LOG=$ROOT/out/nuit/relance.log
PY=$ROOT/.venv/bin/python
BEST=../out/evolution/rope_s1_meilleur.json
WINDOW=1792
PASS=25
FIN=${FIN:?FIN obligatoire : heure où la carte doit être rendue, hhmm}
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
bogues() {  # nom de la passe, puis options de verifier.py (mêmes que docs/etudes/scripts/60/lancer.sh)
  local name=verifier_bogues_rope_$1
  shift
  gate $name $PASS || return
  say "début $name"
  $PY -u verifier.py bogues --k 0 --batch 64 --dtype bfloat16 --max_new 512 --min_tokens 1793 --workers 4 "$@" \
    --name $name > ../out/evals/$name.log 2>&1
  say "fin $name (code $?)"
}
say "attente d'une carte libre (veille LocalAI), carte rendue à $(date -d @$END '+%d/%m %H h %M')"
while :; do
  [ $(( $(date +%s) + 3 * 3600 )) -gt $END ] && { say "carte pas libre à temps : rien n'est lancé"; exit 1; }
  if [ "$(used)" -lt 1500 ]; then
    sleep 60
    [ "$(used)" -lt 1500 ] && break
  fi
  sleep 60
done
say "carte libre ($(used) Mo) : contrôle de l'écriture par lots"
$PY -u ../docs/etudes/scripts/61/controle_ecriture.py > ../out/evals/controle_ecriture.log 2>&1
code=$?
say "fin du contrôle (code $code) : $(tail -1 ../out/evals/controle_ecriture.log)"
[ $code -eq 0 ] || { say "écriture encore en panne sur la carte : rien d'autre n'est lancé"; exit 1; }
bogues meilleur --rope $BEST
bogues identite
bogues fenetre --window $WINDOW
$PY -u ../docs/etudes/scripts/60/bilan.py > $ROOT/out/nuit/rope_bilan.log 2>&1
say "fin bilan de l'étude 60 (code $?)"
say "début de l'étape 1 (journal out/nuit/etape1.log)"
FIN=$FIN bash $ROOT/docs/etudes/scripts/59/lancer_etape1.sh
say "fin de l'étape 1 (code $?)"
$PY -u ../docs/etudes/scripts/61/adoption.py > ../out/evals/adoption_61.log 2>&1
say "fin adoption (code $?) : $(command grep '^décision' ../out/evals/adoption_61.log | tail -1)"
say "FINI"
