#!/bin/bash
# Étude 61, après l'étape 1 (processus $AVANT : docs/etudes/scripts/59/lancer_etape1.sh, qui suit l'étude 60) :
#  1. règle 2 de choix.txt (adoption.py, processeur) : la fusion de l'étude 59 devient-elle le point de départ ?
#  2. diagnostic avant la fusion jugée sur les bogues (trainer/fusion_bogues.py, carte) : les tâches « bogues » de la
#     niche (fichiers 0-79) lues en une passe avant par l'ancêtre, chaque lignée de niches_s1 seule, la moyenne et la
#     somme des acquis, et le génome retenu de fusion_s1 ; marge, pertes et décisions justes aux jetons de décision.
#     Énoncés de plus de 1 792 tokens : lecture_longue.py (règle 3.3) : le génome RoPE de l'étude 60 si son verdict V1
#     est oui et si V4 ne montre pas de recul, sinon la fenêtre des 1 792 derniers tokens.
# Accord de l'utilisateur : carte libre de 20 h 30 à 6 h 30 (7 décembre) ; diagnostic accepté (« A et oui pour les 2 »),
# conception fixée dans choix.txt (règle 3) avant ce calcul. Le diagnostic ne démarre que si $MINUTES min tiennent avant $FIN, carte
# libre et MLflow joignable ; il n'est pas relancé si out/evolution/diagnostic_bogues.json existe. Journal :
# out/nuit/etude61.log.
#     AVANT=<pid de lancer_etape1.sh> FIN=0630 bash docs/etudes/scripts/61/lancer.sh      (FIN obligatoire)
ROOT=/data/projets/perso/minimind
LOG=$ROOT/out/nuit/etude61.log
PY=$ROOT/.venv/bin/python
FICHE=../out/experts/fiche_250m_code.json
EXPERT=../out/experts/expert-code-edu-s1_1024.pth
SERIES=../out/evolution/niches_s1_population.pt
NAME=diagnostic_bogues
FIN=${FIN:?FIN obligatoire : heure où la carte doit être rendue, hhmm}
MINUTES=${MINUTES:-40}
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
  say "attente de la fin de l'étape 1 (processus $AVANT)"
  while kill -0 $AVANT 2>/dev/null; do sleep 60; done
fi
say "début de l'étude 61, carte rendue à $(date -d @$END '+%d/%m %H h %M')"
$PY -u ../docs/etudes/scripts/61/adoption.py > ../out/evals/adoption_61.log 2>&1
say "fin adoption (code $?) : $(tail -1 ../out/evals/adoption_61.log)"
if [ -e ../out/evolution/$NAME.json ]; then
  say "$NAME existe déjà : pas relancé"
elif gate $NAME $MINUTES; then
  CHOICE=$($PY ../docs/etudes/scripts/61/lecture_longue.py)
  LONG=$(echo "$CHOICE" | head -1)
  say "début $NAME (énoncés longs : $(echo "$CHOICE" | tail -1))"
  $PY -u fusion_bogues.py $EXPERT@$FICHE $SERIES --device cuda --dtype bfloat16 $LONG --name $NAME \
    > ../out/evolution/$NAME.log 2>&1
  say "fin $NAME (code $?)"
fi
say "FINI"
