#!/bin/bash
# Étude 60 : gènes de RoPE (trainer/genes_rope.py). À lancer seulement avec l'accord de l'utilisateur pour la carte (elle
# sert aussi à un autre projet), et après choix.txt (verdicts fixés avant toute mesure). Série rope_s1 : $HOURS h de
# CMA-ES sur les extraits « lire loin » de la sélection, le choix sur d'autres extraits de la sélection, puis la note
# finale sur les 281 extraits tenus à part ;
# puis les 518 énoncés de plus de 1 792 tokens du banc « bogues » (le génome ne sert qu'à eux : en dessous, les tables
# d'origine), réponse gloutonne, --max_new 512 (corps de 491 tokens au plus) : le meilleur génome, l'expert tel quel,
# l'expert qui ne lit que leurs $WINDOW derniers tokens ; puis bilan.py (verdicts de choix.txt). Attend une carte
# libre (< 1500 Mo à deux relevés espacés d'une minute). $FIN (hhmm : aujourd'hui, ou demain si l'heure est passée)
# est l'heure où la carte doit être rendue : la série ne démarre que si tout tient avant (choix et note finale : 30 min,
# passes « bogues » : $PASS min chacune) ; une passe ne démarre que s'il reste $PASS min. Rien n'est lancé si une série
# rope_s1 existe déjà (son journal .jsonl). $DEBUT (hhmm, facultatif) : rien ne démarre avant cette heure (la carte
# peut sembler libre avant d'être rendue). Journal : out/nuit/etude60.log.
#     DEBUT=2030 FIN=0630 HOURS=2.5 WINDOW=1792 bash docs/etudes/scripts/60/lancer.sh      (FIN obligatoire)
ROOT=/data/projets/perso/minimind
LOG=$ROOT/out/nuit/etude60.log
FICHE=../out/experts/fiche_250m_code.json
EXPERT=../out/experts/expert-code-edu-s1_1024.pth
BEST=../out/evolution/rope_s1_meilleur.json
BANC=../out/evolution/rope_s1_banc.json
HOURS=${HOURS:-2.5}
FIN=${FIN:?FIN obligatoire : heure où la carte doit être rendue, hhmm}
WINDOW=${WINDOW:-1792}
PASS=${PASS:-25}
cd $ROOT/trainer || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "$(date '+%H:%M:%S') $*" >> $LOG; }
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
END=$(date -d "${FIN:0:2}:${FIN:2:2}" +%s) || exit 1
[ $END -le $(date +%s) ] && END=$(( END + 86400 ))  # FIN déjà passée aujourd'hui : demain
LAST=$(( END - $(awk -v h=$HOURS -v p=$PASS 'BEGIN { print int(h * 3600) + 30 * 60 + 3 * p * 60 }') ))  # dernier départ de la série
mlflow_ok() {
  timeout 120 ../.venv/bin/python -I -c "
import mlflow, os
mlflow.set_tracking_uri(os.environ.get('MINIMIND_MLFLOW_URI', 'https://mlflow.tgu.ovh'))
assert mlflow.get_experiment_by_name('minimind-evolution').experiment_id == '116'" > /dev/null 2>&1
}
gate() {  # nom de la passe, minutes qu'elle demande : heure, puis MLflow
  if [ $(( $(date +%s) + $2 * 60 )) -gt $END ]; then say "SAUTÉE $1 : moins de $2 min avant $FIN"; return 1; fi
  for i in 1 2 3; do mlflow_ok && return 0; sleep 60; done
  say "SAUTÉE $1 : MLflow injoignable"; return 1
}
bogues() {  # nom de la passe, puis options de verifier.py
  local name=verifier_bogues_rope_$1
  shift
  gate $name $PASS || return
  say "début $name"
  ../.venv/bin/python -u verifier.py bogues --k 0 --batch 64 --dtype bfloat16 --max_new 512 --min_tokens 1793 --workers 4 "$@" \
    --name $name > ../out/evals/$name.log 2>&1
  say "fin $name (code $?)"
}
[ -e ../out/evolution/rope_s1.jsonl ] && { say "une série rope_s1 existe déjà : rien n'est lancé"; exit 1; }
if [ -n "$DEBUT" ]; then
  BEGIN=$(date -d "${DEBUT:0:2}:${DEBUT:2:2}" +%s) || exit 1
  [ $BEGIN -gt $(date +%s) ] && say "attente de $DEBUT : la carte n'est pas encore rendue"
  while [ $(date +%s) -lt $BEGIN ]; do sleep 60; done
fi
say "attente d'une carte libre (dernier départ de la série : $(date -d @$LAST '+%d/%m %H h %M'), carte rendue à $(date -d @$END '+%d/%m %H h %M'))"
while :; do
  [ $(date +%s) -gt $LAST ] && { say "carte pas libre à temps : rien n'est lancé"; exit 1; }
  if [ "$(used)" -lt 1500 ]; then
    sleep 60
    [ "$(used)" -lt 1500 ] && break
  fi
  sleep 60
done
gate rope_s1 $(( (END - LAST) / 60 )) || exit 1  # tout doit tenir avant FIN
say "carte libre ($(used) Mo) : début rope_s1"
../.venv/bin/python -u genes_rope.py $EXPERT@$FICHE --device cuda --dtype bfloat16 --hours $HOURS --name rope_s1 \
  > ../out/evolution/rope_s1.log 2>&1
code=$?
say "fin rope_s1 (code $code)"
{ [ $code -eq 0 ] && [ -f $BANC ]; } || { say "pas de note finale : aucune mesure"; exit 1; }
bogues meilleur --rope $BEST
bogues identite
bogues fenetre --window $WINDOW
../.venv/bin/python -u ../docs/etudes/scripts/60/bilan.py > $ROOT/out/nuit/rope_bilan.log 2>&1
say "fin bilan (code $?)"
say "FINI"
