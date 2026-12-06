#!/bin/bash
# File de nuit du 6 au 7 décembre 2026 : exécute une à une les étapes de etapes.txt, relu avant chaque étape (on peut
# en ajouter ou en insérer pendant la nuit). Ligne : <carte|cpu> <minutes estimées> <nom> <commande, lancée depuis
# trainer/>. On prend la première étape dont le nom n'est pas dans out/nuit/faits.txt. Une étape « carte » ne part
# qu'entre 20 h 30 et 6 h 30, s'il lui reste le temps de finir avant 6 h 30 (veille LocalAI de 6 h 40), carte libre
# (< 1500 Mo) et MLflow joignable ; sinon elle est sautée (notée au journal). Pause : créer out/nuit/pause.
ROOT=/data/projets/perso/minimind
STEPS=$ROOT/docs/etudes/scripts/54/etapes.txt
OUT=$ROOT/out/nuit
DONE=$OUT/faits.txt
touch $DONE
cd $ROOT/trainer || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
since() { echo $(( (10#$(date +%H) * 60 + 10#$(date +%M) - 1230 + 1440) % 1440 )); }  # minutes depuis 20 h 30
say() { echo "$(date '+%H:%M:%S') $*"; }
night=0  # 1 dès qu'on est entré dans la fenêtre : après 6 h 30, les étapes carte sont sautées
while :; do
  while [ -e $OUT/pause ]; do sleep 30; done
  line=$(awk -v done="$DONE" 'BEGIN { while ((getline n < done) > 0) seen[n] = 1 }
         /^(carte|cpu) / && !($3 in seen) { print; exit }' $STEPS)
  [ -z "$line" ] && { say "plus d'étape : FINI"; break; }
  read -r kind est name cmd <<< "$line"
  if [ "$kind" = carte ]; then
    skip=""
    while :; do
      t=$(since)
      if [ $t -lt 600 ]; then night=1; fi
      if [ $t -ge 600 ]; then
        [ $night = 1 ] && { skip="fenêtre close (6 h 30)"; break; }
        sleep 60; continue
      fi
      [ $((t + est)) -gt 600 ] && { skip="pas le temps de finir avant 6 h 30 ($est min)"; break; }
      [ -e $OUT/pause ] && { sleep 30; continue; }
      [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 1500 ] || { sleep 60; continue; }
      break
    done
    if [ -z "$skip" ]; then
      ok=0
      for i in 1 2 3; do
        timeout 120 ../.venv/bin/python -I -c "
import mlflow, os
mlflow.set_tracking_uri(os.environ.get('MINIMIND_MLFLOW_URI', 'https://mlflow.tgu.ovh'))
assert mlflow.get_experiment_by_name('minimind-evolution').experiment_id == '116'" > /dev/null 2>&1 && { ok=1; break; }
        sleep 60
      done
      [ $ok = 1 ] || skip="MLflow injoignable"
    fi
    if [ -n "$skip" ]; then say "SAUTÉE $name : $skip"; echo "$name" >> $DONE; continue; fi
  fi
  say "début $name ($kind, ~$est min) : $cmd"
  bash -c "$cmd" > $OUT/$name.log 2>&1
  say "fin $name (code $?)"
  echo "$name" >> $DONE
done
