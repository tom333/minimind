#!/bin/bash
# Étude 62, la carte (accord de l'utilisateur du 8 décembre : « go pour la carte » ; la percée se juge sur le modèle
# seul) : ce que la recherche trouve au-delà de la réponse gloutonne, sur les vrais cas. Pour chaque modèle de $MODELES
# (fusion de l'étude 59 : point de départ ; expert : repère), dans cet ordre, la réponse gloutonne et $K tirages, tous
# notés sur les tests cachés (pas de --passing_only : pass@k les veut tous) :
#   1. bogues : les paires de marches de paires.txt (python carte.py paires 60 : même fonction, même fichier bogué,
#      énoncés de 1 792 tokens au plus) ;
#   2. modules : les $MODULES premiers problèmes du banc « une fonction dans un vrai module » ;
#   3. données : les $DONNEES premières tâches de la niche « analyse de données » (docs/etudes/scripts/59/
#      etalonner_donnees.py).
# Puis carte.py (processeur) : pass@k, frontière, marche 1 contre marche 2, localisation ; out/evals/carte_62.json.
# Portes : une passe ne démarre que si sa durée de carte prévue tient avant $FIN, carte libre et MLflow joignable ; une
# passe qui tient encore la carte à $FIN est arrêtée (la carte est rendue à l'heure, la passe est perdue). Le bac à
# sable suit l'écriture, carte rendue : il peut finir après $FIN. Une passe dont le résultat existe n'est pas refaite
# (relance après une passe sautée). Journal : out/nuit/etude62.log.
#     FIN=1700 bash docs/etudes/scripts/62/lancer.sh     (FIN obligatoire, hhmm ; DEBUT=2030 : rien avant cette heure ;
#                                                         MODELES=fusion : sans le repère ; K : tirages, 100)
ROOT=/data/projets/perso/minimind
HERE=$ROOT/docs/etudes/scripts/62
EVALS=$ROOT/out/evals
LOG=$ROOT/out/nuit/etude62.log
PY=$ROOT/.venv/bin/python
FUSION=$ROOT/out/evolution/fusion_s1_meilleur_1024.pth
MODELES=${MODELES:-fusion expert}
K=${K:-100}
MODULES=100
DONNEES=100
BOGUES=$(wc -l < $HERE/paires.txt)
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
# Minutes de carte prévues, chargement compris : réponse gloutonne et $K tirages par tâche, au débit d'écriture de
# l'étape 1 du 8 décembre (modules : 1 100 écritures en 3,0 min ; données : 1 000 en 1,4 min) ; bogues courts jamais
# écrits en tirages : 250 par minute supposées (énoncés de 870 tokens en médiane, --max_new 512).
minutes() { echo $(( 3 + $1 * (K + 1) / $2 )); }  # tâches, écritures par minute
run() {  # nom de la passe, minutes de carte prévues, résultat, commande… (journal out/evals/<nom>.log)
  local name=$1 need=$2 result=$3 pid
  shift 3
  [ -s $result ] && { say "$name déjà faite : pas refaite"; return; }
  gate $name $need || return
  say "début $name ($need min de carte prévues)"
  "$@" > $EVALS/$name.log 2>&1 &
  pid=$!
  while kill -0 $pid 2>/dev/null; do  # « tirages faits en » : la passe a rendu la carte
    if [ $(date +%s) -ge $END ] && ! grep -q "tirages faits en" $EVALS/$name.log; then
      say "ARRÊT de $name : la carte est encore prise à $FIN"
      kill $pid
      break
    fi
    sleep 30
  done
  wait $pid
  say "fin $name (code $?)"
}
if [ -n "$DEBUT" ]; then  # jamais avant l'heure accordée
  BEGIN=$(date -d "${DEBUT:0:2}:${DEBUT:2:2}" +%s) || exit 1
  while [ $(date +%s) -lt $BEGIN ]; do sleep 60; done
fi
TOTAL=$(( $(minutes $BOGUES 250) + $(minutes $MODULES 360) + $(minutes $DONNEES 700) ))
say "début de l'étude 62 ($MODELES ; $K tirages ; $TOTAL min de carte prévues par modèle), carte rendue à $(date -d @$END '+%d/%m %H h %M') : attente d'une carte libre"
until [ "$(used)" -lt 1500 ] && sleep 60 && [ "$(used)" -lt 1500 ]; do  # veille LocalAI : deux relevés à une minute
  [ $(date +%s) -ge $END ] && { say "carte jamais libre avant $FIN : rien n'est lancé"; exit 1; }
  sleep 60
done
for m in $MODELES; do
  if [ $m = fusion ]; then weights=$FUSION; else weights=""; fi
  run carte_bogues_$m $(minutes $BOGUES 250) $EVALS/carte_bogues_$m.jsonl \
    $PY -u verifier.py bogues --k $K --batch 96 --dtype bfloat16 --max_new 512 --workers 4 --problems $HERE/paires.txt \
    ${weights:+--weights $weights} --name carte_bogues_$m
  run carte_modules_$m $(minutes $MODULES 360) $EVALS/carte_modules_$m.jsonl \
    $PY -u verifier.py modules --k $K --batch 96 --dtype bfloat16 --max_new 256 --workers 4 --limit $MODULES \
    ${weights:+--weights $weights} --name carte_modules_$m
  run etalonnage_donnees_carte_$m $(minutes $DONNEES 700) $EVALS/etalonnage_donnees_carte_$m.json \
    env DONNEES_N=$DONNEES DONNEES_K=$K $PY -u ../docs/etudes/scripts/59/etalonner_donnees.py carte_$m $weights
done
for i in 1 2 3; do mlflow_ok && break; sleep 60; done
$PY -u $HERE/carte.py $MODELES > $EVALS/carte_62.log 2>&1
say "fin de carte.py (code $?)"
say "FINI"
