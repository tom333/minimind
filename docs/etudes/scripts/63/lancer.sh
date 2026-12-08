#!/bin/bash
# Étude 63 (accord du 9 décembre : « GO », environ 30 min de carte) : les deux murs de la croissance, mesurés, et le
# pré-test du « départ à chaud » sur de vraies mises à jour du 250M. Règles : choix.txt. Dans l'ordre :
#   1. vidages (carte) : gradients reçus par Muon en fin de session 2, régimes A (cumul de 5) et B (cumul de 1) ;
#   2. décomposition exacte (processeur, carte rendue) ;
#   3. passe carte du pré-test : qualité de chaque méthode en bfloat16, coûts ;
#   4. banc de croissance (carte), un processus par taille, par taille croissante (les plus grandes tailles sont
#      sautées les premières si le budget s'épuise) ;
#   5. bilan (processeur) : règle de choix.txt, MLflow.
# Portes : une passe de carte ne démarre que si la carte est libre (moins de 1 500 Mio pris), si sa durée prévue tient
# dans ce qui reste du budget de carte ($BUDGET min) et avant $FIN ; une passe encore en cours à $FIN est arrêtée. Une
# passe dont le résultat existe n'est pas refaite. Journal : out/nuit/etude63.log.
#     FIN=0200 bash docs/etudes/scripts/63/lancer.sh     (FIN obligatoire, hhmm : la carte est rendue à cette heure ;
#                                                         DEJA=1227 : secondes de carte d'un lancement précédent)
ROOT=/data/projets/perso/minimind
HERE=$ROOT/docs/etudes/scripts/63
OUT=$ROOT/out/etude63
EVALS=$ROOT/out/evals
LOG=$ROOT/out/nuit/etude63.log
PY=$ROOT/.venv/bin/python
BUDGET=30
FIN=${FIN:?FIN obligatoire : heure où la carte doit être rendue, hhmm}
cd $ROOT/trainer || exit 1
mkdir -p $OUT $EVALS $ROOT/out/nuit
say() { echo "$(date '+%H:%M:%S') $*" >> $LOG; }
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
END=$(date -d "${FIN:0:2}:${FIN:2:2}" +%s) || exit 1
[ $END -le $(date +%s) ] && END=$(( END + 86400 ))  # FIN déjà passée aujourd'hui : demain
CARD=${DEJA:-0}  # secondes de carte consommées, chargement et compilation compris (DEJA : celles d'un lancement précédent)
gate() {  # nom de la passe, minutes prévues : budget, heure, carte libre
  if [ $(( CARD + $2 * 60 )) -gt $(( BUDGET * 60 )) ]; then say "SAUTÉE $1 : $2 min ne tiennent plus dans le budget de $BUDGET min"; return 1; fi
  if [ $(( $(date +%s) + $2 * 60 )) -gt $END ]; then say "SAUTÉE $1 : moins de $2 min avant $FIN"; return 1; fi
  for i in 1 2 3; do [ "$(used)" -lt 1500 ] && return 0; sleep 60; done
  say "SAUTÉE $1 : carte occupée"; return 1
}
run() {  # nom de la passe, minutes de carte prévues, résultat, commande… (journal out/evals/<nom>.log)
  local name=$1 need=$2 result=$3 pid start
  shift 3
  [ -s $result ] && { say "$name déjà faite : pas refaite"; return; }
  gate $name $need || return
  say "début $name ($need min de carte prévues)"
  start=$(date +%s)
  "$@" > $EVALS/$name.log 2>&1 &
  pid=$!
  while kill -0 $pid 2>/dev/null; do
    if [ $(date +%s) -ge $END ]; then say "ARRÊT de $name : la carte est encore prise à $FIN"; kill $pid; break; fi
    sleep 5
  done
  wait $pid
  local code=$?
  CARD=$(( CARD + $(date +%s) - start ))
  say "fin $name (code $code ; carte consommée : $(( CARD / 60 )) min $(( CARD % 60 )) s)"
}
dump() {  # régime, cumul, micro-pas du calendrier (échauffement de 2 % = 15 mises à jour) : recette de la session 2
  $PY -u train_pretrain.py --dump_muon_dir $OUT/$1 --dump_muon_from 60 --dump_muon_count 25 \
    --accumulation_steps $2 --max_steps $3 --seed 47 \
    --data_path ../dataset/code/session2.jsonl --tokenizer_path ../dataset/code/tokenizer_fr65_16k_code \
    --from_dir ../out/etude_expert-code-250m-s2 --from_weight expert-code-250m-s2-t0 \
    --optimizer muon --muon_lr 0.003 --learning_rate 2e-4 --warmup_ratio 0.02 --weight_decay 0.1 \
    --max_seq_len 2048 --batch_size 2 --packing 1 --use_compile 1 --hidden_size 1024 --num_hidden_layers 18 \
    --save_dir $OUT --eval_interval 1000000 --save_interval 1000000 --log_interval 50
}
say "début de l'étude 63 (budget de carte : $BUDGET min), carte rendue à $(date -d @$END '+%d/%m %H h %M')"
run etude63_vidage_A 6 $OUT/A/maj24.pt dump A 5 3750
run etude63_vidage_B 4 $OUT/B/maj24.pt dump B 1 750
for regime in A B; do
  [ -s $OUT/$regime/maj24.pt ] || continue  # vidage manquant : la passe carte du pré-test le dira
  [ -s $OUT/$regime/exact.json ] && continue
  say "début de la décomposition exacte $regime (processeur)"
  CUDA_VISIBLE_DEVICES='' $PY -u $HERE/pretest.py exact $OUT/$regime > $EVALS/pretest_63_exact_$regime.log 2>&1
  say "fin de la décomposition exacte $regime (code $?)"
done
run pretest_63 4 $EVALS/pretest_63.json $PY -u $HERE/pretest.py carte $EVALS/pretest_63.json A=$OUT/A B=$OUT/B
for size in "1024 18" "1024 36" "1536 18" "1536 24" "2048 20"; do
  set -- $size
  run croissance_63_$1x$2 3 $EVALS/croissance_63_$1x$2.json $PY -u $HERE/banc_croissance.py $1 $2 $EVALS/croissance_63_$1x$2.json
done
# Ajouts après coup (fin de choix.txt) : le banc avec un micro-lot de 1 × 2 048 tokens et un cumul de 10, pour les
# tailles qui ne tiennent pas au micro-lot des sessions ; puis des lectures sur processeur, sans verdict.
for size in "1536 18" "1024 36" "1536 24"; do
  set -- $size
  run croissance_63_${1}x${2}_lot1 3 $EVALS/croissance_63_${1}x${2}_lot1.json $PY -u $HERE/banc_croissance.py $1 $2 $EVALS/croissance_63_${1}x${2}_lot1.json 1 10
done
if [ ! -s $EVALS/apres_coup_63.json ]; then
  say "début des lectures après coup (processeur)"
  CUDA_VISIBLE_DEVICES='' $PY -u $HERE/apres_coup.py $EVALS/apres_coup_63.json A=$OUT/A B=$OUT/B > $EVALS/apres_coup_63.log 2>&1
  say "fin des lectures après coup (code $?)"
fi
$PY -u $HERE/pretest.py bilan $EVALS/pretest_63.json > $EVALS/pretest_63_bilan.log 2>&1
say "fin du bilan (code $?)"
say "FINI"
