#!/bin/bash
# Étude 66, P2b (règle de l'étude 65 inchangée ; ajout de 19:01 du choix.txt de 66) : le creux de la remesure de P2a
# 1 h 30 de calcul, puis le dense 2 h 30, depuis la Fusion, sur les mêmes séquences dans le même ordre. Budgets en
# tokens tirés des débits de la remesure (out/evals/etude66_p2a.json), options du creux tirées de la règle de 18:09
# (out/evals/etude66_leviers.json). Une évaluation toutes les 30 min de calcul (3 pour le creux, 5 pour le dense), la
# dernière en fin de run ; max_hours ne sert que de garde-fou.
# Portes : rien avant $DEBUT ; ensuite chaque run attend la carte libre (moins de 1 500 Mio pris : la veille LocalAI de
# 20 h la garde jusqu'à ~20 h 31) et ne part que s'il peut finir avant $FIN. Une passe dont le journal porte « mémoire max
# de la carte » (run fini) n'est pas refaite. Chaque run est confiné à 30 Go de mémoire centrale, sans échange.
#     DEBUT=2030 FIN=0630 setsid nohup bash docs/etudes/scripts/66/lancer_p2b.sh > out/etude66/lancer_p2b.log 2>&1 < /dev/null &
ROOT=/data/projets/perso/minimind
OUT=$ROOT/out/etude66
PY=$ROOT/.venv/bin/python
DEBUT=${DEBUT:?DEBUT obligatoire : heure à partir de laquelle la carte est accordée, hhmm}
FIN=${FIN:?FIN obligatoire : heure où la carte doit être rendue, hhmm}
START=$(date -d "${DEBUT:0:2}:${DEBUT:2:2}" +%s) || exit 1
END=$(date -d "${FIN:0:2}:${FIN:2:2}" +%s) || exit 1
[ $END -le $START ] && END=$(( END + 86400 ))  # FIN avant DEBUT : le lendemain
cd $ROOT/trainer || exit 1
export TORCHINDUCTOR_COMPILE_THREADS=1  # compilation dans le processus : pas de pool de processus dans le plafond de 30 Go
mkdir -p $OUT/p2b
# variante retenue par la remesure, débits mesurés → budgets (tokens, multiples de 20 480), intervalles d'évaluation et
# de journal (pas) ; puis les options du creux
read -r EXPERTS CREUX_TOKENS CREUX_EVAL CREUX_LOG DENSE_TOKENS DENSE_EVAL DENSE_LOG CREUX < <($PY - <<'EOF'
import json
r = json.load(open("/data/projets/perso/minimind/out/evals/etude66_p2a.json"))
choice = json.load(open("/data/projets/perso/minimind/out/evals/etude66_leviers.json"))["choix"]
assert r["verdict"].startswith("P2b avec") and choice, (r["verdict"], choice)
variant = r["verdict"].split()[-1]
def budget(hours, tps):
    return int(hours * 3600 * tps) // 20_480 * 20_480
def near(n, target):  # diviseur de n le plus proche : chaque évaluation suit une ligne de pas, sa durée se lit au journal
    return min((d for d in range(1, n + 1) if n % d == 0), key=lambda d: abs(d - target))
creux, dense = budget(1.5, r[variant]["tokens_par_s"]), budget(2.5, r["p2a-dense"]["tokens_par_s"])
ce, de = creux // 20_480 // 3, dense // 4_096 // 5
print(variant.removeprefix("p2a-creux"), creux, ce, near(ce, 50), dense, de, near(de, 250), choice)
EOF
)
[ -n "$CREUX" ] || { echo "remesure sans verdict utilisable : P2b non lancé"; exit 1; }
COMMON="--data_path ../dataset/code/suite/code_suite.jsonl --tokenizer_path ../dataset/code/tokenizer_fr65_16k_code
  --from_weight fusion_s1_meilleur --from_dir ../out/evolution --save_dir $OUT/p2b --hidden_size 1024
  --num_hidden_layers 18 --max_seq_len 2048 --optimizer muon --muon_lr 0.003 --learning_rate 2e-4 --warmup_ratio 0.02
  --weight_decay 0.1 --packing 1 --use_compile 1 --save_resume 0 --seed 65 --num_workers 0 --epochs 1
  --use_mlflow --mlflow_experiment minimind-pretrain"
run() {  # nom, minutes de carte prévues, options propres à la passe
  local name=$1 need=$2 log=$OUT/$1.log used
  shift 2
  grep -qs "mémoire max de la carte" $log && { echo "$name déjà faite : pas refaite"; return; }
  while :; do
    if [ $(( $(date +%s) + need * 60 )) -gt $END ]; then echo "$(date +%T) SAUTÉE $name : moins de $need min avant $FIN"; return; fi
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ -n "$used" ] && [ "$used" -lt 1500 ] && break
    sleep 60
  done
  echo "$(date +%T) $name ($(grep MemAvailable /proc/meminfo | tr -s ' '))"
  systemd-run --user --scope --quiet -p MemoryMax=30G -p MemorySwapMax=0 /usr/bin/time -v $PY -u train_pretrain.py $COMMON --save_weight $name --run_name etude66-$name "$@" 2>&1 \
    | while IFS= read -r line; do printf '%s %s\n' "$(date +%s.%N)" "$line"; done > $log
  echo "$(date +%T) fin $name"
}
echo "creux à $EXPERTS experts ($CREUX) : $CREUX_TOKENS tokens, évaluation tous les $CREUX_EVAL pas, journal tous les $CREUX_LOG ; dense : $DENSE_TOKENS tokens, $DENSE_EVAL, $DENSE_LOG"
while [ $(date +%s) -lt $START ]; do sleep 60; done
# minutes prévues : le garde-fou max_hours (2,0 h et 3,2 h) plus ~5 min de mise en route
run p2b-creux 125 --batch_size 10 --accumulation_steps 1 --experts $EXPERTS --loss_chunk 4096 $CREUX \
  --max_tokens $CREUX_TOKENS --eval_interval $CREUX_EVAL --log_interval $CREUX_LOG --save_interval 1000000 --max_hours 2.0
run p2b-dense 197 --batch_size 2 --accumulation_steps 5 --max_tokens $DENSE_TOKENS --eval_interval $DENSE_EVAL \
  --log_interval $DENSE_LOG --save_interval 1000000 --max_hours 3.2
if compgen -G "$OUT/p2b-*.log" > /dev/null; then
  $PY $ROOT/docs/etudes/scripts/65/bilan_p2b.py $OUT $ROOT/out/evals/etude66_p2b.json 66
else
  echo "aucun run de P2b : pas de bilan"
fi
