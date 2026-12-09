#!/bin/bash
# Étude 65, P2b (règles : choix.txt) : le creux 1 h 30 de calcul, puis le dense 2 h 30, depuis la Fusion, sur les
# mêmes séquences dans le même ordre. Budgets en tokens tirés des débits de P2a (out/evals/etude65_p2a.json), pour que
# chaque cosinus finisse à son terme ; max_hours ne sert que de garde-fou. Une évaluation toutes les 30 min de calcul
# (3 pour le creux, 5 pour le dense), la dernière en fin de run. Porte : carte libre (moins de 1 500 Mio pris) et fin prévue avant $FIN ; une passe
# Chaque run est confiné à 30 Go de mémoire centrale, sans échange (cgroup) : s'il déborde, lui seul est tué.
# dont le journal porte « mémoire max de la carte » (run fini) n'est pas refaite. Journaux : out/etude65/<passe>.log.
#     FIN=0600 bash docs/etudes/scripts/65/lancer_p2b.sh
ROOT=/data/projets/perso/minimind
OUT=$ROOT/out/etude65
PY=$ROOT/.venv/bin/python
FIN=${FIN:?FIN obligatoire : heure où la carte doit être rendue, hhmm}
END=$(date -d "${FIN:0:2}:${FIN:2:2}" +%s) || exit 1
[ $END -le $(date +%s) ] && END=$(( END + 86400 ))  # FIN déjà passée aujourd'hui : demain
cd $ROOT/trainer || exit 1
export TORCHINDUCTOR_COMPILE_THREADS=1  # compilation dans le processus : pas de pool de processus dans le plafond de 30 Go
mkdir -p $OUT/p2b
# variante retenue par P2a, débits mesurés → budgets (tokens, multiples de 20 480) et intervalles d'évaluation (pas)
read -r EXPERTS CREUX_TOKENS CREUX_EVAL DENSE_TOKENS DENSE_EVAL < <($PY - <<'EOF'
import json
r = json.load(open("/data/projets/perso/minimind/out/evals/etude65_p2a.json"))
assert r["verdict"].startswith("P2b avec"), r["verdict"]
variant = r["verdict"].split()[-1]
def budget(hours, tps):
    return int(hours * 3600 * tps) // 20_480 * 20_480
creux, dense = budget(1.5, r[variant]["tokens_par_s"]), budget(2.5, r["p2a-dense"]["tokens_par_s"])
print(variant.removeprefix("p2a-creux"), creux, creux // 20_480 // 3, dense, dense // 4_096 // 5)
EOF
)
[ -n "$DENSE_EVAL" ] || { echo "P2a sans verdict utilisable : P2b non lancé"; exit 1; }
COMMON="--data_path ../dataset/code/suite/code_suite.jsonl --tokenizer_path ../dataset/code/tokenizer_fr65_16k_code
  --from_weight fusion_s1_meilleur --from_dir ../out/evolution --save_dir $OUT/p2b --hidden_size 1024
  --num_hidden_layers 18 --max_seq_len 2048 --optimizer muon --muon_lr 0.003 --learning_rate 2e-4 --warmup_ratio 0.02
  --weight_decay 0.1 --packing 1 --use_compile 1 --save_resume 0 --seed 65 --num_workers 0 --epochs 1
  --use_mlflow --mlflow_experiment minimind-pretrain"
run() {  # nom, minutes de carte prévues, options propres à la passe
  local name=$1 need=$2 log=$OUT/$1.log
  shift 2
  grep -qs "mémoire max de la carte" $log && { echo "$name déjà faite : pas refaite"; return; }
  if [ $(( $(date +%s) + need * 60 )) -gt $END ]; then echo "SAUTÉE $name : moins de $need min avant $FIN"; return; fi
  local used
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  [ "$used" -lt 1500 ] || { echo "SAUTÉE $name : carte occupée ($used Mio)"; return; }
  echo "$(date +%T) $name ($(grep MemAvailable /proc/meminfo | tr -s ' '))"
  systemd-run --user --scope --quiet -p MemoryMax=30G -p MemorySwapMax=0 /usr/bin/time -v $PY -u train_pretrain.py $COMMON --save_weight $name --run_name etude65-$name "$@" 2>&1 \
    | while IFS= read -r line; do printf '%s %s\n' "$(date +%s.%N)" "$line"; done > $log
}
echo "creux à $EXPERTS experts : $CREUX_TOKENS tokens ; dense : $DENSE_TOKENS tokens"
run p2b-creux 115 --batch_size 10 --accumulation_steps 1 --experts $EXPERTS --recompute 18 --loss_chunk 4096 \
  --max_tokens $CREUX_TOKENS --eval_interval $CREUX_EVAL --log_interval 50 --save_interval 1000000 --max_hours 2.0
run p2b-dense 170 --batch_size 2 --accumulation_steps 5 --max_tokens $DENSE_TOKENS --eval_interval $DENSE_EVAL \
  --log_interval 250 --save_interval 1000000 --max_hours 3.2
$PY $ROOT/docs/etudes/scripts/65/bilan_p2b.py $OUT $ROOT/out/evals/etude65_p2b.json
