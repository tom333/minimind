#!/bin/bash
# Étude 65, P2a (accord du 9 décembre : « go, on teste comme ça et on avise à la fin ») : débit du creux à 20 et 10
# experts par bloc et du dense en conditions de session, 40 mises à jour chacun sur les vraies données. Règles :
# choix.txt. Porte : carte libre (moins de 1 500 Mio pris) et fin prévue avant $FIN, sinon la passe est sautée. Une
# passe dont le journal porte une val_loss n'est pas refaite. Journaux horodatés : out/etude65/<passe>.log. Chaque run
# est confiné à 30 Go de mémoire centrale, sans échange (cgroup) : s'il déborde, lui seul est tué.
#     FIN=1700 bash docs/etudes/scripts/65/lancer_p2a.sh
ROOT=/data/projets/perso/minimind
OUT=$ROOT/out/etude65
PY=$ROOT/.venv/bin/python
FIN=${FIN:?FIN obligatoire : heure où la carte doit être rendue, hhmm}
END=$(date -d "${FIN:0:2}:${FIN:2:2}" +%s) || exit 1
cd $ROOT/trainer || exit 1
export TORCHINDUCTOR_COMPILE_THREADS=1  # compilation dans le processus : pas de pool de processus dans le plafond de 30 Go
mkdir -p $OUT/p2a
COMMON="--data_path ../dataset/code/suite/code_suite.jsonl --tokenizer_path ../dataset/code/tokenizer_fr65_16k_code
  --from_weight fusion_s1_meilleur --from_dir ../out/evolution --save_dir $OUT/p2a --hidden_size 1024
  --num_hidden_layers 18 --max_seq_len 2048 --optimizer muon --muon_lr 0.003 --learning_rate 2e-4 --warmup_ratio 0.02
  --weight_decay 0.1 --packing 1 --use_compile 1 --max_tokens 819200 --eval_interval 1000000 --save_resume 0
  --seed 65 --num_workers 0 --epochs 1 --use_mlflow --mlflow_experiment minimind-bench-debit"
run() {  # nom, minutes de carte prévues, options propres à la passe
  local name=$1 need=$2 log=$OUT/$1.log
  shift 2
  grep -qs "val_loss" $log && { echo "$name déjà faite : pas refaite"; return; }
  if [ $(( $(date +%s) + need * 60 )) -gt $END ]; then echo "SAUTÉE $name : moins de $need min avant $FIN"; return; fi
  local used
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  [ "$used" -lt 1500 ] || { echo "SAUTÉE $name : carte occupée ($used Mio)"; return; }
  echo "$(date +%T) $name ($(grep MemAvailable /proc/meminfo | tr -s ' '))"
  systemd-run --user --scope --quiet -p MemoryMax=30G -p MemorySwapMax=0 /usr/bin/time -v $PY -u train_pretrain.py $COMMON --save_weight $name --run_name etude65-$name "$@" 2>&1 \
    | while IFS= read -r line; do printf '%s %s\n' "$(date +%s.%N)" "$line"; done > $log
}
run p2a-creux20 10 --batch_size 10 --accumulation_steps 1 --log_interval 10 --experts 20 --recompute 18 --loss_chunk 4096
run p2a-creux10 9 --batch_size 10 --accumulation_steps 1 --log_interval 10 --experts 10 --recompute 18 --loss_chunk 4096
run p2a-dense 6 --batch_size 2 --accumulation_steps 5 --log_interval 50
$PY $ROOT/docs/etudes/scripts/65/bilan_p2a.py $OUT $ROOT/out/evals/etude65_p2a.json
