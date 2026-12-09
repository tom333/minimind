#!/usr/bin/env bash
# Étude 66 : tests du creux sur la carte, puis chronométrage levier par levier (debit.py, creux à 20 experts) :
#   18 modules bf16  levier 1 seul (noyau C), à comparer aux 5,96 s de la fiche 65
#   18 blocs bf16    + levier 3 (blocs entiers compilés)
#   18 blocs int8    + levier 2 (produits int8 des experts)
#   12 et 9          + levier 4 (6 puis 9 blocs sans recalcul ; pic de la carte relevé)
# Porte avant chaque étape : carte libre (moins de 1 500 Mio pris), sinon arrêt ; arrêt aussi si les tests échouent.
# Chaque étape est confinée à 30 Go de mémoire centrale, sans échange.
#     bash docs/etudes/scripts/66/lancer_leviers.sh
set -u
cd "$(dirname "$0")/../../../.." || exit 1
export TORCHINDUCTOR_COMPILE_THREADS=1
OUT=out/etude66
mkdir -p "$OUT"

run() {  # nom, commande...
  local name=$1 used
  shift
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  if [ -z "$used" ] || [ "$used" -ge 1500 ]; then echo "ARRÊT avant $name : carte occupée ou illisible ($used Mio)"; exit 1; fi
  echo "$(date +%H:%M:%S) début $name"
  systemd-run --user --scope --quiet -p MemoryMax=30G -p MemorySwapMax=0 "$@" > "$OUT/$name.log" 2>&1
  local rc=$?
  echo "$(date +%H:%M:%S) fin $name : code $rc"
  return $rc
}

run tests .venv/bin/python -m pytest -q tests/test_creux.py || { echo "ARRÊT : tests en échec, voir $OUT/tests.log"; exit 1; }
for cfg in "18 modules bf16" "18 blocs bf16" "18 blocs int8" "12 blocs int8" "9 blocs int8"; do
  read -r r c p <<< "$cfg"
  run "debit_e20_r${r}_${c}_${p}" .venv/bin/python docs/etudes/scripts/66/debit.py 20 "$r" "$c" "$p" \
    "out/evals/etude66_debit_e20_r${r}_${c}_${p}.json"
done
