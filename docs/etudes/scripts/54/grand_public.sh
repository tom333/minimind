#!/bin/bash
# Étude 54, passage à l'échelle : la variante retenue sur le banc maison (out/nuit/variante.txt), 100 tirages par
# problème sur un banc public (argument : mbpp ou humaneval). Lancé par nuit.sh depuis trainer/.
v=$(cat ../out/nuit/variante.txt) || exit 1
case "$v" in
  rag2) extra="--retrieve 2";;
  spread1) extra="--retrieve 1 --spread";;
  *) echo "variante inconnue : $v"; exit 1;;
esac
../.venv/bin/python -u verifier.py $1 --k 100 --batch 96 --dtype bfloat16 --max_new 256 --workers 4 --passing_only \
  $extra --name verifier_$1_${v}_k100 > ../out/evals/verifier_$1_${v}_k100.log 2>&1
