#!/bin/bash
# Étude 54 : la variante retenue sur le banc maison (out/nuit/variante.txt), mesurée sur MBPP+ et HumanEval+ ;
# rien si c'est rag2, déjà mesurée d'avance. Lancé par nuit.sh depuis trainer/.
v=$(cat ../out/nuit/variante.txt) || exit 1
case "$v" in
  rag2) echo "variante retenue rag2 : déjà mesurée sur les bancs publics"; exit 0;;
  rag1) extra="--retrieve 1";;
  spread1) extra="--retrieve 1 --spread";;
  *) echo "variante inconnue : $v"; exit 1;;
esac
for bench in mbpp humaneval; do
  ../.venv/bin/python -u verifier.py $bench --k 10 --batch 96 --dtype bfloat16 --max_new 256 --workers 4 --passing_only \
    $extra --name verifier_${bench}_$v > ../out/evals/verifier_${bench}_$v.log 2>&1 || exit 1
done
../.venv/bin/python ../docs/etudes/scripts/54/comparer_rag.py $v mbpp humaneval
