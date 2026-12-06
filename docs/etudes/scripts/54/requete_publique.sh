#!/bin/bash
# Étude 54, dimensionnement : la requête retenue sur le banc maison (out/nuit/requete.txt, choisir_requete.py), mesurée
# sur MBPP+ et HumanEval+ à 10 tirages, format spread1 ; rien si aucune n'a obtenu son verdict. Lancé par nuit.sh
# depuis trainer/.
q=$(cat ../out/nuit/requete.txt) || exit 1
case "$q" in
  aucune) echo "aucune requête retenue sur le banc maison : rien à mesurer sur les bancs publics"; exit 0;;
  nom3|brouillon) ;;
  *) echo "requête inconnue : $q"; exit 1;;
esac
for bench in mbpp humaneval; do
  ../.venv/bin/python -u verifier.py $bench --k 10 --batch 96 --dtype bfloat16 --max_new 256 --workers 4 --passing_only \
    --retrieve 1 --spread --query $q --name verifier_${bench}_spread1_$q > ../out/evals/verifier_${bench}_spread1_$q.log 2>&1 || exit 1
done
../.venv/bin/python ../docs/etudes/scripts/54/comparer_rag.py spread1_$q mbpp humaneval || exit 1
../.venv/bin/python ../docs/etudes/scripts/54/deux_unions.py spread1_$q spread1 mbpp humaneval
