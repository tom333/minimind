# 39 — Un expert qui exécute les programmes de tête

**Question.** Un expert de raisonnement sans enseignant : copié de notre 250M et entraîné sur des programmes Python
générés, suivis de leur exécution ligne à ligne, apprend-il à simuler un programme ? Et la simulation tient-elle sur
des programmes plus longs que tous ceux de l'entraînement ?

**Principe.** `corpus/execution.py` génère de petits programmes au hasard (calcul, conditions, boucles bornées, listes,
chaînes) et les exécute réellement (`sys.settrace`) : chaque exemple donne le programme, l'appel, la trace (ligne
exécutée et variables changées) et la valeur rendue. Les traces sont justes par construction, en nombre illimité ;
seuls nos programmes générés sont exécutés. Le banc (`trainer/eval_execution.py`) donne le programme et l'appel ; le
modèle écrit la trace, et seule la valeur rendue est notée.

**Protocole.** Départ : le 250M généraliste (6 h 26) au vocabulaire étendu (fiche 37). 311 000 programmes (60M tokens,
2 à 6 instructions, 40 étapes au plus, 8 en médiane) et 20M tokens de code ordinaire (mélange de la fiche 38).
Fenêtre de 2 048 tokens, recette de reprise, deux T4 de Kaggle en fp16 : 4,2 h, 77M tokens lus (arrêt à 97 % du
calendrier). Banc : 3 000 programmes tenus à part (graine distincte), jusqu'à 9 instructions et 80 étapes ; 60 par
case (±6 points). Plus haut = mieux.

## Résultats

Bonnes réponses (valeur rendue exacte, %) selon le nombre d'étapes de la trace :

| Mode | 1-5 | 6-10 | 11-20 | 21-40 | 41-80 (jamais vu) |
|---|---|---|---|---|---|
| Un essai (glouton) | 92 | 92 | 82 | 87 | **70** |
| Vote sur 8 essais tirés | 97 | 93 | 77 | 85 | 77 |
| Au moins un juste sur 8 | 100 | 98 | 92 | 92 | 83 |

Loss de validation (traces) : 0,502 après 10M tokens, 0,438 à la fin.

Exemple de trace écrite par le modèle (programme de test, valeur juste) :

```
def process(best):
    if best > 1:
        res = best - 3
        acc = res % 5
    best += min(best, 1)
    for i in range(4):
        acc = i // 3
    y = abs(best - acc)
    return y

# exécution de process(6)
# ligne 3 : res = 3
# ligne 4 : acc = 3
# ligne 5 : best = 7
# ligne 6 : i = 0
# ligne 7 : acc = 0
# ligne 6 : i = 1
# ligne 6 : i = 2
# ligne 6 : i = 3
# ligne 7 : acc = 1
# ligne 8 : y = 6
# retour : 6
```

## Conclusion

- **Le modèle simule des programmes de 41 à 80 étapes avec 70 % de réussite**, sans en avoir jamais vu de plus de 40 :
  il a appris la procédure, qui se prolonge au-delà de l'entraînement. Sur les problèmes en mots de la fiche 33, le
  71M plafonnait à 25 % de 1 à 6 étapes et tombait à 0-4 % au-delà.
- **Des étapes écrites et justes, en grand nombre, suffisent** : aucun enseignant, aucun modèle de récompense.
- **Le vote sur 8 essais** gagne 5 à 7 points aux extrêmes, rien d'interprétable au milieu. **L'écart entre un essai et
  « au moins un juste sur 8 »** (5 à 13 points, surtout sur les traces longues) laisse une marge au renforcement
  (fiche à venir).

**Limites.** Une graine ; 60 programmes par case ; programmes du même générateur que l'entraînement (mêmes tournures,
pas de fonctions imbriquées, pas de récursion, entiers petits) ; la note ne porte que sur la valeur rendue.

**Reproduire.** `python -m corpus.execution --tokens 60000000 --code_share 0.25` ; session Kaggle (`scripts/kaggle.sh`,
`MINIMIND_KAGGLE_CORPUS=execution`, départ `base-250m-s2-etendu`) ; `cd trainer && python eval_execution.py
expert-exec=../out/experts/expert-exec_1024.pth@../out/experts/fiche_250m_code.json --count 60 --samples 8`.
