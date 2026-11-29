# 34 — DeepCrossAttention : des connexions résiduelles apprises

**Question.** Remplacer la somme résiduelle par des mélanges appris des sorties des blocs précédents
(DeepCrossAttention, Heddes et al., ICML 2025, arXiv 2502.06785) améliore-t-il notre modèle à temps égal ?

**Principe.** Dans un Transformer, chaque bloc reçoit la somme des sorties de tous les blocs précédents. Avec
DeepCrossAttention, chaque bloc reçoit trois mélanges appris de ces sorties, un pour les requêtes, un pour les clés
et un pour les valeurs de son attention. Un mélange (GRN-v3) pondère chaque sortie par un poids par dimension, plus un
terme qui dépend du contenu. Pour limiter le coût, la pile mélangée ne garde que l'entrée, la somme des sorties
intermédiaires et les `k` dernières sorties (`--dca_k`, ici 2). À l'initialisation, le réseau est identique au réseau
résiduel (test `tests/test_modele.py`).

**Protocole.** Test de mécanisme : 71M (8 blocs × 768), 50M tokens, recette de référence, même graine, fp16, deux
cartes T4 de Kaggle en parallèle (une par variante). Bruit : 0,012 de loss. Plus bas = mieux.

## Résultats

| Variante | Paramètres | Durée | Loss | Loss FR | Loss EN | Tokens fréquents / moyens / rares |
|---|---|---|---|---|---|---|
| Témoin (somme résiduelle) | 71,28M | 46,9 min | 3,461 | 3,296 | 3,762 | 2,343 / 4,341 / 5,534 |
| DeepCrossAttention, `k` = 2 | 71,38M | 57,1 min | 3,460 | 3,295 | 3,761 | 2,342 / 4,340 / 5,532 |

Écart : −0,001 de loss, douze fois sous le bruit, pour 22 % de temps en plus.

## Conclusion

**Négatif à cette échelle** : aucun gain mesurable à tokens égaux, et une perte nette à temps égal. La lignée 250M
garde ses connexions résiduelles ; le seuil fixé avant l'essai (−0,02 à temps égal) n'est pas approché.

**Limites.** Une graine, une valeur de `k`, 8 blocs seulement (la méthode vise la profondeur : à 18 blocs l'effet
peut différer, non testé), 50M tokens, cartes T4 en fp16.

**Reproduire.** `MINIMIND_KAGGLE_RUNS='[["dca-temoin", "…"], ["dca-k2", "… --dca_k 2"]]' scripts/kaggle.sh lancer
paralleles dca` (recette de `calendrier_wsd.yaml`, variante cosinus, `--dtype float16`).
