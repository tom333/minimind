# 33 — Raisonnement : des problèmes générés par programme, la profondeur, la boucle

**Question.** Un petit modèle partant de zéro, sans enseignant ni parent, peut-il apprendre à enchaîner plusieurs
étapes de calcul ? Et la profondeur, ou des blocs parcourus plusieurs fois (boucle), l'y aident-ils, y compris sur
des chaînes plus longues que celles vues à l'entraînement ?

**Principe.**
- *Données* (`corpus/raisonnement.py`) : problèmes générés par programme, en français et en anglais, avec leur
  solution détaillée. Des quantités liées entre elles (« Tom a 3 billes de plus que Léa »), énoncées dans le désordre
  avec une phrase inutile ; la solution calcule les seules quantités nécessaires, une par ligne. 1 à 6 étapes à
  l'entraînement. Inspiré du jeu iGSM (Physics of Language Models 2.1, Ye et al. 2024).
- *Banc* (`trainer/eval_raisonnement.py`) : problèmes de 1 à 8 étapes avec des prénoms jamais vus à l'entraînement ;
  7 et 8 étapes n'existent pas dans les données. Le modèle reçoit l'énoncé suivi de « Solution : » et écrit la suite
  (décodage glouton) ; seule la réponse finale est notée. 50 problèmes par case (±7 points).
- *Boucle* : les blocs 2 à 5 du 71M sont parcourus 1 à 3 fois (tirage à chaque pas d'entraînement), pour pouvoir en
  donner plus à l'usage, sans entraîner plus longtemps (Saunshi et al. 2025 ; Geiping et al. 2025).

**Protocole.** 71M (ou mêmes poids), 200M tokens, recette de la fiche 30. Corpus fr65 + 15 % de problèmes (180M
tokens, 1,33 million de problèmes). Témoin : le même 71M sur le corpus seul (étude `regime`). Bruit de loss : 0,012.

## Résultats

| Modèle (200M tokens) | Durée | Loss texte | Bits/octet hors Wikipédia | Banc, 1-6 étapes | Banc, 7-8 étapes |
|---|---|---|---|---|---|
| Témoin, sans problèmes | 96 min (bf16) | 3,120 | 1,205 | 0 % | 0 % |
| Avec problèmes, 8 blocs × 768 | 82 min | 3,157 | 1,216 | **14,7 %** | 2,0 % |
| Avec problèmes, 16 blocs × 544 (mêmes poids, Colab) | ~3 h 50 (T4) | 3,156 | 1,216 | 5,7 % | 1,0 % |
| Avec problèmes, boucle avec portes, 1 à 6 passages | 118 min | 3,151 | 1,214 | 10,7 % | 1,0 % |

Détail du modèle à 8 blocs (bonnes réponses, %) :

| Étapes | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Français | 40 | 28 | 14 | 0 | 4 | 4 | 2 | 4 |
| Anglais | 38 | 20 | 20 | 4 | 0 | 4 | 0 | 2 |

Reprise de notre 71M de 8 h (1 Md de tokens, sans problèmes) sur le même corpus avec 15 % de problèmes, recette de
reprise (fiche 30). Coût cumulé : 8 h + la session.

| Modèle | Session | Problèmes vus | Banc 1-6 | Banc 7-8 | Bits/octet hors Wikipédia | Loss texte |
|---|---|---|---|---|---|---|
| 71M de 8 h, départ | — | 0 | 0 % | 0 % | 1,150 | 2,967 |
| Repris 50M tokens, sans problèmes (fiche 30) | 26 min | 0 | 0 % | 0 % | 1,140 | 2,941 |
| **Repris 50M tokens, avec problèmes** | 24 min | 7,5M tokens | **25,7 %** (78 % à 1 étape en français) | 0,5 % | 1,146 | 2,962 |
| Repris 200M tokens, avec problèmes | 89 min | 30M tokens | 22,8 % | 2,5 % | **1,123** | **2,894** |
| Repère : 71M de zéro, 200M tokens avec problèmes | 82 min | 30M tokens | 14,7 % | 2,0 % | 1,216 | 3,157 |

Ce que le modèle écrit, problème de 3 étapes réussi : « Honoré : 2 × 17 = 34. Isidore : 34 + 7 = 41. Bastien :
41 − 3 = 38. Réponse : 38 ». Erreur typique : la bonne forme, le bon calcul, mais la relation d'une autre personne
(« Gideon : 2 × 6 » au lieu de « 6 − 3 »).

La boucle donne exactement les mêmes réponses de 1 à 6 passages : entre 1 et 6 passages, les prédictions changent de
moins de 0,0005. Les portes des passages 2 et 3 ont appris à se fermer.

Wikipédia (jeu de test) passe de 0,770 à 0,670-0,685 bit par octet pour les trois modèles avec problèmes, sans
rapport avec les problèmes : signe d'une sensibilité de ce petit jeu à l'échantillon de Wikipédia lu (recouvrement
possible avec l'entraînement, à vérifier) ; il est écarté de la colonne « hors Wikipédia ».

## Conclusion (provisoire)

- **Le raisonnement s'apprend, mais peu, avec 30M tokens de problèmes** : de 0 à 40 % sur les problèmes d'une étape,
  15 % en moyenne de 1 à 6 étapes, presque rien au-delà. Le modèle a appris le format et en partie la procédure ; il
  se trompe surtout en allant chercher la mauvaise relation.
- **Coût en langue : +0,9 % de bits par octet** (15 % de texte naturel en moins), comme prévu.
- **La langue d'abord, le raisonnement ensuite** : repris depuis notre modèle de 8 h, le 71M atteint 25,7 % avec quatre
  fois moins de problèmes que le 71M de zéro (14,7 %). Quatre fois plus de problèmes n'ajoutent rien (22,8 %) : à 71M,
  le plafond est vers 25 % et les chaînes de plus de 3 étapes restent rares, celles de 7-8 étapes à 0-4 %.
- **Une session de reprise améliore aussi la langue** : 200M tokens repris (89 min) donnent le meilleur 71M mesuré
  (1,123 bit par octet hors Wikipédia, contre 1,150 au départ), en plus du raisonnement.
- **La profondeur à poids égaux n'aide pas ici** (5,7 % contre 14,7 %), au contraire de Physics of LM 2.1 : une
  graine, d'autres réglages (largeur 544, même taux), et une machine différente.
- **Une boucle avec portes et un nombre de passages tiré au hasard ne sert à rien** : le modèle apprend à éteindre
  les passages en plus. **Sans portes non plus** (`--loop_gated 0`) : 2,8 à 4,8 % selon le nombre de passages,
  sans gain au-delà des passages entraînés. À 71M, la boucle n'aide pas le raisonnement.

**Sonde de capacité (Kaggle, 2 T4).** Le 71M « avec problèmes » repris 4 h sur des problèmes seuls (350M tokens,
douze fois plus) tombe à 5,3 % de 1 à 6 étapes (contre 14,7 % au départ) et oublie la langue (loss 16,4 sur le texte).
Sa loss d'entraînement ne baisse plus (0,55 → 0,53) : l'essentiel des tokens d'un énoncé (prénoms, nombres) est
imprévisible. Il écrit des prénoms de l'entraînement à la place de ceux du test (« Hugo : 2 × 17 = 34 » pour un
problème où Hugo n'existe pas) : avec 40 prénoms par langue et rien d'autre à lire, il a appris la liste au lieu de
recopier l'énoncé. Sonde non concluante sur la question données contre taille ; défaut du générateur à corriger
(prénoms en nombre illimité).

**Boucle sans portes** (71M, 200M tokens, mêmes données, loss 3,160) : bonnes réponses de 1 à 6 étapes selon le
nombre de passages à l'usage, 1 : 2,8 % ; 2 : 4,8 % ; 3 (entraîné) : 4,2 % ; 4 : 3,5 % ; 6 : 3,3 % (±2 points).

**Limites.** Une graine par essai ; 50 problèmes par case ; un seul type de problème (chaînes de quantités), noté sur
la réponse finale ; problèmes de test de mêmes tournures que l'entraînement.

**Reproduire.** `python -m corpus.raisonnement` (`--alone --seed sonde` pour la sonde) ; études `raisonnement_71m.yaml`,
`raisonnement_71m_boucle.yaml`, `raisonnement_71m_boucle_sans_porte.yaml`, `reprise_raisonnement_71m_b.yaml` ;
`trainer/eval_raisonnement.py` (`--passes` pour la boucle).
