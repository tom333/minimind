# 62 — La carte : ce que le modèle fait seul, ce que la recherche trouve en plus

**Question.** La fiche 61 a clos la recombinaison des acquis des lignées (NO-GO). L'utilisateur : « encore une fois
j'ai un doute sur la méthode, on avance à l'aveugle, on fait des minis modifications pour des minis gains ». Au lieu
d'une étude de plus choisie d'après la précédente, une carte : sur les vrais cas, que fait le modèle seul, et combien la
recherche (des tirages notés par les tests) trouve-t-elle en plus ? C'est le carburant d'une boucle où le modèle
apprend de ce que la recherche trouve : en un tour, une telle boucle ne porte pas le modèle seul au-delà. Accord :
« go pour la carte, et la percée est sur le modèle, pas ce qui l'entoure. le livrable final est le modèle ».

**Protocole** (écrit avant toute mesure : `docs/etudes/scripts/62/choix.txt`, 8 décembre 13:59:54).
- *Modèle* : la fusion de la fiche 59, point de départ adopté (fiche 61). Énoncés de 1 792 tokens au plus.
- *Cas* : **bogues**, 60 paires de marches du banc (même fonction, même fichier bogué ; marche 1 : la coupable est
  désignée, l'énoncé finit par sa signature ; marche 2 : l'énoncé finit par « def », la coupable est à trouver à partir
  du test qui échoue, qui appelle une autre fonction) ; **modules**, les 100 premiers problèmes du banc « une fonction
  dans un vrai module » ; **données**, les 100 premières tâches de la niche « analyse de données ».
- *Écriture* : la réponse gloutonne (le modèle seul) et 100 tirages par tâche (température 0,8), tous notés sur les
  tests cachés. pass@k sans biais (Chen et al. 2021). *Frontière* : tâches que la réponse gloutonne rate et qu'un tirage
  au moins réussit, ce qu'une boucle peut apprendre. *Réserve* : tâches réussies par l'un des 101 candidats, rapportées
  à celles de la réponse gloutonne.
- *Règle fixée d'avance*, par cas : GO (carburant) si la réserve atteint ×3 (plancher : 1 % des tâches) et la
  frontière 10 % des tâches ; un gain ×3 du modèle seul demande au moins ×3 de réserve.

## 1. La carte

Tâches réussies, en % (plus haut = mieux) :

| Cas | Glouton (modèle seul) | pass@1 | pass@10 | pass@100 | Un des 101 candidats | Réserve | Frontière | Règle |
|---|---|---|---|---|---|---|---|---|
| Bogues, deux marches (120 tâches) | 14,2 | 9,3 | 25,1 | 35,8 | 35,8 | ×2,5 | 21,7 | **NO-GO** |
| — marche 1, coupable désignée (60) | 25,0 | 17,0 | 44,9 | 58,3 | 58,3 | ×2,3 | 33,3 | — |
| — marche 2, coupable à trouver (60) | 3,3 | 1,5 | 5,3 | 13,3 | 13,3 | ×4,0 | 10,0 | — |
| Une fonction dans un vrai module (100) | 4 | 3,1 | 9,3 | 15,0 | 15 | ×3,75 | 11 | **GO** |
| Analyse de données (100) | 0 | 0,2 | 2,2 | 12,0 | 12 | de 0 à 12 | 12 | **GO** |

- **Le modèle seul est faible sur tous les vrais cas** : 14 % des bogues courts, 4 % des fonctions de module, aucune
  tâche de données.
- **La recherche trouve 2,5 à 12 fois plus, à un niveau absolu modeste** : 36 %, 15 % et 12 % avec 100 tirages.
- *Lecture sans verdict* : les courbes montent encore à 100 tirages, surtout pour les données (de 2,2 % à 12 % entre 10
  et 100 tirages, ×5,5 ; modules ×1,6 ; bogues ×1,4). Mille tirages n'ont pas été mesurés.
- *Frontière* : pour les bogues, 12 des 26 tâches ont au moins 10 tirages justes (faciles à apprendre) ; pour les
  données, aucune des 12 (1 à 9 tirages justes chacune).

## 2. Bogues : le modèle sait corriger, pas trouver

Sur les mêmes 60 bogues, désigner la coupable change tout : réponse gloutonne juste 25 % en marche 1 contre 3 % en
marche 2 (14 paires gagnées, 1 perdue, p = 0,001) ; un candidat juste au moins 58 % contre 13 % (27 contre 0,
p = 1,5·10⁻⁸).

Localisation en marche 2 (fonction que le candidat se met à écrire) :

| | Réponse gloutonne | Tirages |
|---|---|---|
| Nomme la coupable | 5 sur 60 (8 %) | 5,8 % |
| Nomme la fonction appelée par le test qui échoue (le symptôme) | 22 sur 60 (37 %) | 23,5 % |

- Le modèle réécrit la fonction nommée dans le rapport d'échec, quatre fois plus souvent que la coupable : il ne suit
  pas les appels jusqu'à la cause.
- Quand un tirage nomme la coupable, il la corrige dans 25,1 % des cas, autant que les tirages de la marche 1 (17,1 %).
  Corriger, il sait ; trouver où, non. 100 tirages trouvent la coupable pour un tiers des bogues (pass@100 33,3 %).

## Conclusion

- **La carte situe le modèle seul** (14 %, 4 %, 0 %) et ce que la recherche simple peut lui apprendre en un tour
  (36 %, 15 %, 12 %) : selon la règle fixée d'avance, pas assez pour les bogues (×2,5), juste assez pour les modules et
  les données.
- **Le plus gros écart mesuré n'est pas la correction, c'est la localisation** : ×8 sur la réponse gloutonne entre
  trouver la coupable et la recevoir, sur les mêmes bogues. Un modèle qui saurait remonter du symptôme à la cause
  passerait de 3 % à près de 25 % en marche 2, sans rien savoir de plus sur la correction.

**Limites.** Un seul modèle (la fusion ; l'expert n'est pas mesuré) ; énoncés courts seulement ; 100 tirages au plus ;
60 paires, 100 problèmes, 100 tâches (les 60 premières paires dans l'ordre du banc) ; la localisation est lue au nom
de la fonction écrite.

**Coût.** 58 min d'écriture sur la carte (12 120 écritures de bogues en 25 min, 10 100 de modules en 21 min, 10 100 de
données en 12,4 min) ; 2 h 12 en tout, la notation dans le bac à sable se faisant carte rendue.

**Reproduire.** Depuis la racine : `FIN=1700 MODELES=fusion bash docs/etudes/scripts/62/lancer.sh` (RTX 3060), puis
`python docs/etudes/scripts/62/carte.py fusion`. Règles : `docs/etudes/scripts/62/choix.txt`. Sorties :
`out/evals/carte_bogues_fusion.jsonl`, `carte_modules_fusion.jsonl`, `etalonnage_donnees_carte_fusion.json`,
`carte_62.json` ; MLflow : expérience `minimind-evolution`, runs `carte_bogues_fusion`, `carte_modules_fusion`,
`etalonnage_donnees_carte_fusion`, `carte_62`.
