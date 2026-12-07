# 61 — Fusion jugée sur les bogues : ce que les acquis savent corriger

**Question.** La fiche 59 a fusionné les acquis de 8 lignées en les jugeant sur un mélange de tâches séparées ; le
gain venait presque tout des deux lignées « corriger ». Deux décisions du 7 décembre en découlent : le meilleur modèle
devient le point de départ des études suivantes, au lieu de repartir chaque fois de l'expert (« Oui et oui ») ; la
fusion suivante est jugée sur une tâche composée, corriger un bogue dans un fichier complet, où des acquis différents
peuvent se compléter. La recherche des coefficients passe à CMA-ES, notée sur la perte des jetons où se joue la
correction (« A et oui pour les 2 »). Avant de la lancer : sur cette tâche, reste-t-il quelque chose à combiner ?

**Protocole** (écrit avant tout calcul sur la carte : `docs/etudes/scripts/61/choix.txt`, 7 décembre 20:52:23, ajout
daté 21:42:18).
- *Tâches* : la niche « bogues » (`dataset/code/voir/taches_bogues.jsonl`, 827 tâches : un fichier de vrai code où une
  fonction porte un bogue d'une ligne, puis « # Fixed version » et le début de la fonction juste), moins les 129 dont la
  fonction a été vue par les niches : 698 tâches. 219 sont de marche 2 : le modèle écrit aussi le nom de la fonction.
  241 énoncés dépassent 1 792 tokens et sont lus avec le génome RoPE de la fiche 60 (règle de
  `lecture_longue.py` : V1 oui et pas de recul sur V4 ; V4 manquait ce soir-là, passe échouée ; mesuré le 8 au matin,
  6 gagnées et 7 perdues, p = 1 : le choix tient).
- *Jetons de décision* : premier jeton où la réponse juste et la réponse boguée (celle qui recopie le bogue du fichier)
  diffèrent, jusqu'à leur fin commune ; en marche 2, aussi les jetons du nom. Lecture forcée de la réponse juste, sans
  écriture. *Décisions toutes justes* : le jeton le plus probable est le bon à chacun de ces jetons. *Marge* :
  log p(correction) − log p(bogue) au premier jeton de décision ; 0 = indifférent entre corriger et recopier.
- *Modèles* (12) : l'expert (l'ancêtre des lignées), chaque lignée seule (écrire 0 et 4, compléter 1 et 5, corriger 2
  et 6, prédire 3 et 7), la moyenne et la somme des acquis, la fusion de la fiche 59.
- *Complémentarité* : part des tâches où le point de départ n'a pas toutes ses décisions justes et où un autre modèle
  (la somme exceptée, repère cassé) les a toutes. GO pour la recherche si elle atteint 5 % ; en dessous, même en en
  captant une part comme à la fiche 59, le gain resterait sous ce que le banc peut détecter. Le point de départ dépend
  de la règle d'adoption de la fusion (étape 1 de la fiche 59) : la part est lue pour les deux.

## 1. Diagnostic (698 tâches, 12 min de carte)

| Modèle | Décisions toutes justes | Marge (nats) | Préfère la correction | Face à l'expert (décisions justes) |
|---|---|---|---|---|
| Expert (ancêtre) | 10,5 % | −2,17 | 15,9 % | — |
| Écrire (lignées 0 et 4) | 9,3 % et 9,7 % | −2,22 et −2,41 | 13,9 % et 13,5 % | 9 contre 17 (p = 0,17) ; 14 contre 19 (p = 0,49) |
| Compléter (1 et 5) | 10,3 % et 9,3 % | −2,63 et −2,68 | 15,2 % et 14,3 % | 16 contre 17 (p = 1) ; 15 contre 23 (p = 0,26) |
| Corriger (2 et 6) | 28,9 % et 28,8 % | −0,91 et −0,87 | 42,3 % et 41,5 % | 141 contre 12 ; 136 contre 8 (p < 0,001) |
| Prédire (3 et 7) | 9,0 % et 10,3 % | −2,49 et −2,36 | 13,2 % et 14,5 % | 6 contre 16 (p = 0,052) ; 10 contre 11 (p = 1) |
| Moyenne des acquis | 12,5 % | −2,21 | 17,8 % | 24 contre 10 (p = 0,024) |
| Somme des acquis | 0 % | +0,01 | 46,7 % | 0 contre 73 (modèle cassé : 13,7 nats par token de réponse, contre 0,15) |
| **Fusion de la fiche 59** | **33,1 %** | **−0,25** | **49,1 %** | **173 contre 15** (p < 0,001) |

Plus haut = mieux dans chaque colonne ; marge 0 = indifférent, négative = préfère recopier le bogue du fichier.

- L'expert recopie le bogue : il ne préfère la correction que sur 16 % des tâches. Seuls les acquis « corriger » le
  font changer d'avis ; écrire, compléter et prédire ne servent pas ici (aucun écart significatif à l'expert).
- *Lecture sans verdict* : la fusion dépasse chaque lignée « corriger » (42 gagnées, 13 perdues contre la lignée 2,
  p = 0,0001 ; 43 contre 13 face à la lignée 6), mais sa perte moyenne aux jetons de décision est un peu plus haute que
  celle de la lignée 6 (2,29 contre 2,21 nats ; plus bas = mieux). La perte moyenne et le jeton le plus probable ne
  classent pas ces deux modèles de la même façon : à garder en tête, la note prévue pour la recherche est cette perte.
- *Par marche* : en marche 1 (479 tâches), expert 14,6 %, corriger 39,7 % et 39,9 %, fusion 45,5 % ; en marche 2
  (219 tâches, nom de la fonction à écrire aussi), 1,4 %, 5,5 % et 4,6 %, 5,9 %.
- *Par longueur* : énoncés courts (457), expert 9,2 %, fusion 32,6 % ; longs (241, lus avec le génome), 12,9 % et
  34,0 %. La longueur ne coûte rien à la lecture forcée.
- *Fidélité* : deux moitiés de 349 tâches tirées au hasard classent les 12 modèles presque pareil (corrélation des
  rangs 0,98 pour la marge, 0,96 pour les décisions justes ; 1 = même classement).

## 2. Lecture après coup, sans verdict : un a priori sur le jeton, pas la lecture du contexte

Décisions toutes justes par paire de jetons, correction ← bogue (premier jeton qui diffère ; plus haut = mieux) :

| Correction ← bogue | Tâches | Expert | Corriger (lignée 2) | Fusion |
|---|---|---|---|---|
| `==` ← `!=` | 68 | 7,4 % | 70,6 % | 70,6 % |
| `!=` ← `==` | 20 | 10,0 % | 0 % | 0 % |
| `+` ← `-` | 85 | 20,0 % | 56,5 % | 56,5 % |
| `-` ← `+` | 61 | 19,7 % | 27,9 % | 26,2 % |
| `0` ← `1` | 80 | 11,2 % | 37,5 % | 48,8 % |
| `1` ← `0` | 72 | 6,9 % | 19,4 % | 30,6 % |
| `1` ← `2` | 69 | 5,8 % | 18,8 % | 27,5 % |
| `2` ← `1` | 17 | 5,9 % | 5,9 % | 5,9 % |
| `or` ← `and` | 21 | 4,8 % | 0 % | 0 % |

- Le gain des acquis « corriger », et donc de la fusion, se fait surtout dans une direction de chaque paire : écrire
  `==`, `+`, `0` ou `1`. Dans la direction inverse, ils ne font pas mieux que l'expert, parfois moins bien (`!=` à la
  place de `==` : 0 % contre 10 %). Une lecture du contexte réussirait les deux directions ; un a priori sur le jeton
  n'en réussit qu'une. C'est un raccourci appris (*shortcut learning*, Geirhos et al. 2020).
- Une part des 33,1 % de la fusion vient donc de cet a priori : elle dépend de la façon dont les bogues des tâches
  sont tirés, pas d'une capacité à lire le fichier.

## 3. Complémentarité et décision

| Point de départ | Tâches justes | Tâches qu'il rate et qu'un autre réussit | Décision |
|---|---|---|---|
| Fusion de la fiche 59 | 231 | 31 (4,4 %) : expert 15, lignées 2, 6 et 7 13 chacune, moyenne 12… | NO-GO (seuil 5 %) |
| Expert | 73 | 189 (27,1 %) : fusion 173, lignée 2 141, lignée 6 136… | GO |

Partant de la fusion, presque rien ne reste à combiner : ce que les autres modèles réussissent en plus est dispersé ;
15 de ces 31 tâches, l'expert lui-même les réussit (la fusion les a perdues). Partant de l'expert, la fusion de la
fiche 59 fait déjà l'essentiel de ce que la recherche pourrait trouver.

*Adoption* (règle 2 de `choix.txt` ; mesures de l'étape 1 de la fiche 59, échouées la nuit du 7 au 8 décembre,
refaites le 8 au matin) : A, banc « modules », « premier » à 11, fusion 8 contre 13 pour l'expert (2 gagnées,
7 perdues, p = 0,18) ; B, niche « données », un des 5, 5 contre 5 (2 et 2, p = 1). Aucun recul significatif : **la
fusion de la fiche 59 devient le point de départ**, l'expert reste le repère. Les lectures d'écriture penchent
pourtant toutes contre elle (fiche 59, section 5).

**Décision : NO-GO.** Depuis la fusion, la complémentarité est de 4,4 %, sous le seuil de 5 % : pas de recherche
CMA-ES ; l'étude s'arrête au diagnostic, comme prévu par la règle.

## Conclusion

- **Les acquis des lignées de la fiche 50 sont épuisés pour la correction de bogues** : la fusion de la fiche 59 en
  fait déjà l'essentiel (33,1 % de décisions toutes justes contre 10,5 % pour l'expert) ; ce que les autres modèles
  réussissent en plus tient en 4,4 % des tâches, dispersés.
- **Une part de ce gain est un raccourci** : un a priori sur le jeton (`==` plutôt que `!=`, `+` plutôt que `-`), qui
  réussit une direction de chaque paire et rate l'autre. Une mesure qui compte les deux directions le neutraliserait
  (proposée à l'utilisateur, pas encore décidée).
- **Trouver le coupable reste hors de portée** : en marche 2, où il faut nommer la fonction boguée, 5,9 % au mieux.
- Pour aller plus loin, il faut de nouveaux acquis, pas une nouvelle combinaison des anciens.

**Limites.** Lecture forcée, pas écriture : des décisions justes ne garantissent pas une fonction juste écrite (fiche
60 : 2 % en écriture gloutonne sur les énoncés longs du banc) ; une seule fusion comme point de départ ; seuil de 5 %
fixé par un ordre de grandeur, pas par une mesure de la puissance du banc ; tâches de la niche, dont les bogues sont
tirés par les mêmes substitutions que celles des lignées « corriger ».

**Coût.** 12 min de carte pour le diagnostic ; les mesures d'adoption sont comptées à la fiche 59 (section 5).

**Reproduire.** Depuis la racine : `bash docs/etudes/scripts/61/lancer.sh` (adoption puis diagnostic ; RTX 3060) ;
lecture des paires : `python docs/etudes/scripts/61/raccourcis.py`. Règles : `docs/etudes/scripts/61/choix.txt`.
Sorties : `out/evolution/diagnostic_bogues.json`, `out/evals/adoption_61.json` ; MLflow : expérience
`minimind-evolution`, runs `diagnostic_bogues`, `raccourcis_61`, `adoption_61`.
