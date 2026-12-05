# 49 — Faire évoluer une population de modèles

**Question.** Les entraînements par gradient sur du code lu plafonnent : l'expert code réussit 4,9 % de HumanEval+
(fiches 43 à 48). Idée tirée des algorithmes génétiques : une population de modèles qui vivent (écrivent des
fonctions notées par Python), apprennent de leurs réussites, meurent ou se reproduisent ; ce qu'un individu a
appris passe à ses enfants. Valider le principe sur le 250M avant de l'appliquer à un plus gros modèle. Deux
questions : la sélection ajoute-t-elle quelque chose à l'apprentissage seul (lignées témoins) ? Le gain se voit-il
sur les bancs publics ? Repères (plus haut = mieux) : expert de départ 4,9 % sur HumanEval+ et 11,3 % sur MBPP+,
SmolLM2-360M 9,8 % sur HumanEval+.

**Protocole** (`trainer/evolution.py`, RTX 3060, bfloat16).
- *Problèmes* : fonctions réelles du corpus de la fiche 48, avec au moins deux lignes de corps et quatre appels
  connus. L'énoncé donne la signature, la docstring d'origine quand elle existe (38 % des cas) et deux des quatre
  appels façon doctest. La note d'une écriture est la part des quatre appels qui rendent la valeur attendue (Python
  dans le bac à sable). Sur 13 367 problèmes : 1 024 tenus à part (note finale), 4 096 en réserve (jugement), et
  6 833 à vivre une fois écartés les homonymes et les copies des deux premiers lots.
- *Test du signal* (mode `signal`) : 32 mutants de l'expert (16 paires ± un bruit gaussien relatif de 3, 6 ou 10 %),
  notés en écriture gloutonne sur deux lots de 256 problèmes. Le classement des mutants se retrouve-t-il d'un lot à
  l'autre ?
- *Étalonnage du taux* : depuis l'expert, deux générations de vie et d'apprentissage, jugées sur 256 problèmes de
  la réserve.
- *Série* `population_s1` : 6 individus qui évoluent et 2 lignées témoins (même vie, même apprentissage, jamais de
  mort ni d'enfant). À chaque génération, chaque individu reçoit 192 problèmes à lui et en écrit 6 essais tirés
  (température 0,8, top-p 0,95, 128 tokens) ; il apprend de ses essais entièrement justes (AdamW neuf, loss sur le
  corps seulement) ; puis tous, et l'expert de départ, sont jugés en écriture gloutonne sur 512 problèmes de la
  réserve, tirés à chaque génération et communs à tous. Les 2 évolués les moins bien jugés meurent ; chacun est
  remplacé par l'enfant de deux survivants tirés au hasard : chaque tenseur vient de l'un des parents, plus un bruit
  gaussien de 1 % de sa norme. Le taux d'apprentissage est un gène : celui d'un parent, multiplié par 0,8 ou 1,25
  (de 1,25e-6 à 2e-5 au départ, 5e-6 pour les témoins).

## Résultats

### Le hasard seul ne donne pas de direction

Expert : 17,2 % (lot A) et 16,9 % (lot B).

| Bruit | Mutants au-dessus de l'expert (A / B) | Corrélation des classements entre A et B | Meilleur mutant de A, sur B |
|---|---|---|---|
| 3 % | 23 / 19 sur 32 | +0,28 | +0,9 point |
| 6 % | 18 / 21 | −0,14 | +0,5 |
| 10 % | 5 / 18 | +0,34 | +2,6 |

Au hasard, avec 32 mutants, la corrélation reste entre −0,35 et +0,35 dans 95 % des cas : aucune des trois n'en sort. Un mutant qui fait mieux sur
un lot ne fait pas mieux sur l'autre. D'où la vie avec apprentissage : le gradient fournit la direction, la
sélection trie.

### Le taux d'apprentissage

Expert : 18,6 % sur les 256 problèmes du jugement.

| Taux | Après une génération | Après deux |
|---|---|---|
| 5e-6 | 27,5 % | **30,9 %** |
| 1e-5 | 30,4 % | 29,5 % |
| 2e-5 | 26,5 % | 25,6 % |

Au-delà, le modèle s'effondre : à 3,2e-5, deux pas d'Adam sur trois essais suffisent pour qu'il n'écrive plus que
des lignes `print(...)` (0,8 % contre 23,4 % pour l'expert, sur un petit lot d'essai). Le premier pas d'Adam déplace
chaque poids de ±taux, d'un bloc. Centre retenu : 5e-6.

### La série : 15 générations en 237 min

Note moyenne sur les 512 problèmes du jugement de chaque génération (plus haut = mieux) :

| Génération | Évolués (moyenne, extrêmes) | Témoins | Expert | Évolués − témoins | Minutes |
|---|---|---|---|---|---|
| 0 | 24,4 (14,8 à 29,2) | 25,9 et 27,8 | 19,8 | −2,5 | 12 |
| 1 | 30,6 (27,8 à 32,6) | 28,7 et 30,8 | 20,3 | +0,8 | 25 |
| 2 | 29,5 (26,8 à 32,1) | 26,9 et 30,7 | 17,5 | +0,7 | 38 |
| 3 | 29,7 (27,6 à 31,6) | 27,1 et 29,3 | 20,5 | +1,5 | 51 |
| 4 | 31,3 (29,1 à 33,1) | 30,2 et 29,0 | 17,4 | +1,7 | 66 |
| 5 | 30,6 (28,9 à 32,6) | 30,5 et 28,6 | 18,4 | +1,1 | 82 |
| 6 | 32,4 (30,3 à 33,9) | 32,5 et 29,9 | 20,8 | +1,2 | 98 |
| 7 | 32,9 (32,0 à 34,6) | 31,9 et 32,5 | 18,7 | +0,7 | 113 |
| 8 | 33,7 (32,6 à 35,4) | 33,6 et 33,1 | 19,7 | +0,3 | 130 |
| 9 | 33,5 (31,8 à 34,6) | 29,0 et 31,3 | 18,3 | +3,4 | 146 |
| 10 | 33,3 (31,9 à 35,0) | 28,8 et 32,2 | 17,6 | +2,7 | 161 |
| 11 | 31,1 (29,2 à 32,2) | 28,0 et 32,2 | 18,4 | +0,9 | 178 |
| 12 | 35,3 (34,6 à 36,0) | 30,4 et 33,5 | 19,1 | +3,4 | 194 |
| 13 | 33,5 (32,1 à 34,6) | 30,4 et 32,4 | 19,8 | +2,1 | 211 |
| 14 | 36,3 (35,1 à 37,5) | 32,0 et 36,8 | 20,9 | +1,9 | 227 |

- Les évolués devancent les témoins à 14 générations sur 15, de +1,3 point en moyenne. L'individu parti au taux le
  plus fort (2e-5) est le pire de la génération 0 (14,8 %) et meurt aussitôt ; les taux finaux vont de 3,8e-6 à
  9,3e-6.
- Les essais entièrement justes passent de 4,5 % à environ 20 % dès la génération 8, puis plafonnent.
- La loss d'apprentissage tombe de 0,37–0,48 (génération 0) à moins de 0,02 dès la génération 6, témoins compris :
  le modèle écrit presque toujours la même chose, ses essais justes ne lui apprennent plus rien (effondrement de la
  diversité).
- Une génération passe de 12 à 16 min : les essais appris gardaient leurs lignes vides de fin, et les modèles ont
  appris à en écrire jusqu'à la limite.

### Sur les 1 024 problèmes tenus à part

| Modèle | Note (plus haut = mieux) |
|---|---|
| Expert de départ | 17,6 % |
| Témoins | 30,9 et 34,0 % |
| Évolués | 34,5 à 36,7 % (moyenne 35,7) |

La note double, et les six évolués dépassent les deux témoins (+3,2 points sur leur moyenne). Mais les deux témoins
diffèrent entre eux de 3,1 points : avec deux lignées témoins, l'apport de la sélection est plausible, pas établi.

### Sur les bancs publics

HumanEval+ (164 problèmes) et MBPP+ (362), écriture gloutonne, plus haut = mieux ; problèmes réussis entre
parenthèses (un problème = 0,6 point sur HumanEval+, 0,3 sur MBPP+).

| Modèle | Problèmes tenus à part | HumanEval+ | MBPP+ |
|---|---|---|---|
| Expert de départ | 17,6 % | **4,9 %** (8) | **11,3 %** (41) |
| Évolué 0 | 36,7 % | 2,4 % (4) | 4,7 % (17) |
| Évolué 1 | 36,2 % | 2,4 % (4) | 5,0 % (18) |
| Évolué 2 | 34,5 % | 1,2 % (2) | 5,0 % (18) |
| Évolué 3 | 35,0 % | 2,4 % (4) | 5,2 % (19) |
| Évolué 4 | 36,2 % | 2,4 % (4) | 5,0 % (18) |
| Évolué 5 | 35,5 % | 1,8 % (3) | 4,1 % (15) |
| Témoin 0 | 30,9 % | 0,6 % (1) | 1,1 % (4) |
| Témoin 1 | 34,0 % | 2,4 % (4) | 3,3 % (12) |

Les huit modèles entraînés régressent. En moyenne, HumanEval+ tombe à 2,1 % pour les évolués et 1,5 % pour les
témoins, MBPP+ à 4,8 % et 2,2 %. Les témoins, qui ont appris sans sélection, font pire que les évolués.

Ce qu'ils écrivent : une seule ligne `return …` sur 100 % des problèmes des deux bancs (164 sur 164, 362 sur 362),
sauf le témoin 0 sur HumanEval+ (160 sur 164), puis des lignes vides jusqu'à la limite. L'expert de départ écrit
une seule ligne sur 26 problèmes HumanEval+ et 87 MBPP+. Exemple, HumanEval/31 (« n est-il premier ? ») : l'expert
écrit un test de primalité avec une boucle, qui passe ; l'évolué 0 écrit `return n == 1`.

### Pourquoi : apprendre de ses seuls succès apprend à écrire court

Essais de l'expert de départ sur 96 problèmes du corpus, 6 essais tirés chacun (température 0,8) :

| Longueur du corps | 1 ligne | 2 | 3 | 4 | 5 | 6 et plus |
|---|---|---|---|---|---|---|
| Essais | 119 | 36 | 43 | 68 | 48 | 262 |
| Entièrement justes | 8 % | 3 % | 7 % | 4 % | 4 % | 2 % |

Sur ces problèmes, les essais d'une ligne réussissent quatre fois plus souvent que les longs. Une seule ligne
`return` fait 19 % des essais mais 41 % des essais justes (9 sur 22) : chaque génération apprend deux fois plus de
réponses d'une ligne qu'elle n'en écrit. En quinze générations, cette forme a envahi toutes les réponses. Elle
suffit à une part des problèmes du corpus, rarement à ceux de HumanEval+ et MBPP+, qui demandent de suivre un
énoncé.

### Écriture accélérée (cache réservé, écrit sur place)

Expert de départ, bfloat16, lots de 96, RTX 3060 (la série a tourné avec l'ancienne écriture) :

| | Ancienne écriture | Nouvelle | Gain |
|---|---|---|---|
| 512 énoncés, glouton | 22,8 s | 18,3 s | ×1,25 |
| 96 × 6 essais tirés | 26,2 s | 19,4 s | ×1,35 |

Une génération passerait d'environ 16 à 13 min. En float32, les deux écritures donnent les mêmes textes (tests).
En bfloat16, 446 textes gloutons sur 512 sont identiques : la nouvelle écriture regroupe les têtes qui partagent
leurs clés, ses produits de matrices n'ont pas la même forme ni donc les mêmes arrondis en demi-précision, et
quelques égalités entre tokens se départagent autrement.

## Conclusion

- **Le mécanisme marche sur ce qu'on note** : sur des problèmes du corpus jamais vus, la note double (17,6 → 35,7 %),
  et les six évolués devancent les deux témoins (+3,2 points). L'apport de la sélection est plausible, pas établi :
  les deux témoins diffèrent déjà entre eux de 3,1 points.
- **Échec sur l'objectif** : HumanEval+ 4,9 → 2,1 % et MBPP+ 11,3 → 4,8 % en moyenne pour les évolués. Les témoins
  font pire (1,5 % et 2,2 %) : l'apprentissage dégrade, et la sélection limite un peu la casse.
- **La cause est mesurée** : apprendre de ses seuls essais justes favorise les réponses courtes, qui réussissent
  plus souvent sur ces problèmes. Quinze générations suffisent pour que tous les modèles écrivent une seule ligne
  partout. S'y ajoutent l'effondrement de la diversité (loss sous 0,02 dès la génération 6) et les lignes vides de
  fin apprises.
- **Leçon** : la population optimise exactement ce que mesure le jugement. Avant tout levier d'efficacité, il faut
  un terrain où réussir exige de suivre un énoncé. Pistes non testées : problèmes à vrai énoncé et tests cachés
  plus nombreux, essais appris nettoyés et terminés, garde contre la dérive, bancs publics suivis pendant la série.

**Limites.** Une graine, une série ; 6 évolués et 2 témoins ; vie et jugement sur la même distribution de
problèmes ; deux des quatre appels de notation montrés dans l'énoncé ; biais de longueur mesuré sur 22 essais
justes de l'expert seulement.

**Reproduire.** Depuis `trainer/` :
`python evolution.py signal ../out/experts/expert-code-edu-s1_1024.pth@../out/experts/fiche_250m_code.json
--device cuda --lot 256 --population 32 --sigmas 0.03,0.06,0.1 --batch 96 --dtype bfloat16 --name signal_250m` ;
`python evolution.py population ../out/experts/expert-code-edu-s1_1024.pth@../out/experts/fiche_250m_code.json
--device cuda --dtype bfloat16 --lot 192 --k 6 --judge 512 --held 1024 --lr 5e-6 --batch 96 --hours 3.8 --name
population_s1`. La série a tourné avant l'écriture accélérée : en bfloat16, le code actuel donne des textes un peu
différents. Bancs publics : `python trainer/banc_code.py nom=out/evolution/population_s1_population.pt#0@out/experts/fiche_250m_code.json`
depuis la racine (individus 0 à 5 évolués, 6 et 7 témoins) ; mêmes textes que `trainer/eval_humaneval.py` et
`trainer/reecriture.py base A|B` pour l'expert. Journaux et poids dans `out/evolution/`.
