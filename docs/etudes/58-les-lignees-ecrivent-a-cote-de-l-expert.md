# 58 — Les lignées écrivent à côté de l'expert

**Question.** Les fiches 49 et 50 ont fait évoluer des copies de l'expert code dans des niches de tâches. Aucune ne
dépasse l'expert sur les bancs publics, et la fusion de leurs acquis n'a pas été lancée : gain et recul vont ensemble
(fiche 51). Reste une forme de la population sans rien fondre : chaque lignée écrit ses propres candidats, Python
vérifie, on réunit. Des modèles qui ont appris des choses différentes trouvent-ils des réponses que l'expert ne trouve
pas avec autant de tirages ? Aucun entraînement (coût déjà payé : 236 min de carte pour les 8 lignées de la fiche 50).

**Protocole** (écrit avant toute mesure : `docs/etudes/scripts/58/choix.txt`).
- *Lignées*, choisies sans regarder les bancs publics : les trois meilleures notes à la tâche « écrire » sur les
  problèmes tenus à part de la fiche 50 : prédire 7 (21,6), corriger 2 (21,5), écrire 4 (20,3) ; expert : 17,1.
- *Écriture* (`trainer/verifier.py --weights`) : énoncé ordinaire, sans contexte ; réponse gloutonne et 10 tirages par
  lignée (T 0,8, top-p 0,95, 256 tokens), jugés comme à la fiche 52 (exemples de l'énoncé, règle « premier », tests
  cachés).
- *Repère* : les passes à 100 tirages de l'expert (fiches 52 et 53), mêmes réglages.
- *Mesures* : par lignée, ses 11 candidats contre les 11 premiers de l'expert ; union de 11 candidats de l'expert et
  de 11 d'une lignée (22) contre 21 de l'expert ; union complète : 11 de l'expert puis 11 de chaque lignée, dans
  l'ordre ci-dessus (44), contre les 44 premiers de l'expert ; problèmes nouveaux (aucun juste parmi les 101 tirages
  de l'expert).
- *Verdicts fixés d'avance*, somme MBPP+ et HumanEval+, test du signe bilatéral sur les problèmes discordants,
  p < 0,05 : « les lignées complètent l'expert » si le plafond de l'union à 44 bat celui de 44 candidats de l'expert ;
  « le système gagne » si « premier » de l'union à 44 bat « premier » de 44 candidats de l'expert.
- *Écart* : sur les bancs publics, la réponse gloutonne de l'expert est celle de la fiche 52 (float32) ; celle des
  lignées est écrite en bfloat16.
- Lancé le 7 décembre après la veille du matin : 59 min de carte (34 pour les bancs publics, 26 pour le banc maison).

## 1. Bancs publics : verdicts négatifs

Problèmes réussis, plus haut = mieux.

| MBPP+ (362) | Expert | Prédire 7 | Corriger 2 | Écrire 4 |
|---|---|---|---|---|
| Réponse gloutonne | **40** | 33 | 35 | 36 |
| « Premier » à 11 candidats | **71** | 70 | 65 | 67 |
| Plafond à 11 candidats | 87 | **90** | 77 | 79 |
| « Premier » de l'union à 22 (21 de l'expert : 80) | — | 83 | **85** | 84 |
| Plafond de l'union à 22 (21 de l'expert : 101) | — | **110** | 104 | 107 |
| Problèmes nouveaux (aucun juste parmi les 101 de l'expert) | — | 6 | 4 | 3 |
| Tirages justes parmi les 10 premiers (sur 3 620) | 187 | 202 | 198 | **235** |
| Secondes de carte par réponse | 0,063 | 0,052 | 0,050 | 0,057 |

| HumanEval+ (164) | Expert | Prédire 7 | Corriger 2 | Écrire 4 |
|---|---|---|---|---|
| Réponse gloutonne | **8** | 5 | 4 | 2 |
| « Premier » à 11 candidats | **12** | 11 | **12** | 5 |
| Plafond à 11 candidats | **15** | 14 | **15** | 7 |
| « Premier » de l'union à 22 (21 de l'expert : 14) | — | 13 | **14** | 13 |
| Plafond de l'union à 22 (21 de l'expert : 20) | — | 17 | **18** | 16 |
| Problèmes nouveaux | — | 0 | 0 | 1 |
| Tirages justes parmi les 10 premiers (sur 1 640) | 45 | 44 | **46** | 17 |
| Secondes de carte par réponse | 0,070 | 0,074 | 0,073 | 0,077 |

| 44 candidats par problème | MBPP+ « premier » | MBPP+ plafond | HumanEval+ « premier » | HumanEval+ plafond |
|---|---|---|---|---|
| 11 de l'expert + 11 de chaque lignée | 94 | 130 | 16 | 20 |
| 44 de l'expert | 91 | 126 | 16 | 23 |

- **Verdicts fixés d'avance : négatifs.** Somme des deux bancs : plafond 150 contre 149 (22 problèmes gagnés, 21
  perdus, p = 1,0) ; « premier » 110 contre 107 (17 contre 14, p = 0,72).
- **Aucune lignée n'écrit mieux que l'expert.** À 11 candidats, « premier » fait 65 à 71 contre 71 sur MBPP+, et
  aucune réponse gloutonne ne l'égale. Écrire 4 s'effondre sur HumanEval+ (5 contre 12) ; son plafond à 11 candidats
  perd face à l'expert sur les deux bancs réunis (21 gagnés, 37 perdus, p = 0,048).
- **Plus de tirages justes, sur moins de problèmes** (lecture après coup, sans verdict). Sur MBPP+, écrire 4 tire
  235 réponses justes contre 187 pour l'expert, mais sur 79 problèmes contre 87 : 3,0 tirages justes par problème
  résolu contre 2,2 (corriger 2 : 2,6 ; prédire 7 : 2,2). C'est la perte de diversité des fiches 49 et 50 vue sous un
  autre angle : apprendre de ses propres succès rend plus sûr là où l'on réussissait déjà, comme le TTT de la fiche 57.
- **Quelques réponses que l'expert ne trouve jamais**, mais pas plus que ses propres tirages supplémentaires : 13
  problèmes MBPP+ sont résolus par une lignée et par aucun des 101 tirages de l'expert ; à 44 candidats, les 33 tirages
  de plus de l'expert en rattrapent autant.
- Coût : le même (0,050 à 0,077 s de carte par réponse).

## 2. Banc maison : chaque lignée écrit nettement mieux que l'expert

Lecture sans verdict fixé d'avance (choix.txt), mêmes mesures. Le banc maison (fiche 53) : 600 fonctions d'auteur des
fichiers 80 à 239, jamais lues, énoncé = signature, docstring d'origine et un ou deux exemples, tests cachés calculés
par la fonction d'origine. Problèmes réussis, plus haut = mieux.

| Banc maison (600) | Expert | Prédire 7 | Corriger 2 | Écrire 4 |
|---|---|---|---|---|
| Réponse gloutonne | 35 | 45 | 43 | **46** |
| « Premier » à 11 candidats | 73 | 93 | **100** | 93 |
| Plafond à 11 candidats | 95 | 115 | **118** | 113 |
| « Premier » face à l'expert, 11 candidats : gagnés / perdus (p) | — | 42 / 22 (0,017) | 48 / 21 (0,002) | 51 / 31 (0,035) |
| « Premier » de l'union à 22 (21 de l'expert : 89) | — | 92 | 98 | **102** |
| Plafond de l'union à 22 (21 de l'expert : 119) | — | 133 | 138 | **139** |
| Problèmes nouveaux (aucun juste parmi les 101 de l'expert) | — | 7 | 10 | 9 |
| Tirages justes parmi les 10 premiers (sur 6 000) | 199 | 296 | 292 | **434** |
| Secondes de carte par réponse | 0,061 | 0,062 | 0,061 | 0,062 |

| 44 candidats par problème | « Premier » | Plafond |
|---|---|---|
| 11 de l'expert + 11 de chaque lignée | 108 | **168** (20 problèmes nouveaux) |
| 44 de l'expert | 110 | 154 |
| Gagnés / perdus (p) | 17 / 19 (0,87) | 32 / 18 (0,065) |

- **Une lignée avec 11 candidats vaut l'expert avec 21 à 44** : « premier » 93 à 100, contre 89 pour 21 candidats de
  l'expert et 110 pour 44, au même coût par réponse. La réponse gloutonne passe de 35 à 43–46.
- **Ce n'est pas une fuite** (contrôle fait après coup, `fuite.py`). Pour chaque problème, la plus proche des 29 909
  fonctions sur lesquelles les lignées ont vécu (les 20 premières par BM25, la solution cachée pour requête) :

| Plus proche fonction apprise : ressemblance à la solution | Problèmes | Expert | Prédire 7 | Corriger 2 | Écrire 4 |
|---|---|---|---|---|---|
| Moins de 0,5 | 489 | 59 | 73 (30 / 16, p = 0,054) | **79** (37 / 17, p = 0,009) | 74 (39 / 24, p = 0,08) |
| 0,5 à 0,7 | 63 | 10 | 14 | 14 | 13 |
| 0,7 et plus | 48 | 4 | 6 | 7 | 6 |

  Le gain est réparti comme les problèmes : il ne se concentre pas là où une fonction proche a été apprise.
- C'est ce que la fiche 50 mesurait sur ses problèmes tenus à part (écrire : 17,1 → 21,5 pour corriger 2), confirmé
  ici sur d'autres fichiers, avec des tests cachés plus nombreux et 11 candidats.
- **Réunies, les lignées ajoutent des réponses justes que le système ne rend pas** : à 44 candidats, le plafond passe
  de 154 à 168 (p = 0,065), mais « premier » reste à 108 contre 110 : les 11 candidats de l'expert passent en tête de
  l'union, et ses faux positifs avec eux. Un autre juge n'a pas été mesuré.
- Même concentration que sur MBPP+ : écrire 4 tire 3,8 réponses justes par problème résolu, l'expert 2,1.

## Conclusion

- **Bancs publics : négatif** (verdicts fixés d'avance). Les lignées n'écrivent pas mieux que l'expert ; réunies, elles
  n'ajoutent rien que l'expert ne trouve en tirant autant de candidats.
- **Banc maison : les lignées écrivent nettement mieux que l'expert** (lecture sans verdict, mais p de 0,002 à 0,035
  et contrôle de fuite fait). L'évolution de la fiche 50 a produit un acquis réel, qui se généralise à des fonctions
  jamais lues, au même coût d'écriture. Il est propre à la distribution où les lignées ont vécu : des fonctions de
  dépôt décrites par leur docstring, pas des énoncés d'exercice.
- **Le banc maison ne prédit pas les bancs publics.** Ici, +20 à +27 problèmes sur le banc maison et rien sur MBPP+ ni
  HumanEval+ ; à l'étude 54, le gain du banc maison (73 → 95) ne se retrouvait qu'en partie sur MBPP+. Le banc maison
  mesure « écrire une fonction de dépôt d'après sa docstring », une autre compétence que celle des bancs publics. Les
  choix faits sur lui (études 53 à 57) doivent être lus ainsi.
- **Pour la piste évolutive** (fiches 49 à 51) : l'échec sur les bancs publics vient du terrain, pas du mécanisme.
  Un terrain fait d'énoncés comme ceux des bancs publics, avec des tests cachés robustes, reste le test non fait.

**Limites.** Une graine, 10 tirages par lignée ; trois lignées sur huit, choisies sur leur note « écrire » de la fiche
50 ; ni juge coder ni vote sur l'union ; réponse gloutonne de l'expert en float32 sur les bancs publics ; pas de
verdict fixé d'avance sur le banc maison ; contrôle de fuite après coup et limité aux 20 premières fonctions par BM25.

**Reproduire.** `bash docs/etudes/scripts/58/lancer.sh` (attend une carte libre ; RTX 3060, 59 min). Une passe, depuis
`trainer/` : `python verifier.py mbpp --k 10 --batch 96 --dtype bfloat16 --max_new 256 --workers 4 --passing_only
--weights ../out/evolution/niches_s1_temoin7_1024.pth --name verifier_mbpp_predire7` (corriger 2 : `temoin2`, écrire
4 : `temoin4`). Analyse, sans carte : `python ../docs/etudes/scripts/58/lignees.py mbpp humaneval`, `… lignees.py
corpus`, `… fuite.py`. Règles datées : `choix.txt`. Sorties : `out/evals/verifier_<banc>_<lignée>.jsonl`,
`lignees_mbpp_humaneval.json`, `lignees_corpus.json`, `lignees_fuite_corpus.json` ; MLflow : expérience
`minimind-evolution`, runs du même nom.

