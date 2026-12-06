# 55 — L'expert juge ses propres candidats

**Question.** La fiche 53 conclut que le juge par la majorité est à sa limite : sur MBPP+, les réponses justes encore
perdues sont celles que la plupart des candidats contredisent. Il faut un signal qui ne soit pas la popularité.
L'expert peut-il noter lui-même ses candidats, à la manière de Coder-Reviewer (Zhang et al. 2022,
arXiv 2211.16490) : la probabilité qu'il donne au candidat sachant l'énoncé (« coder »), et celle qu'il donne à
l'énoncé sachant le candidat (« reviewer ») ? Aucun entraînement, des passes avant seulement.

**Protocole** (fixé par écrit avant toute mesure : `docs/etudes/scripts/55/choix.txt`).
- *Candidats* : les tirages de l'expert code 250M des passes à 100 tirages (fiches 52 et 53) qui passent les
  exemples de l'énoncé, textes identiques réunis ; sans les fonctions de l'index (un texte d'une autre main n'a pas de
  note « coder »). Aucun candidat : la réponse gloutonne. Les repères de vote sont donc recalculés sur ces seuls
  candidats (ils diffèrent de ceux de la fiche 53, qui comptait aussi les fonctions de l'index).
- *Notes* (`relecteur.py noter`) : coder = log p(candidat | énoncé) ; reviewer = log p(docstring de l'énoncé,
  exemples compris | code), le code (énoncé sans docstring + candidat sans ses lignes de commentaire) écrit d'abord,
  puis `# write the docstring for the above function`, l'en-tête répété, et la docstring, seule notée.
- *Écarts avec l'article* : filtre par les exemples de l'énoncé (l'article filtre les programmes qui plantent) ; ni
  rejet des solutions dégénérées ni pyminifier ; modèle de 250M (l'article va de 1 à 175 milliards de paramètres).
- *Tour 1*, cinq règles : coder, n.coder (note divisée par le nombre de tokens), reviewer, coder-reviewer (somme),
  n.coder-reviewer (somme des notes par token). La meilleure sur le banc maison est retenue avant la lecture des
  bancs publics, par le script lui-même.
- *Tour 2*, écrit après le tour 1 et avant sa mesure (`relecteur2.py`, sans carte) : trois règles sans paramètre qui
  réunissent le vote et la note coder. *Rangs* : somme du rang au consensus et du rang à la note coder. *Masse* :
  groupes de candidats aux sorties identiques, pesés par la somme des probabilités de leurs textes. *Mixte* : note
  de consensus rapportée à la meilleure + part de probabilité du candidat.
- *Verdict fixé d'avance* : somme MBPP+ et HumanEval+, test du signe bilatéral sur les problèmes discordants,
  p < 0,05, contre « premier » et contre le vote retenu à la fiche 53 (consensus fuzz domaine).

## 1. Résultats

18 380 suites notées en 2 minutes de carte. Problèmes réussis, plus haut = mieux ; bruit ±6 sur MBPP+, ±3 sur
HumanEval+ :

| Règle | Banc maison (600) | MBPP+ (362) | HumanEval+ (164) |
|---|---|---|---|
| Hasard parmi les candidats qui passent | 117,3 | 91,1 | 20,0 |
| Premier candidat qui passe (fiche 45) | 123 | 100 | 19 |
| Vote : accord (fiche 52) | 135 | 108 | 22 |
| Vote : consensus fuzz domaine (fiche 53) | **144** | 108 | 22 |
| **coder** (retenue sur le banc maison) | 132 | **111** | 23 |
| n.coder | 118 | 93 | 21 |
| reviewer | 103 | 78 | 19 |
| coder-reviewer | 124 | 100 | **24** |
| n.coder-reviewer | 117 | 89 | 21 |
| Tour 2 : rangs (retenue) | 140 | 109 | 24 |
| Tour 2 : masse | 131 | 111 | 24 |
| Tour 2 : mixte | 131 | 111 | 23 |
| Plafond : un candidat juste existe | 182 | 142 | 31 |

- **La note coder vaut le vote, sans le battre.** Sur les bancs publics réunis, coder bat « premier » (28 problèmes
  gagnés, 13 perdus, p = 0,03 : significatif) et fait jeu égal avec le vote (13 gagnés, 9 perdus, p = 0,52 : dans le
  bruit). Sur le banc maison le vote reste devant (20 contre 8, p = 0,04).
- **Le reviewer est sous le hasard partout** (MBPP+ : 78 contre 91), à l'inverse de l'article, où il bat le
  hasard dans la plupart des cas.
- **Réunir vote et note ne donne rien** : la règle « rangs » fait 109 et 24 (contre le vote : 4 gagnés, 1 perdu ;
  contre coder : 9 gagnés, 10 perdus). Trois signaux, trois règles de mélange : le juge reste entre 108 et 111 sur
  MBPP+, pour 142 problèmes où un candidat juste existe.

## 2. Ce que notent ces deux notes

Contrôle fait après coup, donné pour expliquer (aucune règle n'en est tirée) :

| Choix | Banc maison | MBPP+ | HumanEval+ |
|---|---|---|---|
| Le candidat le plus court | 124 | 106 | 22 |
| Le candidat le plus long | 106 | 70 | 15 |
| Le texte le plus souvent tiré | 126 | 101 | 22 |

- La note coder est d'abord une préférence pour les réponses courtes : elle choisit des candidats de 26, 30 et 43
  tokens en médiane (banc maison, MBPP+, HumanEval+ ; les candidats justes en font 45, 39 et 45, les faux 48, 51 et
  52), et « le plus court » fait déjà 106 sur MBPP+ (coder : 111).
- Le reviewer choisit des candidats de 64 à 67 tokens en médiane : il préfère les longs, qui sont plus souvent faux
  (« le plus long » : 70 sur MBPP+, sous le hasard). À 250M, la probabilité de l'énoncé sachant le code ne mesure pas
  si le code fait ce que dit l'énoncé.

## Conclusion

- **Négatif pour la méthode nommée** : le reviewer de Coder-Reviewer dégrade le choix à cette taille de modèle.
- **Un juge de plus, le même plafond.** La probabilité que l'expert donne à son candidat choisit aussi bien que le
  vote sur les bancs publics, pour 2 minutes de carte et sans sondes ni exécution supplémentaire. Mais ni elle, ni
  son mélange avec le vote ne dépassent 111 sur MBPP+ : le goulot n'est plus le juge, ce sont les candidats.
- **Suite** : davantage de candidats justes (fiche 54), pas un autre juge.

**Limites.** Une seule graine de tirage ; candidats de l'expert seuls (sans l'index) ; une seule formulation de
l'invite du reviewer ; le contrôle de la section 2 est fait après coup.

**Reproduire.** Depuis `trainer/` : `python ../docs/etudes/scripts/55/relecteur.py noter corpus mbpp humaneval`
(RTX 3060, 2 min) puis `… relecteur.py juger` et `… relecteur2.py` (processeur). Entrées : passes à 100 tirages
(`out/evals/verifier_<banc>_k100.jsonl`) et tables du juge de la fiche 53 (`out/evals/table_juge_<banc>_fuzz.json`).
Sorties : `out/evals/relecteur_<banc>.json`, `relecteur_comparaison.json`, `relecteur2_comparaison.json` ; MLflow :
expérience `minimind-evolution`, runs `relecteur_comparaison` et `relecteur2_comparaison`.

## Sonde du 7 décembre : l'expert sait-il écrire des exemples ?

Un juge qui ne dépende pas de la popularité demande des exemples de plus que ceux de l'énoncé. CodeT (Chen et al.
2022, arXiv 2207.10397) les fait écrire par le modèle lui-même, puis cherche l'accord entre exemples et candidats.
Sonde de faisabilité sans carte (`sonde_asserts.py`) : 40 problèmes du banc maison (rangs 300 à 339), 10 tirages par
problème ; chaque exemple écrit est exécuté avec la solution de référence, il est juste si elle le passe. Aucun
candidat n'est jugé ici. Plus haut = mieux ; pas de repère connu à cette taille de modèle.

| Façon d'écrire | Exemples nouveaux, distincts | dont justes | Problèmes avec un exemple nouveau juste | avec trois ou plus |
|---|---|---|---|---|
| A : après la fonction, `assert nom(` (comme CodeT) | 71 | 10 (14 %) | 7 sur 40 | 1 |
| B : dans la docstring, à la suite des exemples, `>>> nom(` | 332 | 69 (21 %) | 23 sur 40 | 9 |

- En A, l'expert recopie surtout les exemples de l'énoncé : 71 appels nouveaux pour 389 exemples lisibles.
- En B, un exemple nouveau sur cinq est juste, et plus d'un problème sur deux en reçoit au moins un. C'est peu pour
  filtrer (quatre exemples sur cinq élimineraient un candidat juste), peut-être assez pour un accord pondéré.
- **Piste chiffrée, pas un résultat** : aucun juge n'a été mesuré avec ces exemples. Run MLflow `sonde_asserts`.

