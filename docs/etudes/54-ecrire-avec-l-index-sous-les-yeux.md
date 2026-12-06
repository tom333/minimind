# 54 — Écrire avec l'index sous les yeux

**Question.** Les 100 tirages de la fiche 52 ne contiennent aucune réponse juste pour 214 des 362 problèmes MBPP+ et
132 des 164 HumanEval+ : là, aucun juge ne peut rien (fiche 55). L'index de fonctions d'auteur exécutées (fiche 48)
contient pourtant souvent une fonction voisine. Si on la met sous les yeux de l'expert, devant l'énoncé, s'en
sert-il ? C'est la génération augmentée par recherche (Lewis et al. 2020), appliquée au code à la manière de REDCODER
(Parvez et al. 2021), ici **sans aucun entraînement** : l'expert n'a jamais vu d'invite de ce genre.

**Protocole** (chaque choix est écrit et daté avant sa mesure : `docs/etudes/scripts/54/choix.txt`).
- *Recherche* (`corpus/recherche.py`) : BM25 sur les mots du nom et du code des 29 909 fonctions de l'index de la
  fiche 48 (noms découpés aux soulignés et aux majuscules, nom compté trois fois) ; requête = nom de la fonction
  demandée + énoncé ; la fonction de même nom est exclue ; on garde, parmi les 20 premières, celles de 150 tokens au
  plus.
- *Écriture* (`trainer/verifier.py --retrieve`) : les fonctions trouvées sont écrites avant l'énoncé, la mieux classée
  juste au-dessus de lui. L'expert code 250M réécrit sa réponse gloutonne et tire 10 candidats (T 0,8, top-p 0,95,
  256 tokens), comme à la fiche 52 ; les candidats s'exécutent après leur contexte (ils peuvent appeler une fonction
  trouvée). Juge : les exemples de l'énoncé, règle « premier » (premier candidat qui passe, sinon le glouton).
- *Variantes* : **rag2**, fixée d'avance pour les bancs publics : les 2 meilleures fonctions, les mêmes pour tous les
  candidats ; **spread1** : une fonction par candidat, différente de l'un à l'autre (le glouton reçoit la mieux
  classée, le tirage d la (d+1)e, en boucle). Le choix entre les deux se fait sur le banc maison de la fiche 53, par
  une règle écrite avant la mesure ; la variante retenue est ensuite mesurée sur les bancs publics.
- *Témoin* (**hasard2**) : même invite, les 2 fonctions sont prises au hasard dans l'index. Il sépare ce que donne la
  recherche de ce que donne la seule présence de code avant l'énoncé.
- *Référence sans contexte* : la réponse gloutonne et les premiers des 100 tirages ordinaires des fiches 52 et 53,
  mêmes réglages.
- *Mesures*, fixées d'avance : glouton, « premier » et plafond (au moins un candidat juste) à 11 candidats, avec et
  sans contexte ; **union** des 11 candidats ordinaires et des 11 avec contexte (22) contre 21 candidats ordinaires ;
  problèmes nouveaux (aucun candidat juste parmi les 101 ordinaires) ; secondes de carte par réponse ; contrôle de
  fuite : un problème dont un contexte contient une quasi-copie de la solution de référence (ressemblance ≥ 0,9) est
  compté à part.
- *Verdict fixé d'avance*, somme MBPP+ et HumanEval+, hors fuite, test du signe bilatéral sur les problèmes
  discordants, p < 0,05 : « le contexte aide l'expert » si « premier » avec contexte bat « premier » ordinaire à 11
  candidats ; « le contexte complète les tirages » si le plafond de l'union à 22 bat celui de 21 ordinaires.
- *Écarts avec REDCODER* : recherche par mots (BM25) et non par vecteurs appris ; l'expert n'est pas ajusté à écrire
  avec un contexte ; l'index est celui de la fiche 48, des fonctions d'auteur de dépôts publics, pas des solutions
  d'exercices.
- *Bruit* : deux jeux indépendants de 10 tirages ordinaires (tirages 1 à 10 et 11 à 20) donnent pour « premier » 71
  et 69 sur MBPP+, 12 et 14 sur HumanEval+, 73 et 75 sur le banc maison.

## 1. Dix tirages : un gain sur le banc maison, pas sur les bancs publics

Problèmes réussis, plus haut = mieux. « Avec » : 11 candidats écrits avec contexte ; « sans » : 11 candidats
ordinaires.

| Banc maison (600) | Sans contexte | rag2 | spread1 | Témoin au hasard |
|---|---|---|---|---|
| Réponse gloutonne | 35 | **50** | **50** | 29 |
| « Premier » à 11 candidats | 73 | 88 | **95** | 63 |
| Plafond à 11 candidats | 95 | 108 | **119** | 81 |
| Plafond de l'union à 22 (21 ordinaires : 119) | — | 135 | **138** | 118 |
| « Premier » de l'union à 22 (21 ordinaires : 89) | — | 96 | **98** | 83 |
| Problèmes nouveaux | — | 12 | 6 | 4 |
| Tirages justes sur 6 000 | 199 | 283 | 235 | 180 |
| Secondes de carte par réponse (ordinaire : 0,061) | — | 0,103 | 0,069 | 0,079 |

- **Sur le banc maison, le contexte aide** : avec spread1, « premier » passe de 73 à 95 (44 problèmes gagnés, 22
  perdus, p = 0,009) pour un coût par réponse presque égal (0,069 s contre 0,061) ; l'union à 22 candidats bat 21
  candidats ordinaires (138 contre 119 ; 31 gagnés, 12 perdus, p = 0,005). La réponse gloutonne seule passe de 35 à
  50 (33 gagnés, 18 perdus, p = 0,049 ; sans tirage, donc sans bruit de tirage). Onze candidats avec contexte font
  mieux que vingt et un sans (95 contre 89). La même configuration retirée à la section 5 donne 87 au lieu de 95 :
  le gain existe, sa taille est incertaine (+14 à +22).
- **Le témoin dit d'où vient le gain** : avec des fonctions prises au hasard, tout baisse (glouton 29, « premier »
  63, plafond 81) et l'union ne gagne rien (118 contre 119). L'union avec la recherche bat l'union avec le hasard
  (plafond : 32 gagnés, 15 perdus, p = 0,02 ; « premier » : 20 contre 7, p = 0,02). C'est donc la recherche qui porte
  le gain, pas la forme de l'invite ni la diversité.
- *Variante retenue* par la règle écrite d'avance (plus grand écart de l'union, hors fuite) : **spread1** (19 contre
  16). Une fuite sur 600 dans chaque variante.

| Bancs publics, 10 tirages | MBPP+ (362) sans | rag2 | spread1 | hasard | HumanEval+ (164) sans | rag2 | spread1 | hasard |
|---|---|---|---|---|---|---|---|---|
| Réponse gloutonne | 40 | 35 | 40 | 39 | 8 | 9 | 9 | 9 |
| « Premier » à 11 candidats | 71 | 73 | 73 | 77 | 12 | 13 | 14 | 11 |
| Plafond à 11 candidats | 87 | 84 | 87 | 87 | 15 | 16 | 18 | 12 |
| Plafond de l'union à 22 (21 ordinaires : 101 et 20) | — | **117** | 114 | 112 | — | 19 | 20 | 17 |
| « Premier » de l'union à 22 (21 ordinaires : 80 et 14) | — | **93** | 88 | 88 | — | 13 | 14 | 13 |
| Problèmes nouveaux | — | 9 | 10 | 3 | — | 0 | 0 | 0 |
| Secondes de carte par réponse (ordinaire : 0,063 et 0,070) | — | 0,080 | 0,068 | 0,074 | — | 0,173 | 0,115 | 0,125 |

- **Sur les bancs publics, le contexte n'aide pas l'expert** : « premier » à 11 candidats, somme des deux bancs, hors
  fuite : 32 gagnés, 30 perdus avec rag2 (p = 0,90), 29 contre 25 avec spread1 (p = 0,68). Dans le bruit.
- **L'union gagne, mais le témoin gagne presque autant** : 22 candidats dont 11 avec contexte contre 21 ordinaires,
  plafond, somme hors fuite : rag2 22 gagnés, 8 perdus (p = 0,016, verdict « complète les tirages » : oui) ; spread1,
  la variante retenue, 23 contre 11 (p = 0,058 : non, de peu). Avec des fonctions au hasard : 18 contre 10 (p = 0,18),
  et la recherche ne bat pas le hasard (19 contre 12, p = 0,28). À 10 tirages, on ne peut donc pas dire si le gain de
  l'union sur MBPP+ vient de ce qu'on a trouvé ou d'invites différentes ; le témoin à 50 tirages de la section 6
  tranche : il vient de la recherche.
- Fuite : 1 problème MBPP+ avec rag2 (Mbpp/135), 2 avec spread1 (Mbpp/127 et 135), aucun sur HumanEval+.

## 2. Un index 2,6 fois plus grand ne change rien sur les bancs publics

Si le gain suit la pertinence de ce qu'on trouve, un index plus grand doit donner plus. spread1 avec les 78 192
fonctions vérifiées de la fiche 52 au lieu de 29 909, 10 tirages (essai écrit après le témoin, avant sa mesure) :

| spread1, 10 tirages | MBPP+ index 30k | MBPP+ index 78k | HumanEval+ index 30k | HumanEval+ index 78k |
|---|---|---|---|---|
| Réponse gloutonne (sans contexte : 40 et 8) | 40 | 38 | 9 | 7 |
| « Premier » à 11 candidats (71 et 12) | 73 | 80 | 14 | 13 |
| Plafond à 11 candidats (87 et 15) | 87 | 89 | 18 | 17 |
| Plafond de l'union à 22 (21 ordinaires : 101 et 20) | 114 | 115 | 20 | 22 |
| « Premier » de l'union à 22 (21 ordinaires : 80 et 14) | 88 | 88 | 14 | 17 |
| Problèmes nouveaux | 10 | 11 | 0 | 2 |
| Problèmes à fuite | 2 | 5 | 0 | 0 |

- **Verdict fixé d'avance : négatif.** Face à face, hors fuite, somme des deux bancs : plafond de l'union 20 gagnés,
  17 perdus (p = 0,74) ; « premier » à 11 candidats 31 contre 28 (p = 0,79). Les 80 de MBPP+ ne se distinguent ni des
  73 de l'index de 30k, ni des 77 du témoin au hasard.
- Face aux candidats ordinaires, mêmes conclusions qu'avec 30k : l'union gagne (26 contre 12, p = 0,034), « premier »
  à 11 candidats non (32 contre 24, p = 0,35).
- L'index plus grand contient plus de quasi-copies des solutions de référence (5 problèmes MBPP+ au lieu de 2) : le
  contrôle de fuite compte davantage à mesure que l'index grossit.

## 3. Cent tirages : rien d'établi sur les bancs publics

Le système de la fiche 52 tire 100 candidats par problème. spread1 y est passée (100 tirages avec contexte, 38 min
de carte pour MBPP+ et 26 pour HumanEval+). Comparaison écrite d'avance : N candidats ordinaires + N avec contexte
contre 2N − 1 candidats ordinaires. Problèmes réussis, plus haut = mieux ; test du signe sur la somme des deux bancs,
hors fuite (2 problèmes MBPP+) :

| Union contre autant d'ordinaires | MBPP+ union | MBPP+ ordinaires | HumanEval+ union | HumanEval+ ordinaires | Gagnés / perdus (p) |
|---|---|---|---|---|---|
| 22 contre 21 candidats : plafond | 119 | 101 | 20 | 20 | 23 / 6 (0,002) |
| 22 contre 21 candidats : « premier » | 92 | 80 | 14 | 14 | 15 / 4 (0,02) |
| 52 contre 51 candidats : plafond | 139 | 131 | 25 | 24 | 20 / 12 (0,22) |
| 52 contre 51 candidats : « premier » | 98 | 92 | 16 | 16 | 10 / 5 (0,30) |
| **102 contre 101 candidats : plafond** | 161 | 148 | 29 | 32 | **28 / 19 (0,24)** |
| **102 contre 101 candidats : « premier »** | 108 | 100 | 18 | 19 | **16 / 10 (0,33)** |

- **Verdicts fixés d'avance (102 contre 101 candidats) : négatifs.** L'avance de l'union, nette à 22 candidats, se
  réduit à mesure que les tirages ordinaires s'accumulent : à 100 candidats elle n'est plus établie.
- À nombre égal de candidats, sans union (lecture ajoutée après la mesure de MBPP+, sans verdict) :

| N candidats avec contexte / N ordinaires | MBPP+ « premier » | MBPP+ plafond | HumanEval+ « premier » | HumanEval+ plafond | « Premier » : gagnés / perdus (p) |
|---|---|---|---|---|---|
| N = 11 | 88 / 71 | 100 / 87 | 15 / 12 | 17 / 15 | 36 / 17 (0,01) |
| N = 26 | 100 / 84 | 123 / 107 | 16 / 15 | 20 / 21 | 36 / 20 (0,04) |
| N = 51 | 107 / 92 | 140 / 131 | 18 / 16 | 24 / 24 | 40 / 24 (0,06) |
| N = 101 | 114 / 100 | 159 / 148 | 19 / 19 | 28 / 32 | 40 / 27 (0,14) |

- Sur MBPP+, une tendance régulière (+14 à +17 problèmes pour « premier », au même coût par réponse : 0,063 s avec
  ou sans contexte) ; sur HumanEval+, rien, et un plafond plus bas à 101 candidats (28 contre 32) pour un coût par
  réponse de 0,093 s contre 0,070.
- **Avec un meilleur juge, l'écart disparaît.** Le juge « coder » de la fiche 55 (le candidat qui passe les exemples
  et que l'expert trouve le plus probable sachant l'énoncé seul) :

| 101 candidats par problème | MBPP+ « premier » | MBPP+ coder | MBPP+ plafond | HumanEval+ « premier » | HumanEval+ coder | HumanEval+ plafond |
|---|---|---|---|---|---|---|
| 101 ordinaires (fiche 52) | 100 | 111 | 148 | 19 | 23 | 32 |
| 51 ordinaires + 51 avec contexte | 108 | **116** | 161 | 18 | 22 | 29 |
| 101 avec contexte | 114 | 114 | 159 | 19 | 19 | 28 |

  Verdict fixé d'avance : coder sur 51 + 51 contre coder sur 101 ordinaires, 21 gagnés, 17 perdus (p = 0,63) :
  négatif. Le juge coder gagne 11 problèmes sur « premier » avec les candidats ordinaires de MBPP+ (100 → 111) et
  aucun avec les candidats écrits avec contexte (114 → 114) : le plafond plus haut de MBPP+ (159 contre 148) ne se
  retrouve pas dans ce que le système rend. La note coder est calculée sans le contexte, comme écrit d'avance ; une
  note calculée avec le contexte n'a pas été mesurée.
- *Bruit à 11 candidats* : la même configuration tirée deux fois donne sur MBPP+ « premier » 73 (passe à 10 tirages)
  puis 88 (10 premiers de la passe à 100), plafond 87 puis 100. Les mesures à 10 tirages de la section 1 ne
  départagent donc rien sur les bancs publics ; celles à 51 et 101 candidats font foi.

## 4. D'où viendrait un gain plus grand ? Ni de la requête, ni de la taille de l'index

Sur le banc maison, où la recherche porte le gain, trois leviers ont été mesurés (spread1, 10 tirages, 11 candidats ;
chaque essai écrit avant sa mesure). Repère sans contexte : glouton 35, « premier » 73, plafond 95.

| Banc maison (600), 11 candidats | Glouton | « Premier » | Plafond | Face à la requête ordinaire, index de 30k (« premier ») |
|---|---|---|---|---|
| Requête ordinaire (nom + énoncé), index de 30k | 50 | 95 | 119 | — |
| Requête **référence** : la solution cachée cherche ses voisins (plafond d'une meilleure requête) | 54 | 92 | 120 | 22 gagnés, 25 perdus (p = 0,77) |
| Requête nom compté trois fois, comme dans l'index | 50 | 91 | 113 | 25 / 29 (p = 0,68) |
| Requête + brouillon de l'expert (sa réponse gloutonne ordinaire) | 53 | 93 | 113 | 20 / 22 (p = 0,88) |
| Index réduit à 10 000 fonctions | 44 | 83 | 104 | 24 / 36 (p = 0,16) |
| Index réduit à 3 000 fonctions | 47 | 88 | 106 | 30 / 37 (p = 0,46) |

- **La requête n'est pas le levier.** Même en cherchant avec la solution cachée, l'expert ne fait pas mieux (verdict
  « une meilleure requête rapporterait » : non). Aucune requête n'ayant obtenu son verdict, rien n'a été mesuré sur les
  bancs publics, comme écrit d'avance.
- **La taille de l'index non plus, dans ce qu'on peut mesurer.** Avec dix fois moins de fonctions, l'essentiel du gain
  reste (88 contre 95 ; verdict « le gain croît avec la taille » : non établi, p = 0,46). Seul le plafond semble suivre
  (106, 104, 119 ; p = 0,11 et 0,05).
- **Pourquoi : l'index ne contient presque jamais de voisin proche, quelle que soit sa taille.** Nombre de problèmes
  (sur 600) dont l'un des voisins montrés ressemble à la solution de référence à 0,5 ou plus (`couverture.py`, sans
  carte ; tous les index viennent des fichiers 0 à 79, le banc maison des fichiers 80 à 239) :

| Index | Fonctions | Requête ordinaire : voisin ≥ 0,5 | dont ≥ 0,7 | Requête référence : voisin ≥ 0,5 | dont ≥ 0,7 |
|---|---|---|---|---|---|
| Sous-ensemble | 3 000 | 15 | 1 | 22 | 1 |
| Sous-ensemble | 10 000 | 31 | 4 | 40 | 4 |
| Fiche 48 (fonctions exécutées) | 29 909 | 44 | 8 | 59 | 8 |
| Large, fiche 52 (fonctions autonomes) | 74 480 | 46 | 9 | 60 | 9 |
| « Tout » (toutes les fonctions courtes de premier niveau) | 553 326 | 45 | 11 | 58 | 11 |

  De 3 000 à 30 000 fonctions la couverture triple ; au-delà elle ne bouge plus, même avec 18 fois plus de
  fonctions : 9 problèmes sur 10 n'ont pas de voisin proche dans ces fichiers. La mesure sur la carte avec les grands
  index, conditionnée d'avance à un doublement de la couverture, n'a donc pas été faite.
- **Et un voisin proche n'est exploité qu'en partie** (`proximite.py`, requête référence) : un candidat dont le voisin
  ressemble à la solution à 0,5–0,7 est juste 20 fois sur 126 (16 % ; sans contexte, sur les mêmes problèmes : 9,5 %) ;
  à 0,7–0,9, 7 fois sur 27 (26 % ; sans contexte : 7 %). Le gros du gain vient des 438 problèmes dont le meilleur
  voisin n'est que vaguement apparenté (0,3 à 0,5) : « premier » 73 contre 59 avec la requête ordinaire.
- **Ce que l'expert fait du contexte** (`usage_du_contexte.py`, spread1, banc maison) : sur 285 candidats justes, 50
  ont un corps proche de celui du voisin (≥ 0,8) et 11 l'appellent ; les autres ne lui reprennent rien de visible.
  Exemple d'adaptation réussie : le voisin `sock_merchant(socks)` devient `sockMerchant(n, ar)`, corps repris et
  variable renommée, là où 101 tirages ordinaires échouent. Avec des fonctions au hasard : 3 corps proches sur 209.

## 5. Cent tirages sur le banc maison : plus de réponses justes parmi les candidats, pas dans ce que le système rend

spread1 à 100 tirages sur le banc maison (69 min de carte, 0,068 s par réponse ; ordinaire : 0,061), mêmes
comparaisons et mêmes verdicts écrits d'avance que sur les bancs publics. Problèmes réussis sur 600, plus haut =
mieux ; une fuite (1 problème) ôtée des tests du signe :

| Union contre autant d'ordinaires | Union | Ordinaires | Gagnés / perdus (p) |
|---|---|---|---|
| 22 contre 21 candidats : plafond | 132 | 119 | 24 / 11 (0,04) |
| 22 contre 21 candidats : « premier » | 93 | 89 | 12 / 8 (0,50) |
| 52 contre 51 candidats : plafond | 167 | 159 | 22 / 14 (0,24) |
| 52 contre 51 candidats : « premier » | 116 | 112 | 11 / 7 (0,48) |
| **102 contre 101 candidats : plafond** | 196 | 182 | **25 / 11 (0,03)** |
| **102 contre 101 candidats : « premier »** | 129 | 123 | **12 / 6 (0,24)** |

| N candidats avec contexte / N ordinaires | « Premier » | Juge coder | Plafond | « Premier » : gagnés / perdus (p) | Plafond : gagnés / perdus (p) |
|---|---|---|---|---|---|
| N = 11 | 87 / 73 | 84 / 78 | 111 / 95 | 41 / 27 (0,11) | 37 / 21 (0,05) |
| N = 26 | 106 / 98 | 102 / 98 | 142 / 130 | 42 / 34 (0,42) | 37 / 25 (0,16) |
| N = 51 | 123 / 112 | 120 / 115 | 171 / 159 | 47 / 36 (0,27) | 37 / 25 (0,16) |
| N = 101 | 131 / 123 | 134 / 132 | 198 / 182 | 47 / 39 (0,45) | 41 / 25 (0,06) |

| 101 candidats par problème | « Premier » | Juge coder | Plafond |
|---|---|---|---|
| 101 ordinaires (fiche 53 ; vote de la fiche 53 : 144) | 123 | 132 | 182 |
| 51 ordinaires + 51 avec contexte | 129 | 132 | 196 |
| 101 avec contexte | 131 | **134** | **198** |

- **Verdicts fixés d'avance (102 contre 101 candidats).** « Le contexte complète les tirages » : oui sur le banc
  maison (plafond 196 contre 182, p = 0,03). « Le système gagne » : non (« premier » 129 contre 123, p = 0,24 ; juge
  coder sur 51 + 51 contre coder sur 101 ordinaires : 21 gagnés, 21 perdus).
- **Le contexte apporte des réponses justes que les tirages ordinaires n'atteignent pas** : 41 problèmes ont un
  candidat juste avec contexte et aucun parmi les 101 ordinaires ; le plafond gagne 14 à 16 problèmes à 100 candidats.
- **Le système n'en rend presque rien** : +8 avec « premier » (p = 0,45), +2 avec le juge coder (134 contre 132).
  Un candidat juste existe pour 198 problèmes, le système en rend 131 à 134 : un tiers des réponses justes présentes
  se perd au jugement. Dans 218 problèmes, le candidat choisi passe les exemples de l'énoncé (un assert ou deux
  exemples) et rate les tests cachés.
- **L'avance tient dans les candidats, pas dans le choix.** Le plafond garde son avance à tous les nombres de
  candidats (banc maison : +16 à 11 candidats, +16 à 101 ; MBPP+ : +13 et +11), mais la réponse rendue la perd dès
  que le juge s'améliore : avec le juge coder, +6 puis +2 sur le banc maison, +20 puis +3 sur MBPP+. Ce juge note le
  candidat sachant l'énoncé seul ; il gagne 9 à 11 problèmes sur « premier » avec les candidats ordinaires (123 →
  132, MBPP+ 100 → 111) et presque rien avec les candidats écrits avec contexte (131 → 134, MBPP+ 114 → 114).
- *Bruit* : spread1 à 11 candidats donne ici « premier » 87 et plafond 111, contre 95 et 119 à la section 1 (mêmes
  contextes, autres tirages). La réponse gloutonne, elle, ne dépend d'aucun tirage : 50 dans les deux passes.

## 6. MBPP+ à plus grande échelle : le gain vient de la recherche, et il reste une tendance

Deux mesures de plus, écrites avant leurs résultats. *Témoin apparié* : comme spread1, mais la fonction donnée à
chaque candidat est prise au hasard dans l'index (50 tirages, 19 min de carte). *Seconde centaine* de tirages
ordinaires (autre graine, 35 min de carte) pour comparer à 200 candidats ; elle n'a pas pu être tirée sur HumanEval+
avant la fin de la nuit. Problèmes réussis, plus haut = mieux.

| MBPP+ hors fuite (360) | « Premier » : recherche / hasard / sans contexte | Plafond : recherche / hasard / sans contexte | « Premier », recherche contre hasard (p) | « Premier », recherche contre sans contexte (p) |
|---|---|---|---|---|
| 11 candidats | 86 / 64 / 70 | 98 / 75 / 86 | 35 gagnés, 13 perdus (0,002) | 30 / 14 (0,02) |
| 26 candidats | 98 / 73 / 83 | 121 / 95 / 106 | 35 / 10 (0,0002) | 31 / 16 (0,04) |
| 51 candidats | 105 / 82 / 91 | 138 / 118 / 130 | 36 / 13 (0,001) | 33 / 19 (0,07) |

- **Verdicts fixés d'avance** : « la recherche fait mieux que le hasard à 51 candidats » : oui ; « un contexte au
  hasard suffit » : non. Une fonction sans rapport avec l'énoncé fait même plutôt perdre (82 contre 91 sans
  contexte ; 16 gagnés, 25 perdus, p = 0,21). Sur MBPP+ aussi, c'est donc ce qu'on trouve qui compte.

| MBPP+ (362) | « Premier » | Juge coder | Plafond |
|---|---|---|---|
| 101 ordinaires (fiche 52) | 100 | 111 | 148 |
| Les 101 de la seconde centaine, seuls | 101 | — | 151 |
| 201 ordinaires | 108 | 117 | 171 |
| 101 ordinaires + 101 avec contexte | 114 | **124** | **181** |

- **À 200 candidats, même sens et même taille qu'à 100, toujours pas établi** : 101 + 101 contre 201 ordinaires,
  plafond 22 gagnés, 12 perdus (p = 0,12) ; « premier » 10 contre 4 (p = 0,18) ; juge coder 14 contre 7 (p = 0,19).
- Doubler les tirages ordinaires fait passer le juge coder de 111 à 117 (11 gagnés, 5 perdus, p = 0,21) pour 35 min
  de carte ; les remplacer par 100 tirages avec contexte donne 124 pour 39 min. 124 sur 362 (34,3 %) est la plus
  haute valeur rendue par le système sur MBPP+ (fiche 52 : 115 ; fiche 53 : 116), sans que l'écart soit établi.
- Deux centaines de tirages ordinaires indépendantes donnent 100 et 101 pour « premier », 148 et 151 pour le
  plafond : à 101 candidats, le bruit de tirage est de quelques problèmes.

## Conclusion

- **Un expert qui n'a jamais appris à lire un contexte s'en sert quand même.** Sur le banc maison, sa réponse
  gloutonne passe de 35 à 50 problèmes (p = 0,049) et ses candidats contiennent plus de réponses justes à tous les
  nombres de tirages (à 100 candidats : 198 problèmes contre 182 ; union p = 0,03). Sur MBPP+, « premier » gagne 14 à
  17 problèmes de 11 à 101 candidats (somme des deux bancs : p de 0,01 à 0,14), et c'est la recherche qui porte ce
  gain (témoin : p = 0,001).
  Sur HumanEval+, rien.
- **Mais le système n'y gagne rien d'établi à 100 candidats.** Aucun des verdicts fixés d'avance pour les bancs
  publics n'est atteint ; avec le juge coder, l'avance tombe à +3 sur MBPP+ à 101 candidats (114 contre 111), +7 à
  202 (124 contre 117, p = 0,19), +2 sur le banc maison (134 contre 132).
- **Le goulot est le choix, pas la recherche.** Le banc maison a un candidat juste pour 198 problèmes et le système en
  rend 131 à 134. Ni une meilleure requête (même la solution cachée), ni un index plus grand (couverture inchangée de
  30 000 à 553 000 fonctions) n'y changent quoi que ce soit.
- **Coût** : presque nul sur MBPP+ et le banc maison (0,063 à 0,069 s de carte par réponse, contre 0,058 à 0,063 sans
  contexte) ; +33 % sur HumanEval+ (0,093 s contre 0,070), où il n'apporte rien.
- **Suite** : apprendre les voisins au lieu de les lire (fiche 57) ; deux experts au lieu d'un (fiche 56).

**Limites.** Une seule graine par configuration (deux pour spread1 à 11 candidats, qui montrent le bruit) ; recherche
par mots seulement ; expert jamais ajusté à écrire avec un contexte ; note du juge coder calculée sans le contexte ;
seconde centaine absente sur HumanEval+ ; les lectures à nombre égal de candidats, par proximité et par usage du
contexte ont été ajoutées après les premières mesures et sont données sans verdict ; index et banc maison viennent du
même jeu de dépôts publics (fichiers distincts).

**Reproduire.** La nuit entière : `bash docs/etudes/scripts/54/nuit.sh` (file `etapes.txt`, relue avant chaque
étape ; RTX 3060, 9 h 26 de carte pour les études 54 à 57). Une passe : depuis `trainer/`,
`python verifier.py mbpp --k 100 --batch 96 --dtype bfloat16 --max_new 256 --workers 4 --passing_only --retrieve 1
--spread --name verifier_mbpp_spread1_k100` (`--random_context` : témoin ; `--query`, `--index_size`, `--index` :
section 4 ; `--seed 1` : seconde centaine). Comparaisons, sans carte, dans `docs/etudes/scripts/54/` :
`comparer_rag.py`, `deux_unions.py`, `temoin_hasard.py`, `comparer_grand.py`, `temoin_grand.py`, `systeme_union.py`
(`noter` : 1 min de carte), `courbe_candidats.py`, `couverture.py`, `proximite.py`, `usage_du_contexte.py`. Choix datés :
`choix.txt`. Sorties : `out/evals/verifier_<banc>_<variante>.jsonl`, `*_comparaison_*.json`, `grand_comparaison_*.json`,
`systeme_union_*.json`, `temoin_grand_mbpp.json` ; MLflow : expérience `minimind-evolution`, runs du même nom.
