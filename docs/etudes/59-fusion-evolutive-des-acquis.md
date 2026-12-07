# 59 — Fusion évolutive des acquis, et premières marches vers les vrais cas

**Question.** Les fiches 49 à 51 ont fait évoluer des copies de l'expert code 250M dans des niches de tâches (écrire,
compléter, corriger, prédire), chacune apprenant de ses propres succès. La fiche 58 a montré que ces acquis sont réels
sur du vrai code de dépôt jamais lu (banc maison), sans passer aux bancs d'exercices. Reste le cœur d'un algorithme
génétique, jamais lancé (`trainer/fusion.py`, écrit à la fiche 51) : croiser ces acquis. Un génome qui dose l'acquis
de chaque lignée, couche par couche, sélectionné sur le mélange de tâches du corpus, fait-il mieux que chacun de ses
parents ?

Le même jour, l'utilisateur précise son but : « un logiciel complet, ou une analyse data ... des vrais cas
quotidiens », pas écrire une fonction. Trois pièces sont construites à côté pour s'en approcher (accord : « go pour
les 3 ») : DS-1000 comme repère d'analyse de données réelle, une marche « une fonction dans un vrai module », une
niche de tâches data générées par programme.

**Protocole** (écrit avant toute mesure : `docs/etudes/scripts/59/choix.txt`, avec deux ajouts datés).
- *Acquis* : les 8 lignées de la fiche 50 (δ = poids de la lignée − poids de l'ancêtre). *Génome* : un coefficient
  par acquis et par groupe de couches (8 × 19). *Enfant* : ancêtre + Σ coefficient × acquis (arithmétique des tâches
  par couche, Ilharco et al. 2023 ; recherche évolutive des coefficients inspirée d'Akiba et al. 2024, mais ce n'est
  pas leur méthode : ils emploient CMA-ES, population 4 + ⌊3 ln n⌋, notée sur un jeu fixe de 1 069 exemples, pendant
  1 000 essais ; ici, un algorithme génétique noté sur des lots neufs de 128 problèmes).
- *Population* : 64 génomes ; au départ l'ancêtre, chaque lignée seule, la moyenne et la somme des acquis, puis des
  génomes tirés autour de la moyenne ; élite de 8 ; croisement uniforme et mutation gaussienne (σ 0,1).
- *Sélection* : réponses gloutonnes sur un lot de 128 problèmes tirés à neuf à chaque génération dans une réserve de
  4 096 problèmes du corpus jamais vécus par les lignées ; note = part des problèmes entièrement justes, rapportée à
  l'ancêtre sur le même lot. Ni le banc maison ni les bancs publics ne choisissent rien.
- *Mesures* : note finale de `fusion.py` sur 1 024 problèmes tenus à part ; le meilleur génome écrit sur le banc
  maison, MBPP+ et HumanEval+ avec le protocole de la fiche 58 (réponse gloutonne et 10 tirages) ; bancs standards
  (`eval_bench.py`) ; DS-1000.
- *Verdicts fixés d'avance* (test du signe bilatéral sur les problèmes discordants, p < 0,05) : V1 « la fusion
  dépasse la meilleure lignée » (banc maison, « premier » à 11 candidats, contre corriger 2 : 100 sur 600 à la fiche
  58) ; V2 « la fusion dépasse l'expert » (même mesure, 73 sur 600). Bancs publics : garde.

## 1. La fusion

14 générations en 233 minutes de carte (RTX 3060, bfloat16) ; 64 génomes notés par génération.

*Trajectoire.* Avance du meilleur génome d'une génération sur l'ancêtre, mesurée sur le lot neuf de la génération
suivante, donc sans biais de sélection (points de problèmes entièrement justes, plus haut = mieux ; écart type d'une
note sur un lot : ±3 points) :

| Génération | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Avance sur l'ancêtre | +10,2 | +7,8 | +19,5 | +21,1 | +16,4 | +15,6 | +15,6 | +15,6 | +18,0 | +8,6 | +8,6 | +14,1 | +18,0 |

- Le palier est atteint dès la génération 3 (67 minutes) ; ensuite, rien ne monte au-delà du bruit des lots. La
  diversité des gènes ne baisse pas (0,18 au départ, 0,27 à la fin) : la population n'a pas convergé.
- *Lecture après coup, sans verdict* (`docs/etudes/scripts/59/bruit_selection.py`, 7 décembre ; run MLflow
  `fusion_bruit_selection`). À la génération 0, les deux lignées « corriger » seules sont en tête (+12,5 points sur
  l'ancêtre chacune, rangs 1 et 2 sur 64) ; le meilleur des générations 1 et 2 est encore surtout corriger 2, puis un
  mélange des deux « corriger » avec un peu de « prédire ». Pour les élites choisies aux générations 0 à 2, le classement
  sur le lot qui les a choisies prédit le classement sur le lot suivant (corrélation +0,57 sur 24 élites, p = 0,004 par
  permutation) ; pour celles des générations 3 à 12, plus du tout (+0,07 sur 80 élites, p = 0,50). Les génomes de la
  population diffèrent alors moins que le bruit d'un lot de 128 problèmes : la sélection tire au sort. Avec la note
  finale (27,9 % contre 26,9 % pour corriger 2 seule, présente dès le départ), le travail utile de la sélection tient
  dans le choix des acquis « corriger » ; la montée du tableau jusqu'à la génération 3 doit beaucoup à l'effet des
  lots. La diversité qui monte s'accorde avec une dérive des gènes que la sélection ne voit plus, pas avec une
  exploration utile. Correction du même jour, après lecture de la littérature : une population plus grande aiderait si
  le parent suivant était la moyenne de nombreux génomes choisis, comme dans les stratégies d'évolution (Arnold et
  Beyer : agrandir la population vaut mieux que réévaluer, pour une part de sélection bien réglée) ; dans ce schéma,
  qui recopie les meilleurs, elle ajoute surtout des candidats chanceux.

*Note finale* sur les 1 024 problèmes tenus à part (entièrement justes en %, plus haut = mieux ; écart type ±1,4
point sur le total) :

| Modèle | Tout | compléter | corriger | écrire | prédire |
|---|---|---|---|---|---|
| Ancêtre (expert code 250M) | 14,6 | 15,5 | 7,1 | 5,9 | 28,6 |
| Moyenne des 8 acquis | 19,9 | **20,2** | 13,3 | 11,8 | 33,3 |
| Meilleure lignée seule de la colonne | 26,9 (corriger 2) | 18,9 (prédire 3) | **49,4** (corriger 2) | 11,4 (corriger 2) | **37,3** (prédire 3) |
| **Fusion** (meilleur génome) | **27,9** | 18,9 | 46,3 | **14,1** | 31,5 |

- Face à l'ancêtre : +13,3 points, très au-delà du bruit. Face à la meilleure lignée seule : +1,0 point, dans le
  bruit. La fusion est un généraliste : meilleure en écrire (+2,7 points), moins bonne que les spécialistes en
  corriger (−3,1) et en prédire (−5,8).
- Le génome retenu puise surtout dans les deux acquis « corriger » (coefficient moyen 0,56 et 0,40 ; jusqu'à 1,81
  pour un groupe de couches), puis « prédire » (0,22 et 0,18) ; presque rien d'« écrire » et de « compléter » (0,08
  à 0,17). Somme des coefficients moyens : 1,81.

## 2. Verdicts, et garde

Banc maison (600 problèmes de fonctions de dépôt jamais lues), réponse gloutonne et 10 tirages par modèle, candidats
vérifiés sur les exemples de l'énoncé (protocole de la fiche 58). Problèmes réussis, plus haut = mieux ; bruit
d'environ ±7 sur 600 :

| Modèle | glouton | premier 11 | plafond 11 |
|---|---|---|---|
| Expert | 35 | 73 | 95 |
| Écrire 4 | 46 | 93 | 113 |
| Prédire 7 | 45 | 93 | 115 |
| Corriger 2 | 43 | **100** | 118 |
| **Fusion** | **46** | 94 | **119** |

- **V1, « la fusion dépasse la meilleure lignée » : non.** 94 contre 100 ; 27 problèmes gagnés, 33 perdus,
  p = 0,52 : dans le bruit, un peu en dessous.
- **V2, « la fusion dépasse l'expert » : oui.** 94 contre 73 ; 50 gagnés, 29 perdus, p = 0,024.
- *Contrôle fait après coup, sans verdict* (`controle_niches.py`) : 24 problèmes du banc ont le même corps qu'une
  fonction d'où viennent les tâches des niches. Sans eux (576 problèmes) : fusion 92, expert 70 (50 gagnés, 28
  perdus, p = 0,017), corriger 2 98 (27 gagnés, 33 perdus) : rien ne change.

*Garde, bancs publics* (problèmes réussis, plus haut = mieux) :

| Modèle | MBPP+ glouton | MBPP+ premier 11 | MBPP+ plafond 11 | HumanEval+ glouton | HumanEval+ premier 11 | HumanEval+ plafond 11 |
|---|---|---|---|---|---|---|
| Expert | **40** | **71** | 87 | **8** | 12 | **15** |
| Corriger 2 | 35 | 65 | 77 | 4 | 12 | **15** |
| Prédire 7 | 33 | 70 | **90** | 5 | 11 | 14 |
| Écrire 4 | 36 | 67 | 79 | 2 | 5 | 7 |
| **Fusion** | 26 | 60 | 69 | 5 | 12 | 13 |

- Garde fixée d'avance (« premier 11 », bancs réunis, fusion contre expert) : 23 gagnés, 34 perdus, p = 0,18 : pas
  de recul significatif.
- Lecture hors verdict : sur MBPP+, la fusion est la plus basse de tous les modèles ; sa réponse gloutonne recule
  nettement face à l'expert (26 contre 40 ; 8 gagnés, 22 perdus, p = 0,016), son plafond aussi (69 contre 87,
  p = 0,018). L'acquis de la fusion est propre aux fonctions de dépôt, comme celui des lignées (fiche 58), et il
  coûte davantage sur les exercices.

*Bancs standards* (`eval_bench.py`, plus haut = mieux ; hasard 0,25 sauf piqa 0,50 et xnli 0,33) :

| Tâche | SmolLM2-135M | SmolLM2-360M | Expert | Fusion |
|---|---|---|---|---|
| hellaswag | 0,432 | 0,563 | 0,286 | 0,285 |
| arc_easy | 0,587 | 0,679 | 0,304 | 0,309 |
| piqa | 0,686 | 0,721 | 0,532 | 0,532 |
| sciq | 0,786 | 0,865 | 0,605 | 0,618 |
| belebele (anglais) | 0,249 | 0,262 | 0,223 | 0,239 |
| french_bench_hellaswag | 0,291 | 0,318 | 0,282 | 0,277 |
| xnli_fr | 0,353 | 0,371 | 0,349 | 0,336 |

- La fusion égale l'expert (tous les écarts sous 1,3 écart type) ; tous deux restent loin des généralistes publics,
  ce qui est attendu d'un expert du code de 250M.

## 3. Vers l'analyse de données : DS-1000

DS-1000 (Lai et al. 2022, questions Stack Overflow avec leurs tests ; 439 problèmes pandas et numpy dont la solution
de référence passe dans notre bac à sable), réponse gloutonne et 10 tirages par modèle, 256 tokens (plus haut =
mieux ; aucun repère public mesuré à notre taille, l'article rapporte des scores à deux chiffres pour Codex, de
plusieurs milliards de paramètres) :

| Modèle | glouton juste | plafond 11 (un candidat juste) | tirage juste (pass@1 estimé) |
|---|---|---|---|
| Expert | 0 | 0 | 0,00 % |
| Fusion | 0 | 1 | 0,02 % |
| Corriger 2 | 0 | 1 | 0,02 % |

- Plancher pour les trois modèles : DS-1000 ne départage rien à cette taille. Le modèle ne suit pas le format : il
  recopie l'en-tête du problème (imports, données d'exemple) ou écrit une petite fonction, sans jamais remplir la
  variable `result` qu'attend le test. L'écart est d'abord de format, puis de capacité. C'est le repère de départ
  de l'analyse de données réelle ; la niche de tâches data générées par programme (`corpus/donnees.py`, 4 000 tâches
  au format `def nom(df):`) est la marche intermédiaire.
- L'écriture a pris 30 minutes de carte par modèle : énoncés longs (375 tokens en médiane, jusqu'à 2 125), et lots
  réduits par la mémoire des scores d'attention (section 4). La lecture du banc « module » et l'étalonnage de la
  niche data, prévus ensuite, n'ont pas démarré avant 15 h 45 (la carte sert à un autre projet après 17 h) : ils
  passent à la prochaine session (section 5).

## 4. Un fichier complet, et lire loin

Le même jour, l'utilisateur précise encore : « Le modèle doit pouvoir travailler sur un fichier complet. Là, on ne
fait que de la création. Sur un vrai cas, il doit pouvoir analyser plusieurs fichiers pour corriger un bug par
exemple » ; puis « pas de réentraînement classique. on reste sur l'amélioration en algorithme génétique. il faut
également une taille de contexte suffisante pour l'usage » (8 192 tokens d'abord, bien plus à terme ; l'apprentissage
sur ses réussites est gardé). Deux terrains sont construits sur le processeur, sans carte et sans aucun modèle.

*Corriger un bogue dans un fichier complet* (`corpus/bogues.py`). Un vrai fichier autonome du corpus local (jusqu'à
30 000 caractères) ; un bogue d'un token est injecté à sa place dans une fonction appelée par d'autres (les
substitutions de la niche « corriger » : opérateur, comparaison, and/or, True/False, min/max, entier ± 1) ; le
modèle lit le fichier entier et le rapport d'un test qui échoue, au format de la niche, puis écrit la fonction juste.
*Marche 1* : le test qui échoue appelle la fonction boguée, l'énoncé finit par sa signature. *Marche 2* : il appelle
une fonction qui s'en sert ; l'énoncé finit par `def` et le modèle doit trouver le coupable. Tests cachés : ceux de
la marche « module » (comportement du code d'origine, appels de la fonction et de ses appelants qui en dépendent ;
médiane 46 par tâche). Contre-épreuve : la solution d'origine, écrite à la suite de l'énoncé, passe tous les tests
deux fois dans les conditions de la notation (2 % des tâches écartées) ; recopier la version boguée n'est jamais
entièrement juste.

| Jeu | Tâches | marche 1 | marche 2 | énoncé ≤ 1 792 tokens | 1 793 à 4 096 | 4 097 à 7 680 | bogue à plus de 2 048 tokens de la fin | dépôts |
|---|---|---|---|---|---|---|---|---|
| Banc (fichiers 80-239) | 1 442 | 969 | 473 | 924 | 372 | 146 | 202 | 912 |
| Niche (fichiers 0-79) | 827 | 563 | 264 | 552 | 196 | 79 | 107 | 547 |

*Lire loin* (`corpus/lire_loin.py`). Les 8 192 premiers tokens de vrais fichiers Python plus longs ; sont notés les
noms propres au fichier écrits dans les 1 024 derniers tokens, quand ils apparaissent dans le code au-dessus de la
fenêtre des 2 048 derniers tokens (la longueur d'entraînement de l'expert) et nulle part dans cette fenêtre, ni dans
le code, ni dans une chaîne, ni dans un commentaire. Les noms présents dans plus de 1 % des extraits (append, text…)
ne comptent pas : ils se devinent sans contexte. Mesure prévue : perte moyenne sur ces tokens, contexte entier contre
les 2 048 derniers tokens seuls (plus bas = mieux) : un signal continu, là où un taux de réussite serait d'abord nul.
Sélection : 600 extraits (sur 32 169 trouvés dans les fichiers 0-79) ; mesure : 281 extraits (fichiers 80-89) ;
médiane 39 et 41 tokens notés par extrait.

*Hygiène des bancs* (`deja_vus.py`). Du code est recopié d'un dépôt à l'autre : 199 tâches « bogues » sur 1 641
(12,1 %), 65 tâches « module » sur 577 (11,3 %) et 19 extraits « lire loin » sur 300 (6,3 %) ont leur fonction, ou
leurs 2 000 premiers caractères, à l'identique dans les fichiers d'entraînement 0-79. Ils sont retirés des bancs
« bogues » et « lire loin », jamais mesurés ; le banc « module », déjà au programme, est lu à part sur ses tâches
jamais vues. La relecture du code (contrôle de simplicité avant commit) a trouvé quatre défauts, tous corrigés avant
les constructions finales, dont un qui touchait des tâches déjà construites : le corps des tâches « module » collait
à leur signature, du code invalide pour l'apprentissage sur ses réussites (302 lignes sur 340 ; 0 après correction).

*Mémoire de l'attention à 8 192 tokens.* Les passes avant sans cache (perte de « lire loin ») passent par
`scaled_dot_product_attention`, qui ne garde pas la matrice des scores : 8 192 tokens tiennent. L'écriture
(`evolution.write`) garde au contraire les scores en float32 : à 8 192 tokens, environ 2,1 Go par couche et par
séquence, donc une séquence à la fois. Au-delà de 8 192 tokens, il faudra faire passer l'écriture par le même calcul
(un changement de code, sans réentraînement).

*Écriture par lots sans la matrice des scores* (fait le jour même, avec l'accord de l'utilisateur : « go »). Le
chemin d'attention de l'écriture passe désormais par `scaled_dot_product_attention`, avec les mêmes masques ; le lot
est borné en tokens (lot × (énoncé + écriture)) et non plus en paires (DS-1000 : 49 séquences par lot à 734 tokens
au lieu de 11, 20 au lieu d'une à 2 125). Contrôles sur le processeur, en float32 : cache réservé égal au cache
ordinaire à 10⁻⁵ près, suite de tests entière (116 réussis), et l'expert écrit le même texte qu'avant sur 8 énoncés
DS-1000 et « bogues » de 85 à 2 400 tokens (8 sur 8). La passe DS-1000 de la section 3 s'est faite entièrement avec
l'ancien chemin ; le gain sur la carte est mesuré à la section 5.

## 5. Étape 1 (8 décembre) : un module, des données, la nouvelle écriture

Les trois passes reportées (accord : « oui, ajoute l'étape 1 »), mêmes options que prévu ; elles servent aussi à la
règle d'adoption de la fiche 61. La nuit du 7 au 8 décembre, toutes les écritures ont planté sur la carte : la sortie
de `scaled_dot_product_attention` y est rangée autrement en mémoire que sur le processeur, et `.view` la refusait
(correction `748fa0f`, avec un test qui reproduit cette disposition sur le processeur ; contrôle sur la carte :
l'expert écrit le même texte par lots de 3 et un par un, 6 énoncés sur 6). Le matin, la notation est tombée sur un
docstring que doctest refuse dans un fichier du banc « bogues » (`51e4761` ; notation vérifiée avec les 518 solutions
d'origine : 518 justes). Relance après la veille matinale (« lance après la veille matinale »), 37 min de carte.

*Une fonction dans un vrai module* (100 premiers problèmes, fichiers 80 à 239 jamais lus ; réponse gloutonne et 10
tirages ; problèmes entièrement justes sur les tests cachés, plus haut = mieux ; aucun repère public) :

| Modèle | Glouton | « Premier » à 11 | Plafond 11 | Un candidat passe les exemples |
|---|---|---|---|---|
| Expert | 8 | 13 | 16 | 34 |
| Fusion | 4 | 8 | 11 | 31 |

Face à face, fusion contre expert : glouton 2 gagnés, 6 perdus (p = 0,29) ; « premier » à 11 : 2 et 7 (p = 0,18). Sans
les 10 problèmes dont la fonction a été vue à l'entraînement : « premier » à 11, 13 contre 7 (1 et 7, p = 0,070).

*Niche « données »* (200 premières tâches, réponse gloutonne et 4 tirages ; tâches entièrement justes, plus haut =
mieux) : expert 3 en glouton, 5 avec l'un des 5 candidats (2,5 %) ; fusion 0 et 5 (face à face « un des 5 » : 2 et 2,
p = 1). Note moyenne du glouton (part des tests passés) : 2,8 % contre 0,2 %. Par domaine, les réussites de l'expert
viennent de « inventory » (2 sur 33) et « sales » (1 sur 20) ; ailleurs, rien. Une niche « données » qui apprendrait de
ses succès en aurait 5 sur 200 au départ : de quoi démarrer, lentement.

*Nouvelle écriture sur DS-1000* (`sdpa_ds1000.py`, expert, mêmes 439 problèmes, glouton et 10 tirages) : 8,1 min de
carte contre 30,7 avec l'ancien chemin (plus bas = mieux : 3,8 fois plus rapide). 387 réponses gloutonnes sur 439
identiques ; les autres diffèrent par l'arrondi (scores en bfloat16 au lieu de float32). Notes inchangées, au
plancher : 0 glouton juste ; plafond 11 : 1 contre 0.

- *Lecture sans verdict* : toutes les lectures d'écriture penchent contre la fusion (module, données, et MBPP+
  glouton à la section 2), sans qu'aucune ne franchisse le seuil. La fusion gagne en correction ce qu'elle semble
  perdre en écriture ; « pas de recul significatif » ne prouve pas l'égalité.
- *Adoption* (règle fixée d'avance, fiche 61) : aucun recul significatif sur le module ni sur les données, donc la
  fusion devient le point de départ des études suivantes ; l'expert reste le repère.

## Conclusion

- **Croiser les acquis rattrape la meilleure lignée sans la dépasser.** La fusion évolutive des huit lignées (fiche
  50) double presque la réussite de l'ancêtre (27,9 % contre 14,6 % sur 1 024 problèmes tenus à part) et bat
  l'expert sur le banc maison (V2 : 94 contre 73, p = 0,024), mais ne fait pas mieux que la lignée corriger 2 seule
  (V1 : 94 contre 100, p = 0,52). Le palier est atteint dès la troisième génération : avec ces acquis, la
  recombinaison n'apporte pas de capacité nouvelle, elle compose un généraliste. Lu après coup, la sélection ne voit
  plus de différence entre génomes après la génération 2 (corrélation +0,07 d'un lot à l'autre) : au-delà du choix des
  acquis « corriger », il faudrait une note bien moins bruitée pour départager les mélanges.
- **Le coût sur les exercices grandit** : MBPP+ glouton 26 contre 40 pour l'expert (p = 0,016), le plus bas de tous
  les modèles ; la garde fixée d'avance (« premier » à 11, bancs réunis) reste dans le bruit (p = 0,18).
- **L'analyse de données réelle part de zéro** : DS-1000 à 0 pour les trois modèles, faute d'abord de suivre le
  format.
- **Les marches vers les vrais cas sont étalonnées** (section 5) : une fonction dans un vrai module, 13 % pour
  l'expert (« premier » à 11) ; tâches data générées, 2,5 % (un des 5) ; la fusion est derrière sur les deux, sans
  écart significatif, et devient malgré tout le point de départ selon la règle fixée d'avance (fiche 61).
- **Terrains prêts pour la suite** (accord de l'utilisateur : fichier complet, contexte suffisant, évolution seule) :
  corriger un bogue dans un fichier complet (1 442 tâches de banc, 827 de niche, dont 202 et 107 avec le bogue à plus
  de 2 048 tokens de la fin), « lire loin » (600 et 281 extraits de 8 192 tokens), bancs nettoyés du code déjà vu à
  l'entraînement, et écriture par lots sans la matrice des scores.

**Limites.** Une seule fusion (une graine, 14 générations) ; acquis des seules lignées de la fiche 50 ; le banc
maison et les bancs publics sont écrits avec 11 candidats ; DS-1000 en plancher ne compare rien ; les contrôles
sur le code déjà vu ne voient que les copies exactes (pas les copies retouchées) ; 100 problèmes de module et 200
tâches de données donnent peu de cas discordants.

**Reproduire.** Depuis `trainer/` : `bash ../docs/etudes/scripts/59/lancer.sh` (fusion 3,7 h puis mesures, RTX 3060),
`bash ../docs/etudes/scripts/59/lancer_ds1000.sh` ; puis, depuis la racine, `python docs/etudes/scripts/59/controle_niches.py` ;
étape 1 : `FIN=1700 bash docs/etudes/scripts/59/lancer_etape1.sh`.
Terrains : `python -m corpus.bogues banc` et `taches`, `python -m corpus.lire_loin --files 80-89 --count 300` et
`--files 0-79 --count 600`, puis `python docs/etudes/scripts/59/deja_vus.py --filtrer`. Règles écrites avant les
mesures : `docs/etudes/scripts/59/choix.txt`. Sorties : `out/evolution/fusion_s1*`, `out/evals/fusion_bilan.json`,
`fusion_controle_niches.json`, `ds1000_<modèle>.json`, `bench_fusion_s1.json`, `out/analyses/59/deja_vus.json` ;
MLflow : expérience `minimind-evolution`, runs `fusion_s1`, `verifier_<banc>_fusion`, `fusion_bilan`,
`fusion_controle_niches`, `ds1000_<modèle>`, `deja_vus`, `etalonnage_donnees_<modèle>`, `verifier_modules_<modèle>`,
`modules_bilan`, `ds1000_expert_sdpa`, `ds1000_sdpa`.
