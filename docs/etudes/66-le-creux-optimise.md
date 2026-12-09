# 66 — Le creux optimisé : trois leviers chronométrés, remesure de P2a, puis P2b

**Résultat.** Pas de gain sur le modèle : en P2b, le creux à 20 experts finit à 0,9736 de val_loss contre 0,9109 pour
le dense (plus bas = mieux, bruit 0,012). Verdict : NO-GO. Ses experts n'apportent presque rien : une fois éteints, la
loss ne monte que de 0,0004, et le creux vaut à peu près son cœur seul.
- Seule la vitesse a progressé. Le creux passe de 3 380 à 5 620 tokens/s (×1,66) et franchit le seuil de 5 000. Il
  coûte désormais 2,0 fois le dense par token, contre 3,2 fois dans l'étude 65 ; la fiche 64 estimait 2 fois.
  - AdamW des experts en C, qui rend le verrou de Python : −1,64 s par mise à jour ;
  - blocs compilés en entier : −0,43 s ;
  - produits des experts en int8 : −0,18 s ;
  - après 40 mises à jour, la val_loss reste celle de l'étude 65 : 1,0766 contre 1,0765.
- P2b suit la règle de l'étude 65, inchangée. Le creux lit 30M tokens en 1,44 h de calcul, le dense 99M en 2,44 h.
  L'écart final, +0,063, vaut cinq fois le bruit.
- Les experts ont pourtant bougé, mais de la taille d'un pas de bruit : chaque poids s'est déplacé de 0,012 en
  moyenne quadratique, contre ~0,015 pour un gradient de pur bruit avec AdamW et ~0,5 pour une direction suivie. Leurs
  gate/up, partis clones, ne se ressemblent plus qu'à 0,57 (cosinus), ce que donnent deux déplacements sans rapport
  entre eux de cette taille (0,59). Ce sont des lectures sans verdict.
- Une estimation faite pendant P2b était fausse : par la loi de la fiche 30, 70M tokens de plus ne valaient plus que
  ~0,006 de loss. Sur ce code, l'écart mesuré est dix fois plus grand (section 5).

**Question.** Le 9 décembre, après P2a (fiche 65 : 3 380 tokens/s à 20 experts, sous le seuil de 5 000), l'utilisateur
demande : « pourquoi ne pas commencer par corriger le verrou ? et optimiser tout ce qui peut l'être ? ».
- On accélère le creux sans toucher à ce qu'il apprend : ni le lr, ni la capacité, ni alpha. Seul le levier 2 change
  la précision des produits des experts, comme l'int8 l'a fait pour le cœur (fiche 31).
- On remesure ensuite P2a avec le même protocole et le même seuil. C'est une remesure décidée après le résultat, notée
  comme telle.
- Si le creux passe, P2b suit, par la règle de l'étude 65 : sur du code jamais lu, le creux finit-il au plus bas que le
  dense avec 60 % de son temps de calcul (1 h 30 contre 2 h 30) ?

**Protocole.** Règles écrites avant toute mesure : `docs/etudes/scripts/66/choix.txt`, 15:07. Sept ajouts :
- 17:06, avant tout résultat sur la carte : tolérance ×1,25 du test int8, test du levier 3, script de chronométrage ;
- 18:07, après un premier résultat : le test du levier 3 échouait à cause du routage (section 3) ; il compare désormais
  les blocs compilés au montage de P2a, avec un seul expert ;
- 18:09, avant tout chronométrage : la remesure prend la configuration la plus rapide des cinq chronométrées dont le
  pic de la carte reste sous 10 Gio ;
- 19:01, avant P2b : son montage et ses budgets, tirés de la remesure (section 4) ;
- 19:05, avant P2b, après relecture du lanceur : un run coupé par son garde-fou compte comme non fini, donc sans
  verdict ; l'intervalle des journaux divise celui des évaluations ; un run ne part que s'il peut finir avant 6:30 ;
- 19:48, avant tout résultat de P2b : lectures prévues sans verdict, et une limite connue par la fiche 30 (section 5) ;
- 21:36, avant la fin du creux : lectures sur ses poids sauvés. Deux évaluations intermédiaires étaient déjà écrites
  dans son journal, non lues.

Deux mesures sur les poids (pas par poids, directions des down) ont été ajoutées après ces lectures, hors de
choix.txt ; la section 5 les signale comme telles.

**Mesure.** Chaque levier est chronométré par `docs/etudes/scripts/66/debit.py` : 20 experts, une mise à jour de
20 480 tokens (micro-lot unique de 10 × 2 048), carte synchronisée entre les phases, médianes de 8 mises à jour.
La référence est la décomposition de l'étude 65, faite lors d'une autre séance. Le montage est le même ; le script de
l'étude 66 en dérive et relève en plus le pic de la carte.

## 1. Les leviers, un par un : de 5,96 à 3,71 s par mise à jour

| Montage (s par mise à jour) | Aller | Retour | Optimiseurs du cœur | Frontière | **Total** | Tokens/s | AdamW des experts, dans son fil | Pic de la carte |
|---|---|---|---|---|---|---|---|---|
| Étude 65 (référence) | 2,50 | 2,93 | 0,35 | 0,18 | **5,96** | 3 440 | 1,85 | 6,84 Gio |
| + levier 1 : AdamW en C | 0,97 | 2,86 | 0,35 | 0,14 | **4,32** | 4 740 | 1,53 | 6,85 Gio |
| + levier 3 : blocs compilés | 0,88 | 2,52 | 0,35 | 0,14 | **3,89** | 5 270 | 1,37 | 6,60 Gio |
| + levier 2 : produits int8 | 0,76 | 2,46 | 0,35 | 0,14 | **3,71** | 5 530 | 1,37 | 6,73 Gio |
| + levier 4 : 12 blocs recalculés au lieu de 18 | carte débordée au retour (10,0 Gio alloués) | | | | | | | |
| + levier 4 : 9 blocs recalculés | carte débordée à l'aller (10,4 Gio alloués) | | | | | | | |

Repères : plus bas = mieux pour les durées. Le seuil de P2a (5 000 tokens/s) correspond à 4,10 s par mise à jour.
Plafond de la règle pour la carte : 10 Gio alloués (12 Gio au total, ~0,9 Gio pris au repos par d'autres processus).
Le pic de l'étude 65 vient de P2a, pas de la décomposition.

**Levier 1 — AdamW des experts en C : le verrou de Python est rendu.** Gain : −1,64 s, le plus gros des trois.
- `model/creux_adamw.c` fait AdamW et la copie int8 d'une matrice d'experts en un passage, réparti en lignes sur
  OpenMP. gcc le compile au premier usage, avec un cache (`~/.cache/minimind`) indexé par le source et les options.
  Python l'appelle par `ctypes.CDLL`, qui rend le verrou pendant l'appel.
- Exactitude : identique au bit près au calcul float32 IEEE opération par opération, sur trois pas, avec une ligne nulle
  (`tests/test_creux.py::test_adamw_c_exact`). `-ffp-contract=off` interdit de fusionner multiplication et addition.
  La référence est numpy : la racine carrée de PyTorch 2.14 sur processeur s'écarte d'un ulp sur ~17 % des éléments.
- Banc sans la carte (`adamw_cpu.py`, 2 blocs de 20 experts, ramené à 18 blocs) :

| Noyau | s par mise à jour (18 blocs) | Vitesse gardée par une boucle Python du fil principal | Verdict |
|---|---|---|---|
| torch.compile (étude 65), 4 fils | 1,77 | 22 % | le défaut de la fiche 65 |
| **C, 4 fils** | **1,24** | **92 %** | retenu |
| C, 5 fils | 1,25 | 51 % | fil principal privé de cœur |
| C, 6 fils | 1,33 | 53 % | idem |

  Repères : 100 % = aucune gêne ; 76 % pendant des opérations ATen ordinaires (fiche 65). Plus haut = mieux.
- Sur la carte, l'excédent de l'aller disparaît : 2,50 → 0,97 s. La fiche 65 estimait le creux sans ce défaut à
  ~4,3 s et ~4 750 tokens/s ; on mesure 4,32 s et 4 740.

**Levier 3 — blocs compilés en entier.** Gain : −0,43 s, surtout au retour (−0,34 s).
- `compile_blocks` (`model/creux.py`) compile chaque bloc en entier : normes, résiduels, attention, FFN, routeur.
  Le graphe est coupé à la couche d'experts (`torch.compiler.disable`) : copies, flux CUDA et fonction autograd des
  experts restent hors des graphes.
- Exactitude (`test_blocs_compiles_identiques`, un seul expert, contre le montage de P2a) : loss identique, pire écart de
  gradient 1,24 % (tolérance 2 %).
- Avec un seul expert, la porte vaut toujours 1 : le test ne compare pas le routage. À 20 experts, la vérification se
  limite à la val_loss après 40 mises à jour (section 2).

**Levier 2 — produits int8 des experts.** Gain : −0,18 s (aller −0,12, retour −0,06), pour +0,12 Gio au pic.
- `_ExpertsInt8` passe les produits des experts, à l'aller comme au retour, sur les cœurs tenseurs int8, par les
  fonctions du cœur (`model/int8.py`) :
  - les poids int8 copiés sur la carte servent tels quels ;
  - au retour, l'échelle de chaque ligne de poids passe du côté du gradient ;
  - les gradients sont arrondis au hasard ;
  - les gradients des poids sont quantifiés par colonne.
- Exactitude (`test_experts_int8_aussi_precis_que_le_coeur`) : chaque écart au bfloat16 doit rester au plus 1,25 fois
  celui du FFN int8 du cœur, sur les mêmes poids et les mêmes entrées (`precision_int8.py`). Plus bas = mieux.

| Écart relatif au bfloat16 | Experts int8 | Cœur int8 (fiche 31) | Rapport | Verdict |
|---|---|---|---|---|
| Sortie | 2,48 % | 2,49 % | 0,99 | aussi précis |
| Gradient d'entrée | 3,71 % | 3,68 % | 1,01 | aussi précis |
| Gradient gate/up | 2,69 % | 2,73 % | 0,98 | aussi précis |
| Gradient down | 2,21 % | 2,18 % | 1,01 | aussi précis |

**Levier 4 — moins de blocs recalculés : impossible sous 10 Gio.** À 12 blocs, la carte déborde au retour avec 10,0 Gio
déjà alloués ; à 9 blocs, elle déborde à l'aller (10,4 Gio). Les 18 blocs restent recalculés. 15 blocs n'ont pas été
essayés : ce n'était pas l'une des cinq configurations fixées d'avance.

**Levier 5 — attente à la frontière : pas profilée.** Elle passe de 0,18 à 0,14 s avec le levier 1, sans autre
correction. Elle pèse 4 % de la mise à jour. Le profilage prévu par choix.txt n'a pas été fait : la carte n'a été libre
qu'à 18:02.

Choix par la règle de 18:09 : 18 blocs recalculés, blocs compilés, produits int8 (3,71 s, 6,73 Gio au pic).

## 2. Remesure de P2a : le creux à 20 experts passe le seuil

Même protocole que l'étude 65 : trois passes de 40 mises à jour de 20 480 tokens, débit entre la fin de la 10e et la
fin de la 40e (compilation exclue). Le dense est remesuré dans la même séance, avec les options de l'étude 65.

| Passe | Tokens/s | Étude 65 | Repère | Mémoire max de la carte | Mémoire centrale max | Verdict |
|---|---|---|---|---|---|---|
| Creux, 20 experts (1,805 Md d'experts) | **5 620** | 3 380 (×1,66) | seuil 5 000 (plus haut = mieux) | 6,72 Gio | 26,4 Go (plafond 32,2) | **au-dessus : P2b** |
| Creux, 10 experts (0,90 Md d'experts) | **5 890** | 4 090 (×1,44) | seuil 5 000 | 5,72 Gio | 14,7 Go | au-dessus ; la règle prend E = 20 d'abord |
| Dense, la Fusion en session | 11 060 | 10 820 (+2,2 %) | bruit d'une passe à l'autre ~3,7 % (fiche 65) | 5,84 Gio | 2,7 Go | sans règle, dans le bruit |

- Le creux coûte 2,0 fois (20 experts) et 1,9 fois (10 experts) le dense par token. Étude 65 : 3,2 et 2,6 fois.
- Le chronométrage annonçait 5 530 tokens/s pour la configuration retenue ; P2a mesure 5 620 (+1,6 %).
- Le routage reste équilibré, comme à l'étude 65. À la 40e mise à jour :
  - tokens en surnombre : 0,9 % (20 experts) et 0,5 % (10 experts) ;
  - expert le plus chargé : ×1,36 et ×1,26 la moyenne. À l'équilibre parfait : 0 % et ×1.
- Les val_loss après 40 mises à jour sont celles de l'étude 65 à 0,0001 près : 1,0766 (20 experts), 1,0781 (10 experts),
  1,0742 (dense). Le bruit entre graines vaut 0,012. Les leviers n'ont donc pas changé ce que le creux apprend si tôt ;
  ces chiffres ne disent rien de l'apprentissage au-delà.
- Une évaluation sur toute la validation prend 74 s au creux à 20 experts, contre 98 s à l'étude 65.
- La mémoire centrale baisse de 29,5 à 26,4 Go à 20 experts. La sauvegarde n'en fait plus de copie bfloat16 (corrigé
  après P2a de l'étude 65, voir les limites de la fiche 65).

## 3. Défauts trouvés en route

- **6 tests sur 9 échouaient sur la carte** (`cudaErrorHostMemoryAlreadyRegistered`, « Copy is larger than memobj
  size »).
  - Cause : la mémoire épinglée par `cudaHostRegister` n'était jamais rendue. Dès qu'un second creux naît dans le même
    processus, une adresse réutilisée est encore inscrite.
  - Correction : `weakref.finalize` appelle `cudaHostUnregister` quand le tenseur est libéré.
  - Le trainer ne crée qu'un creux par processus : P2a de l'étude 65 n'en a pas souffert.
- **Le test du levier 3 échouait** (jusqu'à 42 % d'écart de gradient) en comparant les blocs compilés au mode immédiat
  avec 4 experts.
  - Cause vérifiée : le routage top-1 change pour les tokens presque à égalité au moindre écart numérique (bloc 0 :
    1 token sur 64), quelle que soit la compilation.
  - Le test compare désormais au montage de P2a avec un seul expert (ajout de 18:07).
- **LocalAI a tenu la carte de 15:10 à 18:02.** Les tests et les chronométrages ont attendu ; le levier 1 a été mesuré
  sans la carte entre-temps.

## 4. P2b : NO-GO, le dense finit 0,063 plus bas

Règle de l'étude 65, inchangée (ajout de 19:01). Les deux runs partent de la Fusion et lisent le même code jamais lu,
dans le même ordre, avec la même graine et des lots de 20 480 tokens par mise à jour. Les budgets sont fixés en tokens,
tirés des débits de la remesure pour 1 h 30 et 2 h 30 de calcul. GO si la val_loss finale du creux est au plus celle
du dense. `lancer_p2b.sh` a tourné le 9 décembre : creux de 20:31 à 22:04, dense de 22:04 à 0:34.

| Run | Tokens | Mises à jour | Calcul | Tokens/s (remesure) | val_loss finale | Pic de la carte | Mémoire centrale max |
|---|---|---|---|---|---|---|---|
| Creux, 20 experts | 30,3M | 1 481 | 1,44 h | 5 840 (5 620) | **0,9736** | 6,72 Gio | 26,6 Go (plafond 32,2) |
| Dense, la Fusion | 99,5M | 4 858 | 2,44 h | 11 340 (11 060) | **0,9109** | 5,84 Gio | 2,9 Go |

Verdict : **NO-GO**. Le creux finit 0,0627 au-dessus du dense ; la règle demandait un écart d'au plus 0, et le bruit
vaut 0,012.

| val_loss (plus bas = mieux), à ~h de calcul | 0,48 | 0,97 | 1,45 | 1,95 | 2,44 |
|---|---|---|---|---|---|
| Creux | 1,1146 | 1,0255 | **0,9736** (fin) | | |
| Dense | 1,1070 | 1,0513 | 0,9895 | 0,9384 | **0,9109** (fin) |

- Les deux runs ont tourné plus vite qu'à la remesure (+4,0 % et +2,6 %). À tokens fixés, ils ont donc pris 1,44 h et
  2,44 h de calcul au lieu de 1,5 et 2,5. Les évaluations (267 s et 202 s) sont retirées de ce temps.
- Le routage reste équilibré : 0,3 % de tokens en surnombre, expert le plus chargé ×1,30 la moyenne (équilibre
  parfait : 0 % et ×1).
- Vers 1,45 h, le creux en fin de cosinus (0,9736) passe sous le dense au milieu du sien (0,9895). Ce point ne
  compare pas deux runs finis : le lr du dense n'était pas encore descendu. Et les experts n'y sont pour rien
  (section 5).
- Poids dans `out/etude66/p2b/` : `p2b-creux_1024.pth` (cœur et routeurs), `p2b-creux_1024_experts.pt` (experts,
  7,2 Go), `p2b-dense_1024.pth`.

## 5. Lectures sans verdict : des experts qui bougent, pour un apport négligeable

Ces lectures ne changent ni la règle ni le verdict.

**Prévues à 19:48, avant tout résultat de P2b.**
- **Experts éteints** (`experts_eteints.py`, 4 min de carte) : le down des experts est mis à zéro ; poids et
  validation sont les mêmes. Contrôle bon : avec ses experts, le creux rejoué redonne 0,97364, le 0,9736 du run à
  l'arrondi près (tolérance 0,002).

  | Creux final de P2b | val_loss (plus bas = mieux) |
  |---|---|
  | Avec ses experts | 0,9736 |
  | Experts éteints | 0,9741 |
  | Apport des experts | 0,0004 : négligeable face à l'écart de 0,063 au dense |

  L'écart de 0,0004 vient d'une mesure appariée (même modèle, mêmes données) : il est mesurable, mais petit. Le creux
  vaut à peu près son cœur seul ; ses 1,8 Md de paramètres d'experts n'ont presque rien ajouté en 1 481 mises à jour.
- **Gain depuis le départ**, compté depuis la remesure de P2a après 40 mises à jour : −0,103 pour le creux (1,0766 →
  0,9736) et −0,163 pour le dense (1,0742 → 0,9109). La Fusion n'a pas été mesurée avant toute mise à jour.
- **Pente du dense** : −0,0275 entre ses deux dernières évaluations (79,6M puis 99,5M tokens), plus de deux fois le
  bruit. Il progressait encore sur ce code ; une part de cette pente vient de la fin du cosinus.
- **Limite connue d'avance (fiche 30)** : un NO-GO serré n'aurait pas dit si la capacité ajoutée paie plus tard.
  Celui-ci n'est pas serré, et l'apport des experts est négligeable. Ce run ne dit pas s'ils paieraient au-delà de
  1 481 mises à jour.

**Prévues à 21:36, sur les poids sauvés** (`experts_poids.py`, processeur, ~1 min). L'hypothèse venait de la
fiche 30 : des experts partis clones (gate/up : une moitié du FFN, à 1 % de bruit près) et muets (down nul) démarrent
lentement.

| Mesure, par expert | Départ | Fin : moyenne (min–max) | Repère |
|---|---|---|---|
| Cosinus des gate/up entre experts partis de la même moitié | ≈ 1 | 0,57 (0,53–0,76 ; max au bloc 0) | deux déplacements sans rapport entre eux, de la taille mesurée : 0,59 |
| Déplacement des gate/up, rapporté à la norme de leur moitié d'origine | ~0,01 (bruit de départ) | 0,84 (0,52–0,90) | poids de départ petits : ~0,014 en moyenne quadratique |
| Voix : norme du down, rapportée à celle de la moitié correspondante du down partagé | 0 | 1,49 (1,20–1,59) | down partagé : ~0,008 par poids ; down d'un expert : 0,012 |

- L'hypothèse supposait des experts restés près de leur départ : ils ont bougé et pris de la voix. Mais ces trois
  mesures ne distinguent pas un apprentissage d'un déplacement au hasard.
  - Le cosinus de 0,57 est celui de deux déplacements sans rapport entre eux, de taille 0,84 : 1/(1 + 0,84²) = 0,59.
    Il dit que les experts ne bougent pas ensemble, rien de plus.
  - La voix dépasse 1 parce qu'un pas de bruit de 0,012 par poids dépasse les poids du down partagé (~0,008).
- L'ajout de 21:36 rapportait la voix au « down du FFN partagé » ; le script prend la moitié de ce down qui a la forme
  du down d'un expert.
- Non faite : la part de la sortie des experts dans celle du bloc, sur quelques fenêtres de validation. Elle demande de
  faire tourner le creux, et le script ne lit que les poids.

**Ajoutées après ces lectures, hors de choix.txt** (même script) : pourquoi des experts qui bougent n'apportent-ils
presque rien ?

| Mesure, par expert | Fin : moyenne (min–max) | Repères |
|---|---|---|
| Pas par poids des gate/up : moyenne quadratique de l'écart à leur moitié d'origine | 0,0120 (0,0083–0,0127) | pur bruit : ~0,015 ; direction suivie : ~0,5 |
| Pas par poids des down, depuis zéro | 0,0121 (0,0107–0,0126) | idem |
| Cosinus entre les down de deux experts | 0,0002 (0,0000–0,0004) | directions indépendantes : 0, écart type 0,0008 ; même direction : 1 |
| Cosinus entre le down d'un expert et la moitié correspondante du down partagé | 0,04 (0,01–0,05) | idem |

- Repères de pas : AdamW des experts, lr de pointe 6e-4 en cosinus jusqu'à 6e-5, 1 481 mises à jour. Un gradient de
  pur bruit déplace chaque poids d'environ la moyenne quadratique du lr fois la racine du nombre de mises à jour
  (3,8e-4 × 38,5) ; une direction suivie, de la somme des lr (0,49). Ce sont des ordres de grandeur.
- Les down des experts sont presque orthogonaux entre eux. Ils gardent une faible part alignée sur le down partagé :
  0,04, soit cinquante fois l'écart type du hasard, mais loin de 1.
- Ces repères ne prouvent pas que les experts n'ont appris que du bruit : dans tout entraînement, le déplacement d'un
  poids est surtout du bruit. Ils montrent que le déplacement des experts n'a pas la taille d'une direction suivie.
- Deux hypothèses, non mesurées :
  - chaque expert ne voit qu'environ 1 000 tokens par mise à jour (20 480 tokens répartis entre 20) ; AdamW donne à
    chaque poids un pas de l'ordre du lr quelle que soit la taille du gradient, et transforme ce bruit en pas pleins ;
  - la sortie de chaque expert est multipliée par la probabilité que lui donne le routeur ; si elle reste proche de
    1/20, le FFN partagé fait tout le travail.

**Correction d'une estimation faite pendant P2b, hors protocole.** En discutant des suites possibles, j'ai estimé par
la loi de la fiche 30 que 70M tokens de plus ne valaient plus que ~0,006 de loss, d'où l'argument « la taille pèse
plus que les tokens ». Mesuré : avec 69M tokens de plus et des lots de même taille, le dense finit 0,063 sous le creux,
qui vaut à peu près son cœur seul. C'est dix fois plus.
- L'erreur : l'estimation comptait les ~725M tokens déjà lus par la lignée de la Fusion. Or la loi a été ajustée en
  apprenant un seul corpus depuis zéro ; elle ne prédit pas ce que rapportent des fichiers neufs à un modèle déjà
  entraîné.
- Réserve : le cœur du creux a appris aux côtés des experts ; ce n'est pas tout à fait un dense de 30M tokens.

## Conclusion

Le creux à 20 experts tient la vitesse que la fiche 64 prévoyait : deux fois le coût du dense par token. Le défaut du
verrou de Python en expliquait la plus grande part ; les blocs compilés et l'int8 ont fait le reste.

Il n'apprend pas mieux pour autant. P2b donne un NO-GO net (+0,063, cinq fois le bruit), et ses 1,8 Md de paramètres
d'experts n'apportent presque rien en 1 481 mises à jour : éteints, la loss ne monte que de 0,0004. La fiche 30
laissait craindre des experts figés ; ils ont bougé, mais de la taille d'un pas de bruit d'AdamW, pas de celle d'une
direction suivie. Le prix payé pour eux, deux fois moins de tokens lus par seconde, est donc perdu. Sur ce code, ces tokens comptaient : le dense gagnait encore 0,0275 sur ses 20 derniers millions.

Tel que construit (experts clones, routage top-1, AdamW sur le processeur, ~1 000 tokens par expert et par mise à
jour), le creux ne paie pas. La suite reste à décider.

**Limites.**
- Les chronométrages des leviers synchronisent la carte entre les phases : ils décomposent, ils ne remplacent pas P2a.
- Le banc du levier 1 tourne sur 2 blocs, ramené à 18. Sur la carte, AdamW prend 1,37 à 1,53 s dans son fil, contre
  1,24 s au banc : le fil principal et les copies se disputent le processeur et la mémoire.
- Le levier 2 change la précision des produits. Son effet sur l'apprentissage n'est mesuré que par le test des écarts
  et par la val_loss après 40 mises à jour (inchangée). P2b ne l'isole pas : aucun creux bf16 n'a été entraîné aussi
  longtemps.
- La remesure de P2a est décidée après le résultat de l'étude 65 : un franchissement du seuil vaut pour ce montage, pas
  pour celui de l'étude 65.
- Le NO-GO de P2b vaut pour ce creux et ce budget : une graine, 1 481 mises à jour, experts clones, routage top-1 à
  capacité 1,25, AdamW des experts sur le processeur avec un pas de retard. Il ne dit rien d'une autre construction.
- Les repères de pas par poids sont des ordres de grandeur, calculés pour un gradient de bruit blanc. Les deux mesures
  ajoutées après les lectures de 21:36 ne figurent pas dans choix.txt.

**Coût.**
- Carte, leviers et remesure : ~26 min, soit ~4 min de tests en échec et de corrections, 8 min de tests et de
  chronométrages des leviers, 13 min pour P2a et 1 min pour les écarts int8.
- Carte, P2b : 4 h 03, évaluations comprises (creux 1 h 32, dense 2 h 31), puis 4 min pour les experts éteints.
- Processeur : ~1 min pour le banc du levier 1, ~1 min par lecture des poids (deux passages).
- La carte a été prise par LocalAI de 15:10 à 18:02 : environ 3 h d'attente.

**Reproduire.** Depuis la racine :
1. `CUDA_VISIBLE_DEVICES='' python docs/etudes/scripts/66/adamw_cpu.py SORTIE.json` (levier 1, sans la carte)
2. `python -m pytest tests/test_creux.py`
3. `FIN=hhmm bash docs/etudes/scripts/66/lancer_leviers.sh`, puis
   `python docs/etudes/scripts/66/bilan_leviers.py out/evals/etude66_leviers.json`
4. `python docs/etudes/scripts/66/precision_int8.py out/evals/etude66_precision_int8.json`
5. `FIN=hhmm CREUX="--recompute 18 --expert_compile blocs --expert_int8 1" bash docs/etudes/scripts/66/lancer_p2a.sh`,
   qui écrit le bilan dans `out/evals/etude66_p2a.json`.
6. `DEBUT=2030 FIN=0630 setsid nohup bash docs/etudes/scripts/66/lancer_p2b.sh > out/etude66/lancer_p2b.log 2>&1 < /dev/null &`
   (P2b), qui écrit le bilan dans `out/evals/etude66_p2b.json`.
7. `python docs/etudes/scripts/66/experts_eteints.py out/evals/etude66_p2b_experts_eteints.json`
8. `CUDA_VISIBLE_DEVICES='' python docs/etudes/scripts/66/experts_poids.py out/evals/etude66_p2b_experts_poids.json`

Options ajoutées au trainer : `--expert_int8` et `--expert_compile`. MLflow, expérience minimind-bench-debit :
- etude66-adamw-cpu : banc du levier 1 ;
- etude66-leviers-bilan : chronométrages et choix ;
- etude66-precision-int8 : écarts int8 ;
- etude66-p2a-creux20, etude66-p2a-creux10, etude66-p2a-dense et etude66-p2a-bilan : la remesure.

Expérience minimind-pretrain :
- etude66-p2b-creux, etude66-p2b-dense et etude66-p2b-bilan : P2b ;
- etude66-p2b-experts-eteints : experts éteints ;
- etude66-p2b-experts-poids : lectures des poids, en deux runs ; le second ajoute les pas par poids et les directions
  des down.
