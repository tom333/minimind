# 66 — Le creux optimisé : trois leviers chronométrés, puis remesure de P2a

**Résultat.** Gain net : le creux à 20 experts passe de 3 380 à 5 620 tokens/s (×1,66) et franchit le seuil de 5 000.
Il coûte désormais 2,0 fois le dense par token, contre 3,2 fois dans l'étude 65 ; la fiche 64 estimait 2 fois.
- Trois leviers ont joué, sans effet mesurable sur la loss après 40 mises à jour :
  - AdamW des experts en C, qui rend le verrou de Python : −1,64 s par mise à jour ;
  - blocs compilés en entier : −0,43 s ;
  - produits des experts en int8 : −0,18 s.
- Après 40 mises à jour, la val_loss est la même qu'à l'étude 65 : 1,0766 contre 1,0765, pour un bruit entre graines de
  0,012. Si tôt, cela ne prouve pas que les leviers n'ont aucun effet sur l'apprentissage.
- Par la règle écrite d'avance, le creux à 20 experts va en P2b, le test d'apprentissage de 4 h, qui reste à
  programmer.

**Question.** Le 9 décembre, après P2a (fiche 65 : 3 380 tokens/s à 20 experts, sous le seuil de 5 000), l'utilisateur
demande : « pourquoi ne pas commencer par corriger le verrou ? et optimiser tout ce qui peut l'être ? ».
- On accélère le creux sans toucher à ce qu'il apprend : ni le lr, ni la capacité, ni alpha. Seul le levier 2 change
  la précision des produits des experts, comme l'int8 l'a fait pour le cœur (fiche 31).
- On remesure ensuite P2a avec le même protocole et le même seuil. C'est une remesure décidée après le résultat, notée
  comme telle.

**Protocole.** Règles écrites avant toute mesure : `docs/etudes/scripts/66/choix.txt`, 15:07. Trois ajouts :
- 17:06, avant tout résultat sur la carte : tolérance ×1,25 du test int8, test du levier 3, script de chronométrage ;
- 18:07, après un premier résultat : le test du levier 3 échouait à cause du routage (section 3) ; il compare désormais
  les blocs compilés au montage de P2a, avec un seul expert ;
- 18:09, avant tout chronométrage : la remesure prend la configuration la plus rapide des cinq chronométrées dont le
  pic de la carte reste sous 10 Gio.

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

## Conclusion

Le creux à 20 experts tient la vitesse que la fiche 64 prévoyait : deux fois le coût du dense par token. Le défaut du
verrou de Python en expliquait la plus grande part ; les blocs compilés et l'int8 ont fait le reste. La règle de
l'étude 65 s'applique désormais à P2b, inchangée :
- 1 h 30 de calcul pour le creux, 2 h 30 pour le dense, sur du code jamais lu ;
- GO si la val_loss finale du creux est au plus celle du dense (bruit 0,012).

Aux débits mesurés, le creux lira ~30M tokens contre ~100M pour le dense. Il devra donc apprendre ~3,3 fois plus par
token pour passer. Ce n'est pas une prédiction, seulement l'échelle de ce que P2b demande.

**Limites.**
- Les chronométrages des leviers synchronisent la carte entre les phases : ils décomposent, ils ne remplacent pas P2a.
- Le banc du levier 1 tourne sur 2 blocs, ramené à 18. Sur la carte, AdamW prend 1,37 à 1,53 s dans son fil, contre
  1,24 s au banc : le fil principal et les copies se disputent le processeur et la mémoire.
- Le levier 2 change la précision des produits. Son effet sur l'apprentissage n'est mesuré que par le test des écarts
  et par la val_loss après 40 mises à jour (inchangée). Au-delà, c'est le rôle de P2b.
- La remesure de P2a est décidée après le résultat de l'étude 65 : un franchissement du seuil vaut pour ce montage, pas
  pour celui de l'étude 65.

**Coût.**
- Carte : ~26 min, soit ~4 min de tests en échec et de corrections, 8 min de tests et de chronométrages des leviers,
  13 min pour P2a et 1 min pour les écarts int8.
- Processeur : ~1 min pour le banc du levier 1.
- La carte a été prise par LocalAI de 15:10 à 18:02 : environ 3 h d'attente.

**Reproduire.** Depuis la racine :
1. `CUDA_VISIBLE_DEVICES='' python docs/etudes/scripts/66/adamw_cpu.py SORTIE.json` (levier 1, sans la carte)
2. `python -m pytest tests/test_creux.py`
3. `FIN=hhmm bash docs/etudes/scripts/66/lancer_leviers.sh`, puis
   `python docs/etudes/scripts/66/bilan_leviers.py out/evals/etude66_leviers.json`
4. `python docs/etudes/scripts/66/precision_int8.py out/evals/etude66_precision_int8.json`
5. `FIN=hhmm CREUX="--recompute 18 --expert_compile blocs --expert_int8 1" bash docs/etudes/scripts/66/lancer_p2a.sh`,
   qui écrit le bilan dans `out/evals/etude66_p2a.json`.

Options ajoutées au trainer : `--expert_int8` et `--expert_compile`. MLflow, expérience minimind-bench-debit :
- etude66-adamw-cpu : banc du levier 1 ;
- etude66-leviers-bilan : chronométrages et choix ;
- etude66-precision-int8 : écarts int8 ;
- etude66-p2a-creux20, etude66-p2a-creux10, etude66-p2a-dense et etude66-p2a-bilan : la remesure.
