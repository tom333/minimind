# 50 — Quatre niches de tâches pour l'évolution

**Question.** À la fiche 49, une population qui n'apprenait que d'une tâche (écrire un corps de fonction) et de ses
seuls succès a fini par n'écrire qu'une ligne, et ses bancs publics ont baissé. Varier les tâches varie-t-il les
apprentissages ? Quatre façons de travailler les mêmes fonctions réelles, toutes notées par Python, sans enseignant :
écrire, compléter, corriger, prédire. Chaque lignée vit dans une seule tâche (une niche). On mesure ce qu'elle gagne
dans sa tâche, ce qui passe aux trois autres et ce qui passe aux bancs publics. Ces acquis sont la matière de la
fusion évolutive qui suit. Repères (plus haut = mieux) : expert de départ 4,9 % sur HumanEval+ et 11,3 % sur MBPP+
(`trainer/banc_code.py`, float32), 10,7 % sur la moitié B de MBPP+ au banc de garde (bfloat16).

**Protocole** (`trainer/evolution.py population --evolving 0 --controls 8 --niches 1`, RTX 3060, bfloat16).
- *Tâches* (`corpus/taches.py`), construites sur les fonctions réelles de la fiche 48 :
  - écrire : signature, docstring d'origine (8 mots au moins) et un seul exemple → le corps, noté sur les quatre
    appels connus ;
  - compléter : le même énoncé et la première moitié du corps (4 lignes non vides au moins) → la suite ;
  - corriger : la fonction avec un bogue injecté (un token : opérateur, and/or, True/False, min/max, entier ±1),
    qui compile et fait échouer un appel, et le premier appel qui échoue → la fonction juste ;
  - prédire : la fonction et un de ses appels façon doctest → la valeur rendue.

  15 840 problèmes, 3 960 par tâche. Partage par fonction entière, homonymes et copies écartés : 1 024 tenus à part
  pour la note finale (238 à 276 par tâche), 4 096 en réserve pour le jugement, 9 413 à vivre.
- *Série* `niches_s1` : 8 lignées qui apprennent sans sélection, deux par tâche (places 0 à 3 puis 4 à 7 : écrire,
  compléter, corriger, prédire). À chaque génération, chaque lignée vit 192 problèmes de sa tâche, dont la moitié
  tirée parmi ceux qu'elle réussit parfois mais pas toujours. Elle en écrit 6 essais (température 0,8) et apprend ses
  corps justes distincts sur les problèmes où elle hésite, sans blancs de fin et suivis de la fin du document, avec
  autant de fonctions d'auteur entières tirées de son lot (taux 5e-6). Puis les 8 lignées et l'expert de départ
  écrivent en glouton les mêmes 512 problèmes mêlés de la réserve, tirés à chaque génération. Note = part des appels
  réussis, par tâche. Garde : moitié B de MBPP+ (177 problèmes) pour les lignées 0 à 3, toutes les 3 générations,
  au journal seulement. 15 générations en 236 min, puis note finale sur les problèmes tenus à part.

## Résultats

### Sur les 1 024 problèmes tenus à part

Note par tâche, plus haut = mieux ; bruit de l'écart à l'expert de l'ordre de ±2 à 3 points (250 problèmes par
tâche environ). En gras : la tâche de la lignée.

| Lignée | Écrire | Compléter | Corriger | Prédire | Mêlé |
|---|---|---|---|---|---|
| Expert de départ | 17,1 | 29,4 | 30,6 | 28,3 | 26,3 |
| Écrire 0 | **16,5** | 28,2 | 31,0 | 28,6 | 26,1 |
| Écrire 4 | **20,3** | 32,2 | 31,1 | 26,4 | 27,4 |
| Compléter 1 | 11,0 | **16,8** | 31,9 | 27,9 | 22,1 |
| Compléter 5 | 8,4 | **9,9** | 31,0 | 26,8 | 19,3 |
| Corriger 2 | 21,5 | 33,2 | **63,6** | 28,3 | 36,5 |
| Corriger 6 | 19,7 | 35,3 | **63,2** | 29,0 | 36,7 |
| Prédire 3 | 19,9 | 33,6 | 30,2 | **37,3** | 30,3 |
| Prédire 7 | 21,6 | 33,1 | 31,8 | **37,3** | 31,0 |

- **Corriger** double sa note (30,6 → 63,4 en moyenne des deux lignées) et gagne un peu ailleurs : +3 à +6 en
  complétion, +3 à +4 en écriture.
- **Prédire** gagne 9 points dans sa tâche et autant que corriger ailleurs (+4 en complétion, +3 à +5 en écriture).
- **Écrire** ne gagne pas dans sa propre tâche (−0,6 et +3,2). Les meilleures notes d'écriture viennent des lignées
  prédire 7 (21,6) et corriger 2 (21,5).
- **Compléter** se détruit : −13 et −20 dans sa tâche, −6 et −9 en écriture.

### Au fil des générations

Écart à l'expert dans la tâche de la lignée, sur le lot de jugement de la génération (128 problèmes par tâche
environ, bruit ±3 points), pour les deux lignées de chaque niche ; part des essais entièrement justes pendant la vie.

| Génération | Écrire | Compléter | Corriger | Prédire | Essais justes |
|---|---|---|---|---|---|
| 0 | +1,7 / +3,4 | +8,5 / +6,0 | −0,7 / −1,8 | +1,8 / +0,9 | 9,8 % |
| 2 | +6,7 / −0,7 | −7,6 / −7,3 | +5,1 / +2,0 | +9,4 / +7,8 | 32,4 % |
| 5 | +4,9 / +8,7 | −7,6 / −16,9 | +15,8 / +15,8 | +9,4 / +7,0 | 39,5 % |
| 8 | +5,0 / +10,0 | −9,2 / −16,5 | +26,1 / +28,3 | +9,4 / +9,4 | 42,5 % |
| 11 | +7,4 / −2,0 | −18,2 / −22,7 | +22,2 / +26,6 | +14,1 / +14,1 | 39,7 % |
| 14 | +3,2 / +9,1 | −11,5 / −17,1 | +20,6 / +21,8 | +10,5 / +7,9 | 40,7 % |

Corriger monte jusqu'à la génération 8 puis plafonne entre +20 et +28. Prédire gagne 9 points dès la génération 1,
puis reste entre +5 et +14, sauf un creux à la génération 4 (+1 et +6). Écrire oscille de −4 à +15 d'une génération
à l'autre, sans tendance. Compléter gagne à la génération 0, puis recule jusqu'à −23 à la génération 11. Les problèmes à la frontière (réussis parfois, pas toujours) culminent à 662 à la génération 7
et retombent à 385 : il reste moins de matière à apprendre.

### Garde : moitié B de MBPP+ pendant la série

Lignées 0 à 3, 177 problèmes, bfloat16, plus haut = mieux ; expert 10,7 % ; bruit ±2 à 2,5 points.

| Après la génération | Écrire | Compléter | Corriger | Prédire |
|---|---|---|---|---|
| 2 | 8,5 | 7,9 | 9,6 | 12,4 |
| 5 | 9,6 | 5,6 | 9,6 | 9,0 |
| 8 | 9,0 | 7,9 | 9,6 | 7,9 |
| 11 | 10,2 | 5,6 | 7,9 | 10,2 |
| 14 | 9,6 | 6,2 | 9,0 | 9,6 |

Aucune lignée ne dépasse l'expert de façon durable ; compléter est en dessous à chaque contrôle.

### Sur les bancs publics

Écriture gloutonne, float32, plus haut = mieux ; problèmes réussis entre parenthèses (un problème = 0,6 point sur
HumanEval+, 0,3 sur MBPP+ ; bruit ±1,7 point sur l'un et l'autre). L'expert de départ écrit exactement les mêmes
textes qu'à la fiche 49 (164 sur 164, 362 sur 362). Forme des réponses sur les deux bancs : part des réponses d'une
seule ligne, nombre médian de lignes, part des réponses où une même ligne revient trois fois ou plus.

| Modèle | HumanEval+ | MBPP+ | Une ligne | Lignes (médiane) | Ligne répétée ≥ 3 fois |
|---|---|---|---|---|---|
| Expert de départ | **4,9 %** (8) | **11,3 %** (41) | 23 % | 5 | 18 % |
| Écrire 0 | 0,6 % (1) | 9,4 % (34) | 2 % | 5 | 21 % |
| Écrire 4 | 1,8 % (3) | 10,5 % (38) | 0 % | 5 | 17 % |
| Compléter 1 | 0,0 % (0) | 8,6 % (31) | 1 % | 6 | 27 % |
| Compléter 5 | 0,6 % (1) | 7,5 % (27) | 0 % | 8 | 41 % |
| Corriger 2 | 3,7 % (6) | 10,2 % (37) | 1 % | 4 | 6 % |
| Corriger 6 | 3,0 % (5) | 8,8 % (32) | 1 % | 4 | 6 % |
| Prédire 3 | 3,0 % (5) | 8,3 % (30) | 2 % | 4 | 8 % |
| Prédire 7 | 3,0 % (5) | 9,9 % (36) | 6 % | 4 | 8 % |

- Aucune lignée ne dépasse l'expert. Corriger 2 est la plus proche (−2 problèmes sur HumanEval+, −4 sur MBPP+,
  dans le bruit).
- Le défaut de la fiche 49 a disparu : les réponses d'une ligne passent de 23 % à 0 à 6 %, et la baisse sur MBPP+
  est bien moindre (7,5 à 10,5 % ici, 1,1 à 5,2 % à la fiche 49).
- Un autre défaut le remplace chez compléter et, en partie, chez écrire : des branches qui se répètent. Exemple,
  HumanEval/2 par la lignée écrire 0 : `if number < 0: return number * -1` revient six fois de suite. Corriger et
  prédire écrivent au contraire plus court et se répètent deux à trois fois moins que l'expert, sans réussir plus.

## Conclusion

- **Varier les tâches change ce qui s'apprend.** Corriger et prédire progressent nettement dans leur tâche (+33 et
  +9 points sur des fonctions jamais vues) et un peu dans les autres. Écrire progresse mieux en s'exerçant à corriger
  ou à prédire qu'en s'exerçant à écrire. Compléter, appris de ses seuls succès, apprend à tourner en rond.
- **La forme réponse d'une ligne a disparu** : essais nettoyés et terminés, fonctions d'auteur rejouées et tâches
  variées ont supprimé le biais de longueur de la fiche 49.
- **Rien ne passe aux bancs publics** : en 5 gardes et sur les bancs complets, aucune lignée ne dépasse l'expert de
  départ. Ce que gagnent corriger et prédire reste attaché aux problèmes du corpus (fonctions de dépôts, appels
  façon doctest, appel qui échoue montré) : il ne devient pas l'écriture d'une fonction depuis un énoncé.
- **Pour la fusion des acquis** : la matière tient dans corriger et prédire ; l'acquis de compléter est à écarter
  ou à retrancher. Une fusion jugée sur le même mélange de tâches peut garder ces gains, mais rien ici n'indique
  qu'elle fera monter les bancs publics.

**Limites.** Une graine, une série ; deux lignées par niche, sans sélection ; vie et jugement sur la même
distribution de problèmes ; bogues injectés d'un seul token, avec l'appel qui échoue montré ; note partielle (part
des appels réussis) alors que les bancs publics notent tout ou rien ; garde en bfloat16 (expert 10,7 %) et bancs en
float32 (expert 20 sur 177, 11,3 %, sur la même moitié B).

**Reproduire.** `python -m corpus.taches` (→ `dataset/code/voir/taches.jsonl`), puis depuis `trainer/` :
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -u evolution.py population
../out/experts/expert-code-edu-s1_1024.pth@../out/experts/fiche_250m_code.json --problems
../dataset/code/voir/taches.jsonl --device cuda --dtype bfloat16 --evolving 0 --controls 8 --niches 1 --lot 192 --k 6
--judge 512 --held 1024 --reserve 4096 --lr 5e-6 --batch 96 --hours 3.8 --name niches_s1`. Bancs publics depuis la
racine : `python trainer/banc_code.py n1_0_ecrire=out/evolution/niches_s1_population.pt#0@out/experts/fiche_250m_code.json
… n1_ancetre=out/experts/expert-code-edu-s1_1024.pth@out/experts/fiche_250m_code.json --device cuda --compare
--mlflow_experiment minimind-evolution`. Journaux, poids et population dans `out/evolution/niches_s1*`, réponses
dans `out/evals/banc_code_n1_*.jsonl` ; MLflow : expérience `minimind-evolution`, runs `niches_s1` et `n1_*`.
