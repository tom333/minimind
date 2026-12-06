# 51 — Cibler l'acquis d'une lignée

**Question.** À la fiche 50, une lignée qui s'exerce à corriger double sa note dans sa tâche, mais recule sur les
bancs publics. L'idée testée ici : ne pas tout garder de ce qu'elle a appris, seulement les modifications des poids
qui comptent pour sa tâche, « pas au hasard ». L'acquis d'une lignée est δ = ses poids − ceux de l'expert de départ.
Si l'on n'en garde qu'une part bien choisie, le gain dans la tâche survit-il, et le recul sur les bancs publics
disparaît-il ? Repères (plus haut = mieux) : expert de départ 30,6 sur « corriger », 8/164 sur HumanEval+ et 41/362
sur MBPP+ ; lignée entière 63,2, 5/164 et 32/362.

**Protocole** (`trainer/ciblage.py`, RTX 3060, 53 min de carte). Lignée « corriger » n° 6 de la série `niches_s1`.
Aucun gradient : des passes avant, des masques, des évaluations.
- *Trois filtres*, par tableau de poids, à taux fixés avant la mesure (10 % et 30 % des éléments de δ gardés) :
  - ciblé : |δ| × activité de l'entrée sur la tâche ÷ activité sur le code ordinaire (activité = valeur efficace de
    chaque composante d'entrée de chaque couche linéaire, mesurée sur 1 024 problèmes vécus ; note proche de celle de
    Wanda, Sun et al. 2024) ;
  - taille : |δ| seul (l'élagage de TIES, Yadav et al. 2023) ;
  - hasard : tirage uniforme (DARE, Yu et al. 2024, sans remise à l'échelle).
- *Mesures* de chaque variante (expert + masque × δ) : note par tâche sur les 1 024 problèmes tenus à part de la
  fiche 50 (255 pour « corriger ») ; loss de lecture forcée sur les 164 solutions de référence de HumanEval+ et sur
  667 fonctions d'auteur tenues à part ; bancs publics complets (`trainer/banc_code.py`, float32).
- *Contrôles sur processeur* (scripts ponctuels) : l'acquis entier multiplié par 0,25 à 1,5, ses morceaux
  (plongements, blocs, part commune aux autres tâches), en lecture forcée seulement ; gradient de la tâche sur
  2 × 48 problèmes vécus ; cosinus entre les acquis des 8 lignées.

## Résultats

### Ce que chaque filtre garde

Note « corriger » = part des appels réussis, plus haut = mieux, bruit ±3 points. Lecture = loss par token, plus bas
= mieux. Bancs = problèmes réussis, plus haut = mieux, bruit ±3 (HumanEval+) et ±6 (MBPP+).

| Variante | Énergie de δ gardée | Corriger | Gain gardé | Lecture HumanEval+ | HumanEval+ /164 | MBPP+ /362 |
|---|---|---|---|---|---|---|
| Expert de départ | 0 % | 30,6 | 0 % | 0,607 | 8 | 41 |
| Hasard 10 % | 10 % | 33,5 | 9 % | 0,605 | 9 | 41 |
| Hasard 30 % | 30 % | 39,0 | 26 % | 0,603 | 7 | 38 |
| Taille 10 % | 43 % | 46,1 | 48 % | 0,604 | 6 | 36 |
| Ciblé 10 % | — | 47,5 | 52 % | 0,604 | 7 | 37 |
| Taille 30 % | 80 % | 62,1 | 97 % | 0,618 | 6 | 31 |
| Ciblé 30 % | — | 62,2 | 97 % | 0,618 | 6 | 33 |
| Lignée entière | 100 % | 63,2 | 100 % | 0,640 | 5 | 32 |

- Le choix n'est pas indifférent : 30 % des modifications, prises parmi les plus grandes, portent 97 % du gain ; 30 %
  tirées au hasard en portent 26 %.
- Le critère d'activité ne se distingue pas de la taille (47,5 contre 46,1, 62,2 contre 62,1) : les deux masques
  coïncident à 85 % et 93 %, l'activité variant peu entre « corriger » et le code ordinaire (rapport de 0,86 à 1,15).
- Le gain suit l'énergie gardée, et les bancs publics reculent avec elle : 49 et 50 problèmes réussis sur 526 à 0
  et 10 % d'énergie, 42 à 45 entre 30 et 43 %, 37 à 39 à partir de 80 %. Aucun filtre ne garde le gain sans le recul.

### Masquer ou doser ?

L'acquis entier, simplement multiplié (processeur, lecture forcée ; 60 réponses « corriger » de référence et 60
fonctions d'auteur tenues à part, 164 solutions HumanEval+ ; plus bas = mieux, écart à l'expert entre parenthèses).

| Variante | Réponses « corriger » | HumanEval+ | Code du corpus |
|---|---|---|---|
| Expert de départ | 0,092 | 0,607 | 1,098 |
| Lignée × 0,25 | 0,071 (−0,021) | 0,603 (−0,005) | 1,060 (−0,039) |
| Lignée × 0,5 | 0,063 (−0,029) | 0,606 (−0,001) | 1,036 (−0,063) |
| Lignée × 0,75 | 0,079 (−0,012) | 0,618 (+0,011) | 1,026 (−0,072) |
| Lignée entière | 0,109 (+0,017) | 0,640 (+0,032) | 1,029 (−0,069) |
| Lignée × 1,5 | 0,173 (+0,081) | 0,713 (+0,106) | 1,068 (−0,031) |
| Plongements seuls (44 % de l'énergie) | 0,090 (−0,002) | 0,604 (−0,003) | 1,091 (−0,008) |
| Blocs seuls (56 %) | 0,106 (+0,015) | 0,637 (+0,030) | 1,031 (−0,067) |
| Moyenne des acquis des trois autres tâches | 0,081 (−0,010) | 0,633 (+0,025) | 1,019 (−0,079) |

- Le masque « taille 30 % » fait sur HumanEval+ ce que fait la dose 0,75 (+0,011), et « taille 10 % » ce que font
  les doses 0,25 à 0,5 (aucun dégât) : masquer revient à doser, ce que font déjà les coefficients d'une fusion.
- Le dégât croît plus vite que la dose (+0,011, +0,032, +0,106 pour 0,75, 1 et 1,5).
- La lignée lit moins bien les réponses de référence de sa propre tâche que l'expert (0,109 contre 0,092) alors
  qu'elle en écrit deux fois plus de justes : elle s'est resserrée sur ses propres réponses. À demi-dose, la lecture
  est meilleure qu'aux deux extrêmes.
- Le dégât n'est pas propre à « corriger » : la moyenne des acquis des autres tâches dégrade HumanEval+ presque
  autant (+0,025), tout en lisant mieux le code du corpus. Toutes les lignées glissent vers le corpus.

### Où se loge l'acquis

- **Partout, uniformément.** Tous les poids bougent d'environ 0,8 % (0,65 à 0,77 % selon le bloc), avec la
  répartition d'un bruit gaussien : dans chaque tableau, les 10 % d'éléments les plus grands tiennent 44 % de
  l'énergie, les 30 % en tiennent 78 %. C'est la marque d'AdamW recréé à chaque génération (environ 300 pas en tout
  pour cette lignée, d'après le budget de tokens par pas) : chaque poids avance d'un pas de taille voisine, quel que soit son gradient.
- **Ce n'est pas du bruit pour autant.** Deux lignées de la même tâche ont des acquis proches (cosinus 0,75 à 0,87) ;
  entre tâches différentes, 0,49 à 0,55. Dans les plongements, toutes les lignées font presque le même déplacement
  (0,85 à 0,93 entre tâches) ; dans les blocs, 0,16 à 0,22 entre tâches et 0,57 à 0,76 dans la même tâche.
- **Près de la moitié ne sert à rien** : le déplacement des plongements (44 % de l'énergie) ne change aucune des
  trois lectures.
- **Le gradient, lui, est concentré** : sur la tâche « corriger », 1 % des poids portent 73 % de l'énergie du
  gradient de l'expert, 10 % en portent 95 % (mesure reproductible : cosinus 0,84 entre deux jeux de 48 problèmes).
  L'acquis n'en garde pas la trace : il s'oppose au gradient sur 52,7 % des éléments seulement (hasard : 50 %).

## Conclusion

- **L'intuition « pas au hasard » est juste, mais elle ne suffit pas.** Un tiers bien choisi des modifications porte
  tout le gain. Seulement, ce tiers porte aussi le recul sur les bancs publics : filtrer l'acquis, par l'activité ou
  par la taille, équivaut à en réduire la dose.
- **L'activité n'est pas le bon critère** à cette échelle : elle ne distingue pas la tâche du code ordinaire. Le
  gradient distinguerait mieux (1 % des poids), mais il faudrait apprendre autrement, pas filtrer après coup.
- **Le recul sur les bancs publics vient de ce qui est appris, pas de la façon de le ranger dans les poids** : toutes
  les lignées, quelle que soit leur tâche, se rapprochent du code du corpus et s'éloignent des solutions des bancs.
- **Verdict : négatif pour l'objectif.** La fusion évolutive des acquis (`trainer/fusion.py`), qui ne peut que doser
  des acquis de ce genre, n'a pas été lancée.

**Limites.** Une seule lignée, une seule tâche, une graine ; deux taux ; les contrôles de dose et de morceaux sont
des lectures forcées sur processeur, sans écriture ni bancs ; les masques par le gradient n'ont été évalués qu'au
premier ordre, pas par écriture ; aux bancs publics, des écarts de 3 problèmes (HumanEval+) ou 6 (MBPP+) sont dans le
bruit, seule la tendance d'ensemble se lit.

**Reproduire.** Depuis `trainer/` : `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -u ciblage.py
../out/experts/expert-code-edu-s1_1024.pth@../out/experts/fiche_250m_code.json
../out/evolution/niches_s1_population.pt 6 --device cuda --dtype bfloat16 --batch 96 --name cible_corriger6`, puis
depuis la racine `python trainer/banc_code.py c6_cible10=out/evolution/cible_corriger6_population.pt#0@out/experts/fiche_250m_code.json
… c6_hasard30=…#5@… --device cuda --mlflow_experiment minimind-evolution` (rangs : ciblé, taille, hasard à 10 %, puis
à 30 %). Mesures dans `out/evolution/cible_corriger6.json` et `out/evals/banc_cible_corriger6.log` ; MLflow :
expérience `minimind-evolution`, runs `cible_corriger6` et `c6_*`. Contrôles sur processeur : scripts ponctuels dans
`docs/etudes/scripts/51/`, journaux dans `out/analyses/51/` (hors dépôt).
