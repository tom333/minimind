# 57 — Apprendre ses voisins au moment de répondre

**Question.** À la fiche 54, l'expert lit une fonction voisine avant d'écrire : il en tire des candidats justes de
plus, mais n'exploite un voisin très proche qu'une fois sur quatre. Profite-t-il mieux de ses voisins en les
apprenant qu'en les lisant ? C'est TTT-NN (Hardt et Sun 2024, arXiv 2305.18466) : pour chaque entrée de test,
quelques pas de gradient sur ses plus proches voisins, puis retour aux poids d'origine. L'article rapporte, avec un
index de 210 millions de suites, une baisse des bits par octet la plus forte sur le code, et précise qu'un index de
qualité et de taille suffisantes est nécessaire. Aucun modèle n'est gardé : les poids sont remis après chaque réponse.

**Protocole** (écrit avant toute mesure, ajouts datés compris : `docs/etudes/scripts/57/choix.txt`).
- *Voisins* : BM25 (`corpus/recherche.py`), requête = nom + énoncé, fonction de même nom exclue ; les 20 premières
  fonctions de 150 tokens au plus parmi les 60 mieux classées ; une quasi-copie de la solution de référence
  (ressemblance ≥ 0,9) n'est jamais apprise. Index : les 29 909 fonctions de la fiche 48, et l'index « tout »
  (553 326 fonctions des mêmes fichiers, étude 54).
- *Apprentissage* (`ttt.py`) : un pas par voisin, le plus proche d'abord, loss sur tous les tokens de la fonction,
  AdamW neuf à chaque problème, bfloat16 ; 2,1 s de carte par problème.
- *Témoin* : 20 fonctions prises au hasard dans l'index de 29 909, mêmes filtres.
- *Banc maison seulement pour régler et décider* : problèmes 0 à 59 pour choisir le taux d'apprentissage parmi 3e-6,
  1e-5 et 3e-5 ; problèmes 60 à 299 (240) pour mesurer.
- *Mesure 1* : loss moyenne par token de la solution de référence sachant l'énoncé, sans TTT, après TTT sur les
  voisins, après TTT sur le hasard. *Porte* : on n'écrit que si, problème par problème, les voisins font mieux que le
  hasard (test du signe, p < 0,05) et mieux en moyenne que sans TTT.
- *Mesure 2* : après TTT, réponse gloutonne et 50 tirages (T 0,8, top-p 0,95, 256 tokens), jugés comme à la fiche 52.
  Verdicts sur « premier » aux 11 premiers candidats, test du signe bilatéral, p < 0,05 : « TTT aide » s'il bat les
  11 candidats ordinaires ; « TTT fait mieux que le contexte » s'il bat spread1 (fiche 54). Sans verdict : glouton,
  26 et 51 candidats, et la lecture **à coût égal** (TTT et ses 51 candidats face aux candidats ordinaires que paie
  le même temps de carte).
- *Bancs publics, sous condition* : MBPP+ et HumanEval+ si « TTT aide » sur le banc maison ; MBPP+ seul si la loss
  baisse d'au moins 10 % sur les problèmes qui ont un voisin proche (ressemblance ≥ 0,5), au taux qui la fait le plus
  baisser. Le banc maison a peu de voisins proches (fiche 54) ; MBPP+ est le banc que l'index couvre le mieux.
- *Écarts avec l'article* : index 400 à 7 000 fois plus petit ; recherche par mots et non par vecteurs appris ;
  voisins de 150 tokens au plus ; mesure finale par exécution ; un taux choisi parmi trois ; un expert déjà entraîné
  sur du code.

## 1. La loss : l'effet de l'article se retrouve, surtout quand un voisin proche existe

Loss de la solution de référence, plus bas = mieux. Réglage (60 problèmes) : 0,745 sans TTT ; 0,713 à 3e-6 (retenu),
0,727 à 1e-5, 0,834 à 3e-5. Mesure (240 problèmes), par ressemblance à la référence du plus proche voisin appris :

| Problèmes | Nombre | Sans TTT | Voisins, 3e-6 | Voisins, 1e-5 | Voisins, 3e-5 | Hasard, 3e-6 |
|---|---|---|---|---|---|---|
| Tous | 240 | 0,723 | **0,686** | 0,696 | 0,794 | 0,712 |
| Voisin éloigné (< 0,3) | 34 | 0,867 | 0,855 | 0,879 | 0,999 | 0,863 |
| Voisin apparenté (0,3 à 0,5) | 185 | 0,706 | 0,680 | 0,696 | 0,795 | 0,693 |
| Voisin proche (≥ 0,5) | 21 | 0,643 | 0,471 | **0,401** | 0,449 | 0,626 |

- **La porte est passée.** Les voisins font mieux que le hasard pour 179 problèmes sur 240 (p ≈ 1e-14) et que
  l'absence de TTT pour 191 ; la loss moyenne baisse de 5 % (hasard : 1,6 %).
- **Tout le gain fort est chez les 21 problèmes qui ont un voisin proche** : −27 % à 3e-6, −38 % à 1e-5. Ailleurs,
  −1 à −4 %, et un taux plus fort abîme (3e-5 : +10 % en moyenne).
- **Un index 18 fois plus grand ne fait pas mieux** : 0,699 avec l'index « tout », pas mieux que le hasard problème
  par problème (118 contre 122). Même constat qu'à la fiche 54.
- Déclencheur de couverture atteint (−38 % à 1e-5 sur les problèmes à voisin proche) : MBPP+ est mesuré à ce taux.

## 2. Écrire sur le banc maison : la réponse gloutonne double, le système ne gagne rien

240 problèmes, taux 3e-6, index de 29 909. Problèmes réussis, plus haut = mieux. « Contexte » : spread1 de la fiche
54, passe à 100 tirages. Temps de carte pour 51 candidats : 3,1 s par problème sans contexte, 3,5 s avec contexte,
7,9 s avec TTT (l'apprentissage, puis une écriture qui ne peut plus se faire par lots de plusieurs problèmes).

| Banc maison (240) | TTT | Ordinaire | Contexte |
|---|---|---|---|
| Réponse gloutonne | **27** | 14 | 21 |
| « Premier » à 11 candidats | 36 | 32 | 38 |
| Plafond à 11 candidats | 45 | 41 | 47 |
| « Premier » à 51 candidats | 52 | 48 | **57** |
| Plafond à 51 candidats | 72 | 66 | **77** |
| « Premier » à 101 candidats | — | 52 | 59 |
| Tirages justes parmi les 10 premiers (sur 2 400) | **165** | 79 | 114 |

- **Verdicts fixés d'avance : négatifs.** « TTT aide » : « premier » à 11 candidats 36 contre 32 (17 gagnés, 13
  perdus, p = 0,58). « TTT fait mieux que le contexte » : 36 contre 40 dans la passe à 10 tirages (8 contre 12).
- **La réponse gloutonne double** (14 → 27 ; 17 gagnés, 4 perdus, p = 0,007), et l'expert tire deux fois plus de
  réponses justes (79 → 165). C'est l'effet le plus net de la nuit sur une réponse unique.
- **Mais ces réponses justes tombent sur des problèmes déjà résolus par tirage** : le plafond bouge peu (66 → 72 à
  51 candidats ; 14 gagnés, 8 perdus, p = 0,29). Par ressemblance du voisin (lecture après coup) : avec un voisin
  proche, 38 tirages justes contre 14 mais un plafond de 10 contre 9 ; avec un voisin apparenté, 126 contre 63 et
  60 contre 55.
- **À coût égal, match nul** : les 7,9 s de TTT paient plus de 101 candidats ordinaires ; TTT et ses 51 candidats
  rendent 52 problèmes, 101 candidats ordinaires 52 (15 gagnés, 15 perdus).
- **Lire fait au moins aussi bien qu'apprendre, pour moins de la moitié du temps de carte** : à 51 candidats, 57
  avec contexte (3,5 s) contre 52 avec TTT (7,9 s).

## 3. MBPP+ : rien, même là où un voisin proche existe

362 problèmes, taux 1e-5 (déclencheur de couverture), index de 29 909, 6,5 s de carte par problème. HumanEval+ n'a
pas été mesuré : la règle l'attachait au verdict « TTT aide » du banc maison.

| MBPP+ (362) | TTT | Ordinaire |
|---|---|---|
| Réponse gloutonne | 39 | 40 |
| « Premier » à 11 candidats | 72 | 71 |
| Plafond à 11 candidats | 88 | 87 |
| « Premier » à 51 candidats | 94 | 92 |
| Plafond à 51 candidats | 130 | 131 |
| À coût égal : TTT et 51 candidats / 101 candidats ordinaires | 94 | **100** |
| Tirages justes parmi les 10 premiers (sur 3 620) | **267** | 187 |

- **Verdict « TTT aide sur les bancs publics » : non** (« premier » à 11 candidats : 25 gagnés, 24 perdus). À coût
  égal, TTT est derrière (94 contre 100 ; 28 gagnés, 34 perdus, p = 0,53).
- **La couverture n'explique pas l'échec.** Sur MBPP+, 107 problèmes sur 362 ont un voisin proche, trois fois plus
  que sur le banc maison (21 sur 240). Sur ces 107 problèmes (lecture après coup) : 131 tirages justes contre 70,
  mais la réponse gloutonne ne bouge pas (14 contre 15) ni le plafond à 51 candidats (48 contre 50).
- Même dessin que sur le banc maison : plus de tirages justes (+43 %), aucun problème de plus.

## Conclusion

- **TTT aiguise, il n'étend pas.** Apprendre ses voisins rend l'expert plus sûr sur les problèmes où il savait déjà
  tirer une réponse juste ; il ne lui en ouvre pas de nouveaux, y compris quand un voisin proche existe. Un système
  qui tire 50 à 100 candidats et les vérifie avait déjà ces réponses.
- **Négatif pour le critère du projet** (capacité par heure de carte) : à temps de carte égal, des tirages
  ordinaires font aussi bien sur le banc maison et plutôt mieux sur MBPP+.
- **L'effet de l'article est réel** sur ce qu'il mesure (la loss : −5 % en moyenne, −27 à −38 % avec un voisin
  proche), et il ne grandit pas avec l'index : comme à la fiche 54, ce sont les fichiers d'où vient l'index qui
  bornent ce qu'on y trouve.
- **Seul cas où il sert** : une réponse unique, sans exemple pour vérifier. La réponse gloutonne du banc maison
  double (14 → 27 ; contexte : 21). Ce cas n'est pas confirmé sur MBPP+ (39 contre 40).
- Avec les fiches 54 et 56 : trois façons de mieux utiliser le même expert (lire un voisin, l'apprendre, faire
  réparer ses brouillons) laissent presque inchangé l'ensemble des problèmes qu'il sait résoudre.

**Limites.** Un seul jeu de réglages (20 voisins, un pas par voisin, AdamW, trois taux) ; une graine ; MBPP+ mesuré
à un seul taux, choisi sur 21 problèmes du banc maison ; HumanEval+ non mesuré ; pas de juge coder ni de vote sur les
candidats du TTT ; index et banc maison viennent du même jeu de dépôts (fichiers distincts) ; les lectures par
ressemblance du voisin sont faites après coup.

**Reproduire.** Depuis `trainer/` : `python ../docs/etudes/scripts/57/ttt.py regler` (RTX 3060, 7 min), `… mesurer`
(45 min), `… ecrire` (34 min), `… bilan`, puis `… ecrire mbpp` (45 min) et `… bilan mbpp humaneval` ; 2 h 12 de
carte en tout ; lectures par ressemblance du voisin : `python ../docs/etudes/scripts/57/proximite.py` (processeur).
Sorties : `out/evals/ttt_regler.json`, `ttt_mesure.json`, `verifier_<banc>_ttt.jsonl`, `ttt_bilan.json`,
`ttt_bilan_mbpp.json`, `ttt_proximite.json` ; MLflow : expérience `minimind-evolution`, runs `ttt_regler`,
`ttt_mesure`, `ttt_bilan`, `ttt_bilan_mbpp`, `ttt_proximite`.
