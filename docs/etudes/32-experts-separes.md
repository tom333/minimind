# 32 — Experts entraînés séparément : un modèle par langue bat le modèle bilingue à calcul égal

**Question.** Au lieu d'un seul modèle, peut-on entraîner séparément plusieurs experts, chacun sur une partie du corpus
(une langue, une source), puis choisir l'expert en frontal ou les faire collaborer, et faire mieux à calcul égal ?
Sans modèle parent : les experts partent de notre propre modèle, ou de zéro. (c-BTM, Gururangan et al. 2023 ;
SmallTalk LM, Filippova et al. 2025)

**Principe.** Le corpus est rangé par source ; `corpus/parts.py` calcule les bornes de chaque partie dans le cache de
tokens : Wikipédia FR 303,6M tokens (29,7 %), web FR 365,8M (35,8 %), web EN 352,2M (34,5 %). Un expert ne lit que
sa partie (`--part`). Pour combiner les experts sur un texte (`trainer/eval_experts.py`) :
- **routage idéal** : l'expert qui prédit le mieux le bloc entier (borne d'un routeur parfait) ;
- **routage causal** : à chaque token, l'expert qui a le mieux prédit le début du bloc ; un seul expert écrit, le
  coût par token est celui d'un seul modèle ;
- **collaboration** : tous les experts lisent le texte (coût multiplié par leur nombre) ; leurs probabilités sont
  mélangées par leur réussite sur le début du bloc (mélange bayésien), par moyenne simple ou géométrique, ou par un
  **combineur appris** : un petit FFN qui lit l'état final de chaque expert et donne un poids à chacun, token par
  token, entraîné une passe sur les 2 000 documents de validation (experts figés) ;
- **fusion des poids** : un seul modèle, dont chaque poids est la moyenne des poids de deux modèles de même forme ;
  coût par token d'un seul modèle.

**Protocole.** Même corpus bilingue et même tokenizer que les fiches 30 et 31. Bruit : 0,012 de loss. Plus bas = mieux.
1. *Depuis une base commune* : notre 21M (200M tokens, loss 3,323) et notre 71M de 8 h (1 Md de tokens, 2,967) sont
   copiés en experts qui continuent chacun sur leur partie : 50M tokens de plus au total, répartis selon la taille
   des parties. Témoin : la base continue 50M tokens sur tout le corpus. Recette de reprise de la fiche 30, bf16.
2. *De zéro* : un 21M par langue, à 50M et 200M tokens au total (65,5 % de français, 34,5 % d'anglais), face au 21M
   bilingue de même budget ; un 71M par langue à 200M tokens face au 71M bilingue (fiche 17, étude `regime`).
3. *Mesures* : loss de validation par langue ; bits par octet sur les cinq jeux de test (quatre français, un anglais).
   Repère d'ensemble : la base et le témoin, deux généralistes, combinés de la même façon.

## Résultats

Depuis une base commune, loss de validation (la loss globale des experts routés pondère chaque langue par sa part
de la validation, 64,5 % de français) :

| Modèle | Tokens en plus | Durée | Loss FR | Loss EN | Loss globale |
|---|---|---|---|---|---|
| 21M, base | — | — | 3,166 | 3,610 | 3,323 |
| 21M, témoin bilingue | 50M | 10,2 min | 3,123 | 3,563 | 3,279 |
| **21M, deux experts routés par langue** | 32,8M + 17,2M | 11,7 min | **3,098** | **3,505** | **3,242** |
| 21M, expert Wikipédia FR / web FR | 14,9M / 17,9M | 3,4 / 4,0 min | 3,194 / 3,253 | — | — |
| 71M, base (8 h) | — | — | 2,823 | 3,228 | 2,967 |
| 71M, témoin bilingue | 50M | 26,4 min | 2,798 | 3,201 | 2,941 |
| **71M, deux experts routés par langue** | 32,8M + 17,2M | 28,7 min | **2,781** | **3,157** | **2,914** |
| 71M, expert Wikipédia FR / web FR | 14,9M / 17,9M | 9,4 / 10,5 min | 2,899 / 2,942 | — | — |

De zéro, à tokens égaux :

| Modèle | Tokens | Durée | Loss FR | Loss EN | Loss globale |
|---|---|---|---|---|---|
| 21M bilingue | 50M | 11,1 min | 3,484 | 3,968 | 3,655 |
| 21M, deux experts routés | 32,8M + 17,2M | 11,6 min | 3,526 | 4,111 | 3,733 |
| 21M bilingue | 200M | 38,7 min | 3,166 | 3,610 | 3,323 |
| **21M, deux experts routés** | 131M + 69M | 39,2 min | **3,132** | **3,537** | **3,276** |
| 71M bilingue (bf16) | 200M | 96,3 min | 2,969 | 3,394 | 3,120 |
| **71M, deux experts routés (int8)** | 131M + 69M | 85,3 min | **2,946** | **3,341** | **3,086** |

Bits par octet, moyenne des cinq jeux de test :

| Modèles | Seul (meilleur généraliste) | Routage idéal | Routage causal | Mélange bayésien | Moyenne | Moyenne géom. | Combineur appris |
|---|---|---|---|---|---|---|---|
| 21M depuis la base : fr, en | 1,176 (témoin) | 1,159 | 1,161 | 1,160 | 1,202 | 1,207 | 1,159 |
| 21M depuis la base : wiki, web, en | 1,176 (témoin) | 1,156 | 1,160 | 1,157 | 1,191 | 1,194 | **1,153** |
| 21M : base + témoin (deux généralistes) | 1,176 (témoin) | 1,176 | 1,179 | 1,177 | 1,173 | 1,173 | 1,172 |
| 71M depuis la base : fr, en | 1,035 (témoin) | 1,029 | 1,030 | 1,029 | 1,075 | 1,076 | 1,027 |
| 71M depuis la base : wiki, web, en | 1,035 (témoin) | 1,028 | 1,032 | 1,029 | 1,060 | 1,060 | **1,022** |
| 71M : base + témoin (deux généralistes) | 1,035 (témoin) | 1,031 | 1,036 | 1,032 | **1,020** | **1,019** | 1,020 |
| 21M de zéro, 200M tokens : fr, en | 1,195 (bilingue) | 1,176 | 1,178 | 1,177 | 1,330 | 1,428 | 1,175 |
| 21M de zéro, 50M tokens : fr, en | 1,329 (bilingue) | 1,360 | 1,361 | 1,360 | 1,526 | 1,689 | 1,358 |
| 71M de zéro, 200M tokens : fr, en | 1,118 (bilingue) | 1,105 | 1,106 | 1,106 | 1,249 | 1,342 | **1,104** |

Par langue, le routage causal des deux experts gagne sur le témoin 0,015 bit par octet en français et 0,019 en
anglais à 21M ; 0,003 en français (dans le bruit) et 0,014 en anglais à 71M. De zéro à 71M : 0,009 en français et
0,019 en anglais face au bilingue. Les experts de zéro à 71M ont tourné en int8 (85,3 min pour les deux, deux
démarrages) ; le bilingue de référence en bf16 (96,3 min).

Fusion des poids, bits par octet, moyenne des cinq jeux de test :

| Modèle | Modèles lus par token | 21M | 71M |
|---|---|---|---|
| Témoin seul (repère) | 1 | 1,176 | 1,035 |
| Experts fr, en, routés (repère) | 1 | 1,161 | 1,030 |
| Base + témoin, moyenne des prédictions (repère) | 2 | 1,173 | 1,020 |
| Poids moyens des experts fr et en | 1 | 1,202 | 1,080 |
| **Poids moyens de la base et du témoin** | 1 | **1,171** | **1,018** |

Le meilleur expert d'un bloc (routage idéal) est celui de sa langue dans 99 à 100 % des cas. Avec trois experts,
c'est l'expert Wikipédia pour Wikipédia (100 % des blocs), l'expert web pour le web courant (97 %) ; les textes
littéraires de Wikisource, absents des deux sources d'entraînement, se partagent (32 % / 68 %).

Essai de 4 h en parallèle (28/11) : deux experts 150M de zéro, entraînés en même temps sur deux machines, 4 h chacun
(expert français sur la RTX 3060 en int8, expert anglais sur Kaggle, 2 T4 en fp16 ; recette de la fiche 31). Calcul
total environ double de celui du bilingue : la comparaison se fait à durée d'horloge égale.

| Modèle | Tokens | Durée | Loss FR | Loss EN | Loss globale | Bits/octet (5 jeux) |
|---|---|---|---|---|---|---|
| 150M bilingue de 4 h (fiche 31) | 270M | 3 h 33 | 2,838 | 3,247 | 2,983 | 1,050 |
| Expert français | 300M | 3 h 50 | 2,743 | — | — | — |
| Expert anglais | 150M | 4 h 17 (session Kaggle) | — | 3,091 | — | — |
| **Deux experts, routage causal** | 450M | **4 h d'horloge** | **2,743** | **3,091** | **2,867** | **1,010** |
| Repère : loi, bilingue 150M à 450M tokens (même calcul) | 450M | ~6 h 30 | — | — | ~2,93 | — |
| Repère : 71M de 8 h | 1 021M | 7 h 54 | 2,823 | 3,228 | 2,967 | 1,041 |

Par jeu de test, en bits par octet : anglais −4,9 %, web français courant −3,0 %, web français sélectionné −1,6 %,
Wikipédia −10,5 %, Wikisource −2,3 %. Le combineur appris (deux modèles lus) ne fait qu'à peine mieux (1,006).

## Conclusion

- **Un expert par langue bat le modèle bilingue à calcul égal**, aux deux tailles : −0,037 (21M) et −0,027 (71M) de
  loss depuis une base commune ; −0,048 (21M) et −0,034 (71M) de zéro à 200M tokens. D'après la loi de la fiche 30,
  c'est l'effet de 22 à 30 % de poids en plus, sans calcul en plus par token ni temps d'entraînement en plus.
- **Le gain se réduit sur les jeux de test quand le modèle grossit** : depuis la base, −1,3 % de bits par octet à
  21M et −0,5 % à 71M, où il ne reste net qu'en anglais, la langue minoritaire, la plus à l'étroit dans le modèle
  bilingue ; de zéro, −1,5 % à 21M et −1,0 % à 71M.
- **À 21M, c'est la spécialisation qui joue** : deux généralistes combinés (la base et le témoin) ne gagnent que
  0,004 bit par octet, quatre fois moins que les deux experts de langue routés (−0,016). **À 71M, c'est l'inverse** :
  la moyenne des prédictions des deux généralistes gagne 0,015, plus que les experts, qu'ils soient routés (−0,005)
  ou combinés (−0,008), pour le même coût d'inférence que les experts combinés (deux modèles).
- **Le routage ne coûte rien** : choisir l'expert d'après le début du texte fait à 0,002 bit par octet du routeur
  parfait. Pour la langue, le routeur est gratuit et exact.
- **La collaboration des experts rapporte peu** : le combineur appris gagne 0,000 à 0,010 bit par octet sur le
  routage, pour un coût d'inférence multiplié par le nombre d'experts. Les moyennes simples dégradent : l'expert de
  l'autre langue pollue la prédiction.
- **Fusionner les poids des experts détruit le gain** (+0,026 bit par octet à 21M, +0,045 à 71M face au témoin) :
  après 50M tokens chacun dans sa langue, leurs poids sont trop éloignés pour être moyennés.
- **Fusionner les poids de deux généralistes donne le meilleur modèle unique mesuré** : la moyenne des poids de la
  base et de son prolongement gagne 0,006 bit par octet à 21M et 0,017 à 71M sur le témoin, sans entraînement ni
  calcul supplémentaire, et fait mieux que la moyenne de leurs prédictions. C'est une technique connue, la moyenne
  de points d'une même trajectoire (SWA, Izmailov et al. 2018 ; LAWA, Kaddour 2022).
- **Un niveau de plus (la source à l'intérieur du français) n'apporte rien** en routage (1,160 contre 1,161 à 21M),
  et dégrade le français hors des sources d'entraînement à 71M (Wikisource : 1,270 contre 1,258 pour le témoin) :
  chaque sous-expert n'a vu que la moitié du français.
- **Deux machines gratuites en parallèle donnent le meilleur modèle parti de zéro du projet en 4 h d'horloge** :
  2,867 et 1,010 bit par octet (−3,8 % sur le bilingue de 4 h, mieux que le 71M de 8 h). À calcul égal, la loi
  prévoit ~2,93 pour un bilingue : l'avantage des experts, ~−0,07, dépasse celui mesuré à 71M (−0,034), mais
  repose sur une extrapolation de la loi.
- **De zéro, le signe dépend du budget** : à 50M tokens, chaque langue profite de ce que l'autre apprend au modèle,
  et les experts perdent (+0,078 à 21M) ; à 200M, la place libérée l'emporte (−0,048 à 21M, −0,034 à 71M). Aucun
  modèle parent n'est nécessaire au-delà de ce croisement.

**Limites.** Une graine par essai. Depuis la base, la reprise réchauffe le taux d'apprentissage (fiche 30) et les
experts ne lisent que 50M tokens. Quatre jeux de test sur cinq sont français. Le combineur est appris sur les
documents de validation, distincts des jeux de test. Deux experts doublent la mémoire de stockage. La fusion des
généralistes moyenne deux points séparés par un réchauffement du taux d'apprentissage (fiche 30) ; la moyenne de
points d'un même calendrier, sans réchauffement, n'est pas mesurée. Dans l'essai de 4 h, les deux experts n'ont ni
la même machine ni le même format de calcul (int8 contre fp16, tous deux mesurés sans perte, fiches 20 et 31), et
pas le même nombre de tokens.

**Reproduire.** `python -m corpus.parts` ; `--part fr|en|wikipedia_fr|fineweb2_fr` ; études `experts_21m.yaml`,
`experts_71m.yaml`, `experts_zero_21m.yaml`, `experts_zero_71m.yaml`, `experts_4h.yaml` (anglais : `scripts/kaggle.sh`,
cache des seuls tokens anglais) ; `trainer/eval_experts.py` (`--gate_data`
pour le combineur appris, `nom=a.pth+b.pth` pour une fusion des poids).

**Complément du 29/11 : bancs standards** (lm-evaluation-harness, précision en %, plus haut = mieux ; chaque expert
jugé sur les épreuves de sa langue). Repères : nos généralistes et SmolLM2 360M.

| Épreuve | Experts 150M (4 h d'horloge) | Généraliste 150M (4 h) | Généraliste 250M (6 h 26) | SmolLM2 360M |
|---|---|---|---|---|
| Grammaire FR (±4,4) | **71,4** | 63,9 | 68,1 | 44,5 |
| Vocabulaire FR (±4,5) | **64,7** | 58,0 | 61,3 | 37,0 |
| HellaSwag FR (±0,5) | 28,3 | 28,3 | 28,8 | 31,8 |
| ARC facile EN (±1,0) | **41,9** | 38,0 | 38,4 | 67,9 |
| HellaSwag EN (±0,5) | **28,8** | 27,6 | 28,0 | 56,3 |
| PIQA EN (±1,2) | **57,4** | 55,4 | 55,5 | 72,1 |
| SciQ EN (±1,5) | **62,2** | 61,7 | 59,7 | 86,5 |

Les experts sont devant les deux généralistes sur six épreuves sur sept, nettement sur ARC facile et HellaSwag
anglais ; XNLI, ARC FR et Belebele restent au hasard pour tous. L'anglais reste loin de SmolLM2 360M.
