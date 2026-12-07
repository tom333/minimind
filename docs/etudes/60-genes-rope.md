# 60 — Gènes de RoPE : lire 8 192 tokens sans réentraînement

**Question.** L'expert code 250M a appris sur 2 048 tokens. Le but de l'utilisateur, travailler sur des fichiers
complets et plusieurs fichiers à la fois, en demande bien plus. Sans réentraînement classique (accord du 7 décembre :
« pas de réentrainement classique […] il faut également une taille de contexte suffisante pour l'usage »), des gènes de
RoPE choisis par l'évolution suffisent-ils à lire 8 192 tokens, puis à corriger des bogues dans des fichiers longs ?

**Protocole** (écrit avant tout calcul sur la carte : `docs/etudes/scripts/60/choix.txt`, 7 décembre 17:38:39, avec
deux ajouts datés).
- *Génome* : 64 facteurs λ_i dans [1, 64], non décroissants, un par paire de dimensions des têtes (128 dimensions,
  base 10⁶), et une température dans [0,7 ; 1,5] qui multiplie cos et sin. Aucun poids ne change. Règle d'emploi :
  tables du génome pour les énoncés de plus de 1 792 tokens, tables d'origine en dessous (`trainer/genes_rope.py`).
- *Recherche* : CMA-ES (classe du dépôt, réglages par défaut de Hansen : λ = 16 et μ = 8 pour 65 coordonnées,
  σ0 = 0,1, graine 0), au départ du meilleur des schémas connus (identité, PI, NTK, YaRN ×4). Note : perte moyenne
  sur les noms lus loin (tokens d'un nom déjà apparu plus de 2 048 tokens avant, dans les 1 024 derniers tokens
  d'extraits de 8 192 tokens de vrai code), sur un jeu fixe de 24 extraits ; 2,5 h. *Validation* : les 8 meilleurs
  génomes distincts et la moyenne finale de CMA-ES relus sur 96 autres extraits ; retenu : la perte la plus basse en
  validation. C'est la recherche évolutive de LongRoPE (Ding et al. 2024), avec CMA-ES à la place de leur algorithme
  génétique (décision du 7 décembre, après la fiche 59).
- *Mesures* : banc « lire loin » (279 extraits de fichiers jamais lus ; 2 des 281, lus pendant l'essai à blanc, sont
  écartés) ; banc « bogues » : les 518 tâches dont l'énoncé dépasse 1 792 tokens, réponse gloutonne, tests cachés.
- *Verdicts* (test du signe bilatéral, p < 0,05) : V1 le génome lit loin mieux que la fenêtre courte ; V2 mieux que
  YaRN ×4 ; V3 il corrige plus de bogues longs que l'expert tel quel ; V4 plus que l'expert qui ne lit que les
  1 792 derniers tokens.

## 1. La recherche

59 générations de 16 génomes en 150 minutes (RTX 3060, bfloat16). Départ : YaRN ×4, de loin le meilleur schéma
connu sur les 24 extraits de recherche (perte sur les noms lus loin, en nats par token : YaRN 0,804, NTK 1,507,
identité 1,812, fenêtre courte 2,334, PI 5,020). Le pas σ passe de 0,1 à 0,032 ; la covariance reste presque ronde
(rapport des axes 1,17).

*Validation* (perte sur les noms lus loin, en nats par token, plus bas = mieux ; fenêtre courte sur la validation :
2,582) :

| Candidat | Recherche (24 extraits) | Validation (96 extraits) |
|---|---|---|
| Meilleur en recherche | 0,733 | 0,883 |
| Sept suivants | 0,735 à 0,741 | 0,870 à 0,882 |
| **Moyenne finale de CMA-ES** (retenue) | 0,750 | **0,867** |

- *Lecture sans verdict* : le classement de la recherche s'inverse en validation (corrélation des rangs −0,92 sur
  9 candidats, p = 0,0005 par permutation). Les génomes les mieux notés sur 24 extraits s'y sont surajustés ; la
  moyenne de CMA-ES, moins collée au jeu de recherche, généralise le mieux. Sans la validation, le génome gardé aurait
  été le moins bon des neuf. L'avance sur YaRN fond d'un jeu à l'autre : −0,071 sur la recherche, −0,032 sur le banc.
- *Génome retenu* : température 1,145 ; facteurs en montée régulière de 1,05 (paires de haute fréquence, presque
  intactes) à 38,3 (basses fréquences, bien au-delà de l'allongement ×4). C'est la forme de YaRN, plus marquée aux
  basses fréquences, comme les facteurs non uniformes de LongRoPE.

## 2. Lire loin (banc tenu à part, 279 extraits de 8 192 tokens)

Pertes en nats par token, plus bas = mieux :

| Lecture | Noms lus loin | Tous les tokens des 1 024 derniers |
|---|---|---|
| Fenêtre courte (2 048 derniers tokens) | 2,456 | 0,999 |
| Tables d'origine sur 8 192 | 1,876 | 1,009 |
| PI ×4 | 4,999 | 4,283 |
| NTK ×4 | 1,629 | 1,001 |
| YaRN ×4 | 0,835 | **0,839** |
| **Génome** | **0,803** | 0,842 |

- **V1, « le génome lit loin mieux que la fenêtre courte » : oui.** 279 extraits sur 279.
- **V2, « le génome lit loin mieux que YaRN » : oui**, de peu : 175 extraits contre 104 (p = 2,5·10⁻⁵), −0,032 nats
  par token (−4 %). Sur l'ensemble des tokens, génome et YaRN font jeu égal (0,842 contre 0,839).
- Lire 8 192 tokens plutôt que 2 048 abaisse la perte de tous les tokens de 16 % (0,999 → 0,842) et celle des noms
  lus loin de 67 % (2,456 → 0,803).

## 3. Corriger des bogues dans des fichiers longs (518 énoncés de plus de 1 792 tokens)

Tâches entièrement justes (tests cachés), plus haut = mieux :

| Lecture | Justes |
|---|---|
| Génome | 10 (1,9 %) |
| Expert tel quel | 9 (1,7 %) |
| Fenêtre des 1 792 derniers tokens | 11 (2,1 %) |

- **V3 : non.** 6 gagnées, 5 perdues (p = 1). **V4 : non.** 6 gagnées, 7 perdues (p = 1).
- Bogue à plus de 2 048 tokens de la fin (202 tâches) : 2, 3 et 2 justes.
- L'expert ne sait presque pas corriger un bogue dans un fichier long, quelle que soit sa lecture : à 2 %, rien ne se
  départage. Le diagnostic de l'étude 61 (lecture forcée, sans écriture) le montre autrement : avec le génome, les
  décisions de correction sur les énoncés longs sont au niveau de celles des courts (expert 12,9 % contre 9,2 % ;
  fusion de la fiche 59 34,0 % contre 32,6 %). La longueur n'est plus le goulot ; la correction l'est.
- Écriture par lots, première mesure sur la carte : 518 réponses gloutonnes de 512 tokens au plus en 8,8 min avec le
  génome (énoncés jusqu'à 7 680 tokens), 8,0 min tel quel, 4,8 min avec la fenêtre.

*Deux pannes avant ces mesures* (nuit du 7 au 8 décembre). L'écriture par lots plantait sur la carte : la sortie de
l'attention y est rangée autrement en mémoire que sur le processeur, et `.view` la refusait (correction `748fa0f`,
avec un test qui reproduit la panne sur le processeur). Puis la notation tombait sur un docstring que doctest refuse
dans un fichier du banc (`51e4761` ; notation vérifiée avec les 518 solutions d'origine : 518 justes). Les trois passes
ont été refaites le 8 au matin (accord : « lance après la veille matinale »), avec les mêmes options ; aucune règle n'a
changé.

## Conclusion

- **Lire loin sans réentraînement : oui.** Des gènes de RoPE (64 facteurs et une température, aucun poids modifié),
  choisis par CMA-ES en 2 h 30 de carte, permettent à l'expert de lire 8 192 tokens : la perte sur les noms lus loin
  est divisée par trois face à la fenêtre courte, un peu sous celle de YaRN, la meilleure méthode sans entraînement
  essayée ici.
- **Rien sur la tâche visée.** L'expert corrige 2 % des bogues dans les fichiers longs, avec ou sans le génome. Le
  contexte n'est plus le goulot ; la capacité de corriger l'est.
- **Leçon de méthode.** Sur 24 extraits, CMA-ES surajuste ses meilleurs génomes (classement inversé en validation) :
  garder la validation, agrandir le jeu de recherche, retenir la moyenne de la distribution quand elle valide mieux.

**Limites.** Une seule graine ; jeu de recherche de 24 extraits ; génome réglé sur l'expert, pas sur la fusion ; V3 et
V4 au plancher, ce qui ne prouve pas l'absence d'effet ; rien n'est mesuré au-delà de 8 192 tokens.

**Coût.** 2 h 45 de carte pour la recherche, la validation et le banc « lire loin », puis 25 min pour les trois passes
« bogues » ; s'ajoute au coût de l'expert (fiches 38 et 43).

**Reproduire.** Depuis la racine : `DEBUT=2030 FIN=0630 HOURS=2.5 WINDOW=1792 bash docs/etudes/scripts/60/lancer.sh`
(recherche, validation, banc « lire loin », passes « bogues », bilan ; RTX 3060) ; passes « bogues » seules :
`FIN=1700 bash docs/etudes/scripts/61/relancer.sh` ; verdicts : `python docs/etudes/scripts/60/bilan.py`. Règles :
`docs/etudes/scripts/60/choix.txt`. Sorties : `out/evolution/rope_s1*`, `out/evals/rope_bilan.json`,
`out/evals/verifier_bogues_rope_*.jsonl` ; MLflow : expérience `minimind-evolution`, runs `rope_s1`,
`verifier_bogues_rope_*`, `rope_bilan`.
