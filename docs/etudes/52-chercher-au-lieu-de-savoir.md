# 52 — Chercher au lieu de savoir : l'expert, le corpus et Python

**Question.** La fiche 51 clôt l'évolution des poids : quatre heures de carte par série, pour un gain qui ne sort pas
de la tâche exercée. Le critère est l'efficacité, la capacité gagnée par heure de carte. D'où un changement de règle :
ici, **aucun entraînement**. L'expert code de 250M résout 8 problèmes sur 164 à HumanEval+ et 41 sur 362 à MBPP+ ; la
fiche 45 montait à 13 et 68 en vérifiant 11 candidats sur les exemples de l'énoncé. Ce qui manque à l'expert peut-il
être **cherché** (dans un index de fonctions écrites par des humains), **calculé** (Python exécute, compare, vote) ou
**tiré** (davantage de candidats), au lieu d'être appris ? Thèse mise à l'épreuve : un réseau ne devrait apprendre que
ce qui ne peut être ni calculé, ni cherché.

**Protocole commun.** Même expert (`out/experts/expert-code-edu-s1_1024.pth`), mêmes bancs, mêmes candidats que la
fiche 45 sauf à la section 5. Le juge est toujours ce que l'énoncé donne : ses exemples, exécutés dans le bac à sable
(122 problèmes sur 164 en ont à HumanEval+, 351 sur 362 à MBPP+). Les tests cachés ne servent qu'à noter la réponse
retenue, ou à mesurer un plafond, annoncé comme tel. Les règles de chaque système sont fixées avant sa mesure et toutes
les configurations mesurées figurent ici. Notes en problèmes réussis, plus haut = mieux ; bruit ±3 sur HumanEval+ et ±6
sur MBPP+ (fiche 51). Tout tourne sur processeur, sauf les tirages de la section 5.

## 1. Réparer un candidat à un token près

Si les candidats faux étaient presque justes, Python pourrait les réparer par essais. Pour chaque problème dont aucun
des 11 candidats ne passe ses exemples (96 et 188 problèmes), tous les mutants à un token de chaque candidat sont
exécutés sur ces exemples : opérateur échangé, `and`/`or`, `True`/`False`, `min`/`max`, entier ±1 (les bogues de la
tâche « corriger » de la fiche 50, `corpus/taches.py`). Le premier mutant qui passe remplace la réponse gloutonne.

| Banc | Mutants essayés | Passent les exemples | Problèmes « réparés » sur leurs exemples | dont justes aux tests cachés | Système (fiche 45 → réparé) |
|---|---|---|---|---|---|
| HumanEval+ | 11 758 | 12 | 10 | 0 | 13 → 13 |
| MBPP+ | 17 655 | 121 | 35 | 4 (7 avec un oracle) | 68 → 72 |

**Négatif** : +0 et +4, dans le bruit. Un candidat faux de l'expert n'est pas à un token d'une réponse juste.

## 2. Chercher dans le corpus

**Index.** Les 29 909 fonctions d'auteur de la fiche 48 (`dataset/code/voir/fonctions.jsonl`) : fonctions courtes et
autonomes de fichiers Python publics de GitHub (`codeparrot/github-code-clean`), chacune exécutée avec succès dans le
bac à sable. Les fonctions qui portent le nom d'une fonction des bancs en sont écartées à la construction.

**Recherche.** BM25 (k1 = 1,5, b = 0,75) sur les mots du nom (compté trois fois), de la docstring et du corps ; la
requête est le nom demandé et l'énoncé. Les 10 fonctions les plus proches qui ont le nombre de paramètres demandé sont
rebaptisées et exécutées telles quelles : aucun modèle n'intervient. La règle du nombre de paramètres a été ajoutée
après une première mesure sans elle (une fonction qui n'a pas le bon nombre de paramètres ne peut pas être appelée) ;
les deux mesures sont données.

Plafond de la recherche : une des *r* fonctions les plus proches passe les tests cachés.

| Banc | r = 1 | r = 3 | r = 5 | r = 10 | r = 10, sans la règle des paramètres | r = 10 réuni aux 11 candidats de l'expert |
|---|---|---|---|---|---|---|
| HumanEval+ (164) | 8 | 12 | 12 | 14 | 12 | 23 |
| MBPP+ (362) | 21 | 35 | 40 | 50 | 45 | 104 |

Repères : l'expert seul en résout 8 et 41 ; un de ses 11 candidats est juste pour 15 et 80 problèmes. La fonction la
plus proche, prise telle quelle, fait donc jeu égal avec la réponse gloutonne de l'expert sur HumanEval+ (8 = 8), et
les deux sources se recouvrent peu : réunies, 23 et 104 problèmes ont une réponse juste parmi les candidats.

**Systèmes sans oracle.** Le juge est l'exécution sur les exemples de l'énoncé.
- *fiche 45* : premier candidat de l'expert qui passe ses exemples, sinon sa réponse gloutonne ;
- *recherche seule* : première fonction de l'index qui passe les exemples, sinon la plus proche ;
- *expert d'abord* : candidat de l'expert qui passe, sinon fonction de l'index qui passe, sinon réponse gloutonne ;
- *corpus d'abord* : fonction de l'index qui passe, sinon candidat de l'expert qui passe, sinon réponse gloutonne.

| Système | HumanEval+ /164 | MBPP+ /362 |
|---|---|---|
| Expert, réponse gloutonne | 8 | 41 |
| Fiche 45 (11 candidats vérifiés) | 13 | 68 |
| Recherche seule (aucun modèle) | 11 | 43 |
| **Expert d'abord** | **17** (4 gagnés, 0 perdu) | **81** (13 gagnés, 0 perdu) |
| Corpus d'abord | 19 | 77 |
| Sans la règle des paramètres : recherche seule, expert d'abord, corpus d'abord | 9, 15, 17 | 37, 79, 77 |

La recherche seule, sans réseau, dépasse la réponse gloutonne de l'expert (11 contre 8, 43 contre 41, dans le bruit).
Ajoutée à l'expert, elle ne lui fait perdre aucun problème par construction et en gagne 4 et 13. Le juge reste le
point faible : sur MBPP+, une fonction de l'index passe les exemples pour 106 problèmes, et la première est fausse aux
tests cachés pour 65.

**Contrôle de fuite** (`fuite.py`). Les fonctions justes trouvées sont-elles des copies des solutions de référence ?
Ressemblance de texte entre chaque fonction juste et la référence, docstrings retirées : médiane 0,62 sur HumanEval+
(maximum 0,85, aucune copie) et 0,49 sur MBPP+. Sur MBPP+, 8 problèmes sur 362 ont dans l'index une fonction quasi
identique à la référence (ressemblance ≥ 0,9), 14 avec l'index agrandi de la section 3 : des fonctions d'une ligne
(parité, produit de deux nombres, nombre hexagonal, mise en majuscules, degrés en radians, aire d'une sphère…) et
quelques classiques de cinq ou six lignes (test de primalité, nombres de Lucas, de Catalan). Ce sont des fonctions que
tout le monde écrit de la même façon, pas des problèmes des bancs recopiés ; elles comptent néanmoins dans les notes.

## 3. La taille de l'index

L'index grossit-il utilement ? Trois séries, mêmes règles, mêmes 11 candidats de l'expert :
- *index vérifié réduit* : un quart et la moitié des 29 909 fonctions, tirées au hasard ;
- *index vérifié agrandi* : 160 fichiers de plus du même jeu public (57 Go téléchargés, 1,3 million de fichiers Python
  gardés), passés par les filtres et l'exécution de la fiche 48 (`index_verifie.py`) : 107 025 fonctions nouvelles
  essayées, 50 602 retenues (48 283 une fois les doublons retirés), avec leur dépôt, leur chemin et leur licence ;
- *index non vérifié* : toutes les fonctions autonomes des fichiers d'origine de la fiche 48, sans exécution (74 480).

| Index | Fonctions | Une des 10 plus proches est juste : HumanEval+ | MBPP+ | Recherche seule : HumanEval+ | MBPP+ | Expert d'abord : HumanEval+ | MBPP+ |
|---|---|---|---|---|---|---|---|
| Vérifié, un quart | 7 477 | 10 | 32 | 7 | 31 | 13 | 75 |
| Vérifié, la moitié | 14 954 | 9 | 36 | 7 | 33 | 14 | 75 |
| Vérifié (fiche 48) | 29 909 | 14 | 50 | 11 | 43 | 17 | 81 |
| Vérifié, 80 fichiers de plus | 55 006 | 16 | 67 | 12 | 59 | 18 | 86 |
| Vérifié, 160 fichiers de plus | 78 192 | 17 | 63 | 14 | 57 | 20 | 84 |
| Non vérifié | 74 480 | 11 | 46 | 9 | 37 | 15 | 79 |

- **L'index vérifié gagne à grossir, puis plafonne** : sur les deux bancs réunis, une fonction juste figure parmi les
  10 plus proches pour 42, 45, 64, 83 puis 80 problèmes. Au-delà de 55 000 fonctions, la recherche par mots ne fait
  plus remonter les bonnes : c'est elle qui limite, plus l'index.
- **Sans aucun réseau, la recherche seule dépasse la réponse gloutonne de l'expert de 250M sur MBPP+** : 59 et 57
  problèmes avec les index agrandis, contre 41 (écart hors du bruit) ; 12 et 14 contre 8 sur HumanEval+.
- **La vérification compte plus que le nombre** : 74 480 fonctions non exécutées font moins bien que 29 909 exécutées.
- Ajouter du savoir coûte ici du téléchargement et du processeur (1 h 30 et 1 h pour 160 fichiers), aucune heure de
  carte.

## 4. Un juge par accord

Les exemples de l'énoncé sont peu nombreux : un candidat faux les passe souvent. Deuxième juge, toujours sans tests
cachés (`juge_accord.py`) : les candidats qui passent les exemples (ceux de l'expert, puis ceux de l'index) sont lancés
sur 20 entrées de sonde au plus, tirées des appels d'exemple par des transformations fixes de leurs arguments (entier
±1, chaîne retournée, liste raccourcie…). Le comportement d'un candidat est la suite de ses sorties ; le système rend
le premier candidat du comportement le plus partagé (textes identiques comptés une fois ; à égalité, le plus tôt).

Avec 11 candidats de l'expert et l'index de 29 909 fonctions : 17 → 18 sur HumanEval+ (1 gagné, 0 perdu), 81 → 84 sur
MBPP+ (5 gagnés, 2 perdus). **Dans le bruit** : avec si peu de candidats, il n'y a presque rien à départager.

## 5. Cent tirages au lieu de dix

La fiche 45 tirait 10 candidats par problème. Ici 100 (température 0,8, top-p 0,95, 256 tokens au plus), écrits par
lots (`trainer/verifier.py --batch`, bfloat16) : 19 minutes de carte pour HumanEval+, 38 pour MBPP+, soit 6,5 secondes
par problème, plus 37 minutes de processeur pour exécuter les candidats (4 conteneurs). Les tests cachés ne sont lancés que pour les candidats qui passent leurs exemples ; contrôle sur la fiche
45, où tous étaient testés : aucun plafond ne change. Contrôle de l'écriture par lots : 2,50 % et 5,11 % de tirages
justes, contre 2,32 % et 4,92 % à la fiche 45.

Systèmes, avec l'index de 29 909 fonctions, pour les 10, 30 et 100 premiers tirages du même fichier (plus la réponse
gloutonne) :

| | HumanEval+ /164 : 10 | 30 | 100 | MBPP+ /362 : 10 | 30 | 100 |
|---|---|---|---|---|---|---|
| Problèmes avec au moins un tirage juste | 15 | 22 | 32 | 81 | 112 | 148 |
| Expert seul : premier candidat qui passe ses exemples | 12 | 16 | 19 | 71 | 86 | 100 |
| Expert d'abord, puis l'index | 16 | 19 | 21 | 81 | 92 | 105 |
| Corpus d'abord, puis l'expert | 17 | 20 | 22 | 78 | 89 | 103 |
| **Vote par comportement (expert + index)** | 16 | 22 | **24** | 82 | 95 | **115** |
| Plafond : un candidat qui passe les exemples est juste | 22 | 27 | 34 | 102 | 122 | 152 |

- **L'expert en sait plus que sa première réponse** : à MBPP+, 148 problèmes sur 362 ont un tirage juste parmi 100,
  quand sa réponse gloutonne n'en résout que 41. La courbe ne sature pas (81, 112, 148) ; une extrapolation faite sur
  les 10 tirages de la fiche 45 annonçait 22 et 138 problèmes à 100 tirages : mesurés, 32 et 148.
- **Le vote ne sert qu'avec beaucoup de candidats** : +0 et +1 à 10 tirages, +3 et +10 à 100 (15 gagnés, 5 perdus sur
  MBPP+). Avec les 10 tirages de la fiche 45 (section 4), le vote donnait 18 et 84 au lieu de 16 et 82 : l'écart
  entre deux tirages donne la mesure du bruit. Une variante où chaque tirage compte pour un, au lieu de chaque texte distinct, donne les mêmes notes : à
  cette température presque tous les tirages sont distincts.
- **Le juge est le goulot** : sur MBPP+ à 100 tirages, 152 problèmes ont une réponse juste parmi les candidats qui
  passent les exemples, et le système en rend 115. Le premier candidat de l'expert qui passe ses exemples est faux pour
  144 problèmes sur 244. Quand le vote se trompe alors qu'un candidat juste existe (26 problèmes), le comportement
  juste est en deuxième position 15 fois.
- **Avec 100 tirages, l'index ajoute peu** : 100 → 105 sur MBPP+, 19 → 21 sur HumanEval+ ; l'expert et l'index
  résolvent en grande partie les mêmes problèmes.

Avec les index agrandis, toujours à 100 tirages :

| Index | Vote : HumanEval+ /164 | MBPP+ /362 | Plafond : HumanEval+ | MBPP+ |
|---|---|---|---|---|
| 29 909 fonctions | 24 | 115 | 34 | 152 |
| 55 006 fonctions | 22 | 118 | 32 | 156 |
| 78 192 fonctions | 24 | 118 | 33 | 154 |

Écarts dans le bruit : à 100 tirages, la taille de l'index ne change plus la note.

## 6. Bilan

| Système, sans aucun entraînement | Carte par problème | HumanEval+ /164 | MBPP+ /362 |
|---|---|---|---|
| Expert, réponse gloutonne | — | 8 (4,9 %) | 41 (11,3 %) |
| Recherche seule dans 78 192 fonctions, sans réseau | 0 | 14 (8,5 %) | 57 (15,7 %) |
| 10 tirages vérifiés (fiche 45) | non mesuré | 13 (7,9 %) | 68 (18,8 %) |
| 10 tirages + index + vote | 0,7 s | 16 (9,8 %) | 82 (22,7 %) |
| 30 tirages + index + vote | 2 s | 22 (13,4 %) | 95 (26,2 %) |
| **100 tirages + index + vote** | 6,5 s | **24 (14,6 %)** | **115 (31,8 %)** |
| Plafond des mêmes candidats, avec un juge parfait | 6,5 s | 34 (20,7 %) | 152 (42,0 %) |

(Index de 29 909 fonctions et tirages de la section 5 pour les quatre dernières lignes. Repères publics sur
HumanEval+, en une seule réponse gloutonne, fiche 43 : SmolLM2-360M 9,8 %, Qwen2.5-Coder-0.5B 19,5 %.)

## Conclusion

- **Positif, et net : la note triple sans une heure d'entraînement.** HumanEval+ 4,9 % → 14,6 %, MBPP+ 11,3 % → 31,8 %,
  avec le même expert. Les 4 heures de carte d'une série d'évolution (fiches 49 à 51) n'avaient rien donné sur ces
  bancs ; ici, 57 minutes de carte pour les deux bancs, sans toucher aux poids.
- **Le prix se paie à l'usage** : 6,5 secondes de carte par problème au lieu d'une réponse immédiate ; 2 secondes
  (30 tirages) donnent déjà 22 et 95.
- **Tirer** est le levier le plus fort : l'expert a un tirage juste parmi 100 pour 148 problèmes de MBPP+ sur 362,
  mais n'en résout que 41 du premier coup. Son savoir est dans sa distribution, pas dans sa réponse la plus probable.
- **Chercher** remplace une part du réseau : un index de fonctions exécutées, interrogé par mots, fait mieux sur MBPP+
  que la réponse gloutonne d'un expert de 250M, et il grossit sans carte, jusqu'au plafond de la recherche par mots
  (55 000 fonctions). Mais il sait surtout ce que l'expert sait déjà : joint à 100 tirages, il n'ajoute que quelques
  problèmes.
- **Calculer** (le juge) est ce qui manque le plus : 37 problèmes de MBPP+ et 10 de HumanEval+ ont une réponse juste
  parmi les candidats et sont perdus au moment de choisir.
- **Réparer à un token près** ne donne rien.

**Limites.**
- Un système qui tire, exécute et choisit n'est pas noté à armes égales avec un modèle qui rend une seule réponse
  (SmolLM2-360M : 9,8 % sur HumanEval+, Qwen2.5-Coder-0.5B : 19,5 %) ; aucun repère public mesuré sur MBPP+.
- Le juge a besoin d'exemples dans l'énoncé (122 problèmes sur 164, 351 sur 362) ; une demande réelle en donne
  rarement, et l'analyste qui devrait en écrire est le maillon faible de la fiche 45.
- Une seule graine de tirage ; les mêmes bancs publics ont servi à de nombreuses mesures de cette fiche. Toutes sont
  rapportées et les règles étaient fixées avant chaque mesure, sauf la règle du nombre de paramètres (section 2).
- La recherche par mots est rudimentaire ; l'index mêle toutes les licences du jeu public (64 % de licences
  permissives dans la partie nouvelle, seule à porter sa provenance) : un système qui recopie doit citer sa source.
- Sur MBPP+, 14 problèmes ont dans l'index une fonction quasi identique à la référence (section 2).

**Reproduire.** Candidats, depuis `trainer/` : `python verifier.py humaneval|mbpp --k 100 --batch 96 --dtype bfloat16
--max_new 256 --workers 4 --passing_only --name verifier_<banc>_k100` (RTX 3060, Docker requis). Le reste tourne sur
processeur, par des scripts ponctuels (`docs/etudes/scripts/52/` ; journaux dans `out/analyses/52/`, hors dépôt) :
`reparer_un_token.py`, `recherche_v2.py <index> <nom>`, `juge_accord.py <index> <nom>`, `systeme_k100.py <index> <nom>
10 _k100 <bancs> <tirages>`, `courbe_tirages.py`, `fuite.py`, `telecharger_python.py` puis `index_verifie.py` pour
agrandir l'index (`dataset/code/voir/fonctions_080_159.jsonl` et `fonctions_160_239.jsonl`, réunis sans doublon à
celui de la fiche 48 par `reunir_index.py` ; `fonctions.jsonl` n'est pas modifié). Mesures dans
`out/evals/` (`verifier_<banc>_k100.jsonl`, `recherche_*`, `juge_accord_*`, `systeme_k*`, `reparer_un_token_*`) ;
MLflow : expérience `minimind-evolution`, runs du même nom.
