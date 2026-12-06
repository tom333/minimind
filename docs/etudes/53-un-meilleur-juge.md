# 53 — Un meilleur juge, mis au point hors des bancs publics

**Question.** À la fiche 52, le système sans entraînement (100 tirages de l'expert code, un index de fonctions, un vote
par comportement) rend 24 réponses justes sur 164 à HumanEval+ et 115 sur 362 à MBPP+, quand ses candidats en
contiennent 34 et 152 : le juge, qui choisit sans voir les tests cachés, est le goulot. Peut-on mieux choisir, sans
entraînement et sans régler quoi que ce soit sur les bancs publics ?

**Protocole.**
- *Banc maison* (`corpus/banc_corpus.py`, `dataset/bancs/corpus.jsonl`) : 600 problèmes « écrire une fonction » au
  format des bancs publics, tirés des 50 602 fonctions d'auteur vérifiées de la fiche 52 (fichiers 80 à 239 du jeu
  public, que l'expert n'a jamais lus). Énoncé : imports, signature, docstring d'origine, puis un exemple
  `assert f(x) == y` (style MBPP+, 346 problèmes) ou deux exemples `>>>` (style HumanEval+, 254 problèmes) pris dans
  les appels vérifiés. Tests cachés : la fonction d'origine, exécutée dans le bac à sable sur des entrées voisines de
  ses appels (mutations par type, à la manière d'EvalPlus), gardées quand elle rend deux fois la même valeur simple ;
  40 tests en médiane, 12 au moins. Fonctions retenues : docstring en ASCII de 40 à 400 caractères, corps de 2 lignes
  au moins, rien qui dépende du moment ou de la machine, un problème par nom ; chaque problème est contrôlé de bout en
  bout (la fonction d'origine passe ses exemples et ses tests par le chemin du banc).
- *Candidats* : 100 tirages de l'expert par problème (`trainer/verifier.py corpus --k 100 --batch 96`, mêmes réglages
  qu'à la fiche 52) et les 10 fonctions les plus proches dans l'index de la fiche 48 (29 909 fonctions), sans fonction
  du nom demandé ni copie du corps de référence.
- *Table du juge* (`table_juge.py`) : pour chaque problème, les candidats qui passent les exemples de l'énoncé et leurs
  sorties sur 40 entrées de sonde au plus (les 20 de la fiche 52, puis 20 à deux transformations). Les règles de choix
  (`juges.py`) se comparent sur cette table sans relancer le bac à sable.
- *Règles*, fixées par écrit avant la première mesure : trois tours sur le banc maison, chacun fixé avant sa mesure.
  - *Tour 1* : `premier` (premier candidat qui passe, « expert d'abord » de la fiche 52) ; `accord` (fiche 52 : le
    plus grand groupe de candidats aux sorties identiques sur les 20 sondes, textes distincts comptés une fois) ;
    `accord pondéré` (chaque tirage compte) ; `accord 40` (40 sondes) ; `consensus` 20 et 40 (accord partiel, à la
    manière de MBR-exec, Shi et al. 2022 : la note d'un candidat est le nombre de paires (autre tirage, sonde) aux
    sorties identiques) ; `consensus sans constantes` (jamais un candidat qui rend la même valeur sur toutes les
    sondes quand un autre varie : l'exemple recopié en dur).
  - *Tour 2*, après l'analyse du tour 1 : sondes **riches**, jusqu'à 60 de plus, tirées des constantes écrites dans
    le code des candidats (les 12 plus fréquentes ; un entier c donne aussi c − 1 et c + 1) : un argument d'un exemple
    remplacé par la constante, ou la constante insérée dans une chaîne ou ajoutée à une liste. Un candidat qui
    traite un cas particulier en écrit la valeur (`'&'`, `> 50`…) : ces sondes doivent départager les candidats.
    Règles `accord riche`, `accord riche pondéré`, `consensus riche`.
  - *Tour 3*, après l'analyse du tour 2 : **test différentiel**, jusqu'à 100 sondes de plus, chaque argument d'un
    exemple remplacé par des valeurs types de son genre (entiers, flottants, chaînes, listes, booléens). Règles
    `consensus fuzz` (toutes les sondes), `consensus fuzz domaine` et `accord fuzz domaine` (les seules sondes où la
    moitié des tirages au moins rendent une valeur : deux candidats justes peuvent différer hors du domaine de la
    fonction).
- *Discipline* : les règles sont comparées sur le banc maison seulement ; la règle retenue l'est avant toute mesure sur
  HumanEval+ et MBPP+, où toutes les règles sont ensuite données.

## 1. Le banc maison

60 000 tirages (61 minutes de carte) : 8,6 % passent leurs exemples, 3,28 % sont justes (MBPP+ : 12,0 % et 5,11 %).
Plus haut = mieux :

| Banc maison (600) | Réussis |
|---|---|
| Expert, réponse gloutonne | 35 (5,8 %) |
| Premier tirage qui passe ses exemples (fiche 45) | 123 (20,5 %) |
| Plafond des tirages : un candidat qui passe les exemples est juste | 182 (30,3 %) |
| Plafond avec les fonctions de l'index | 206 (34,3 %) |

Même profil que MBPP+ (11,3 % → 27,6 % → 40,9 % à la fiche 52) : un banc où le choix compte. Contrôle de fuite :
12 problèmes sur les 125 où une fonction de l'index est juste en ont une quasi-copie (ressemblance ≥ 0,9).

## 2. Ce qui fait perdre le juge

Avec `accord`, sur le banc maison, 56 votes perdus alors qu'un candidat juste existe :
- **28 fois, les candidats justes sont dans le groupe gagnant**, mêlés à des faux : les sondes ne les distinguent
  pas. Exemple : une fonction d'échappement HTML sondée avec `'cba'`, `'abcabc'`, `'bc'`… n'exerce jamais `&` ni
  `<` ; justes et fausses rendent leur entrée inchangée. Le système rend le premier membre du groupe, juste ou non.
  Le même hasard a fait gagner 41 des 131 votes justes ;
- 28 fois, le comportement juste est minoritaire.

Les sondes riches séparent 43 des 70 groupes gagnants mêlés ; une fois séparés, le vote tombe juste 31 fois sur 43 :
les justes partagent un comportement, les faux se dispersent.

## 3. Résultats

Problèmes réussis, plus haut = mieux. Bruit : comparaison appariée par test du signe sur le banc maison ; ±3 sur
HumanEval+ et ±6 sur MBPP+. Les bancs publics n'ont été mesurés qu'une fois la règle retenue écrite
(`docs/etudes/scripts/53/choix.txt`), et toutes les règles y sont données.

| Règle | Banc maison /600 | HumanEval+ /164 | MBPP+ /362 |
|---|---|---|---|
| Hasard (espérance, parmi les candidats qui passent) | 127,9 | 22,3 | 95,0 |
| premier | 131 | 21 | 105 |
| accord (fiche 52) | 149 | 24 | 115 |
| accord pondéré | 150 | 24 | 115 |
| accord 40 | 149 | 24 | 116 |
| consensus 20 | 149 | 24 | 115 |
| consensus 40 | 149 | 24 | 115 |
| consensus 40 sans constantes | 150 | 24 | 116 |
| accord riche | 155 | 24 | 118 |
| accord riche pondéré | 154 | 24 | 119 |
| consensus riche | 156 | 23 | 115 |
| consensus fuzz | 157 | 24 | 116 |
| **consensus fuzz domaine (retenue)** | **158** (12 gagnés, 3 perdus ; p ≈ 0,04) | **24** (1 gagné, 1 perdu) | **116** (4 gagnés, 3 perdus) |
| accord fuzz domaine | 158 | 24 | 119 |
| Plafond (un candidat juste) | 206 | 34 | 152 |

(« consensus 40 sans constantes » donne 149 au lieu de 150 sur la table du tour 3 : un candidat de plus dépasse le
délai d'exécution quand on lui donne 100 sondes de plus.)

**Le gain ne passe pas sur les bancs publics.** +9 sur le banc maison, +0 sur HumanEval+, +1 sur MBPP+ : dans le
bruit. Les variantes qui font 118 ou 119 sur MBPP+ restent dans le bruit, et les choisir après coup serait choisir sur
le banc public.

**Pourquoi.** Les bancs n'ont pas les mêmes erreurs. Les groupes mêlés, que les nouvelles sondes savent séparer,
touchent 38 % des problèmes du banc maison qui ont un candidat juste, 24 % de ceux de MBPP+. Avec la règle retenue,
les réponses justes encore perdues le sont :

| | Banc maison | HumanEval+ | MBPP+ |
|---|---|---|---|
| Justes et faux encore indistincts | 5 | 5 | 2 |
| Comportement juste minoritaire parmi les candidats | 43 | 5 | 34 |

Sur MBPP+, 34 des 36 réponses justes perdues le sont parce que la plupart des candidats de l'expert se trompent de la
même façon. Aucune sonde n'y change rien : le vote suit la majorité.

## Conclusion

- **Négatif sur les bancs publics.** Les sondes tirées du code des candidats et le test différentiel départagent
  des candidats que les sondes de la fiche 52 confondaient (banc maison : 149 → 158, significatif), mais MBPP+ et
  HumanEval+ ne bougent pas (116 et 24).
- **Le juge par la majorité est à sa limite** sur ces bancs : ce qui reste perdu, c'est une réponse juste que la
  majorité des candidats contredit. Le prochain levier n'est pas de mieux sonder, mais un signal qui ne soit pas la
  popularité (un jugement de l'énoncé lui-même, ou des candidats justes plus nombreux).
- **Le banc maison est acquis** : 600 problèmes hors des bancs publics, construits sans modèle ni carte, avec des
  tests cachés vérifiés de bout en bout ; il servira de terrain de mise au point. Mais il ne remplace pas les bancs
  publics : ses tests cachés sont produits par des mutations proches des sondes du juge, ce qui le rend optimiste
  pour un juge par sondes.

**Limites.** Une seule graine de tirage ; trois tours de mise au point sur le banc maison, tous rapportés ; les
fonctions de l'index du banc maison viennent du même jeu public que ses problèmes (12 quasi-copies) ; sur les bancs
publics, l'analyse des pertes sert à expliquer, aucune règle n'en a été tirée.

**Reproduire.** Banc maison : `python -m corpus.banc_corpus --count 600` (tests : `tests/test_banc_corpus.py`) ;
candidats, depuis `trainer/` : `python verifier.py corpus --k 100 --batch 96 --dtype bfloat16 --max_new 256 --workers
4 --passing_only --name verifier_corpus_k100` (RTX 3060, Docker requis). Tables et règles, sur processeur, par des
scripts ponctuels (`docs/etudes/scripts/53/`, avec `choix.txt` ; journaux dans
`out/analyses/53/`, hors dépôt) : `table_juge.py <banc>
dataset/code/voir/fonctions.jsonl 10 [--riches|--fuzz]` puis `juges.py <banc>[_riches|_fuzz]`. Mesures dans
`out/evals/` (`verifier_corpus_k100.jsonl`, `table_juge_*`, `juges_*`) ; MLflow : expérience `minimind-evolution`,
runs `verifier_corpus_k100` et `juges_*`.
