# 43 — L'expert code nourri à Python-edu : première session

**Question.** L'expert code n'écrit presque aucune fonction juste (fiche 42 : 2 % et 0 % sur nos demandes). La
communauté attribue cette capacité au volume et à la qualité du code lu : un modèle de 350M lu sur 12 milliards de tokens
de Python filtré atteint 31,7 % sur HumanEval+. Notre expert progresse-t-il sur le banc public de référence quand on le
nourrit de Python éducatif, session après session, sur les crédits Colab ?

**Données.** `corpus/python_edu.py` : Python-edu (SmolLM-Corpus), fichiers de The Stack v2 notés au moins 4 sur 5 par
un classifieur de qualité éducative. Le jeu ne donne que des identifiants ; le contenu vient du stockage de Software
Heritage (accès anonyme), téléchargé sur une machine Colab sans GPU (0,08 unité/h, ~5 h). Sur 3,84M fichiers lus :
40 % écartés par les filtres (taille, lignes trop longues, pas de vrai code), 0,16 % écartés pour contamination (une
suite de 13 mots en commun avec HumanEval+ ou MBPP+), 25 échecs. Un dépôt sur cent est tenu à part. Résultat :
**2 010M tokens d'entraînement**, 2 000 fichiers de validation, 1 000 de test.

**Banc.** HumanEval+ (EvalPlus : 164 fonctions à compléter, tests renforcés), pass@1 en décodage glouton, programmes
exécutés dans le bac à sable Docker (`trainer/eval_humaneval.py`). Le prompt est donné sans ses blancs finaux
(convention de bigcode-evaluation-harness) : avec le saut de ligne final, SmolLM2 concluait le document dès le premier
token (0 %, 164 réponses vides). Étalonnage du banc sur deux modèles publiés : **SmolLM2-360M 9,8 %** (publié 10,4 %),
**Qwen2.5-Coder-0.5B 19,5 %** (publié 22,0 %), soit 1 et 4 problèmes d'écart.

**Protocole.** Départ : l'expert code de la fiche 38 (250M, 1 024 × 18, vocabulaire étendu aux espaces). Une session
Colab L4 : 180M tokens de Python-edu, blocs de 2 048 tokens, lots de 5 × 2 (20 480 tokens par pas), Muon 0,003 et AdamW
2e-4, préchauffage 2 %, descente en cosinus jusqu'à 2e-5. Débit moyen 15 900 tokens/s, 3 h 18 d'entraînement,
machine ouverte 3 h 37 : **8,22 unités** (8,55 avec le téléchargement). Le budget, prévu à 250M tokens, a été ramené à
180M au pas 2 500 pour que la descente du taux finisse dans la session (reprise exacte au même pas, même ordre des
données).

## Résultats

| Mesure | Avant (expert de la fiche 38) | Après la session | Repère |
|---|---|---|---|
| Perte sur les dépôts tenus à part (nats/token, plus bas = mieux) | 1,316 | **0,961** (−27 %) | baisse régulière : 1,226 → 1,117 → 1,068 → 1,021 → 0,961 |
| HumanEval+ pass@1 (plus haut = mieux) | 1,2 % (2/164) | **4,9 %** (8/164) | SmolLM2-360M 9,8 % ; Qwen2.5-Coder-0.5B 19,5 % |

Problème par problème : 8 gagnés, 2 perdus ; test exact de McNemar p = 0,11. Les deux perdus (`strlen`,
`max_element`) sont écrits en récursion, fausse d'une unité au cas de base, un style courant dans le code pédagogique.
Exemple gagné (`is_prime`) : cas 0, 1 et 2, nombres pairs, diviseurs impairs jusqu'à la racine carrée.

Notre généraliste 250M, mesuré sur le même banc : 0,0 %.

### Le modèle complet

L'assemblage retenu (fiche 41 : pivot, expert code, expert exécution, sorties mêlées par la porte apprise), avec
l'ancien puis le nouvel expert code branché à la place, porte non réentraînée (RTX 3060) :

| Banc (plus haut = mieux) | Ancien expert code | Nouvel expert code | Repère |
|---|---|---|---|
| HumanEval+ | 0,6 % (1/164) | **1,8 %** (3/164) | expert code seul : 1,2 % → 4,9 % |
| Demandes de fonctions en français, assemblage retenu | 3 % vues, 5 % nouvelles (fiche 42) | 10 % vues, 5 % nouvelles | — |
| Idem, pivot ajusté à l'appel au code (fiche 42) | 65 % vues, 5 % nouvelles | 88 % vues, 5 % nouvelles | familles vues : apprises par cœur |
| Programmes exécutés de tête (50 questions) | 72 % (fiche 41) | 68 % | ±7 points de bruit |

Le modèle complet perd 6 des 8 problèmes que l'expert réussit seul. Sur `is_prime`, il commence comme l'expert puis
dérive vers une suite de `if n <= 5: return True`. Diagnostic en lecture forcée des 164 solutions de référence (12 280
tokens) : la porte donne au code expert 53 % du poids, 35 % à l'expert exécution et 12 % au pivot, deux modèles bien
moins bons sur ce code (perte 1,73 et 1,80 nats/token contre 0,67 pour le nouvel expert). Le mélange perd ainsi
0,20 nats/token sur l'expert seul (0,872 contre 0,668), et une bonne partie du progrès de l'expert (−0,38) se perd en route :
le mélange ne gagne que 0,27 (1,146 → 0,872).

### La bascule : l'expert écrit seul le corps de la fonction

Passage de main par bascule plutôt que mélange (`trainer/discuter.py:answer_switch`) : le pivot écrit seul ; dès
qu'il a fermé la docstring d'une fonction, l'expert code écrit seul le corps, en ne lisant que l'étiquette, l'en-tête
et la docstring (son format d'entraînement), jusqu'à la fin de la fonction ; le pivot reprend ensuite la main
(processeur, un modèle à la fois). Demandes de fonctions en français, pivot ajusté à l'appel au code (fiche 42) :

| Système (plus haut = mieux) | Familles vues | Familles nouvelles | Tokens écrits par l'expert |
|---|---|---|---|
| Mélange, ancien expert (fiche 42) | 65 % | 5 % | — |
| Mélange, nouvel expert | **88 %** | 5 % | — |
| Bascule, ancien expert | 2 % | 0 % | 15 % |
| **Bascule, nouvel expert** | 68 % | **25 %** (10/40) | 28 % |

Familles nouvelles : bascule contre mélange avec le nouvel expert, p = 0,025 ; bascule avec le nouvel expert contre
l'ancien, p = 0,001 (test exact de Fisher). Familles vues : le mélange garde l'avantage (88 % contre 68 %, p = 0,014),
celui des solutions que le pivot a apprises par cœur. Sur HumanEval+, où le prompt est déjà l'en-tête et la docstring,
la bascule revient par construction à l'expert seul (4,9 %).

Échecs restants, côté pivot : sa traduction de la demande en docstring perd des conditions (« le nombre de mots
commençant par une voyelle » devient « Return the number of words in sentence. », que l'expert code fidèlement), et
les `assert` qu'il écrit après la fonction sont souvent faux (`even_numbers([-2, -6, 4, 3, 10]) == [-2, 6, 4]`).

## Conclusion

- **Premier mouvement de l'expert sur le banc public** : ×4 en une session (1,2 % → 4,9 %), cohérent avec la perte, qui
  baisse de 27 % sur du code jamais lu, et à moitié chemin de SmolLM2-360M.
- **Pas encore une preuve** : sur 164 problèmes, 2 → 8 reste dans la zone du hasard (p = 0,11). La perte, elle, est un
  signal solide ; les sessions suivantes diront si HumanEval+ suit.
- **Le mélange gaspille le progrès de l'expert** : 0,6 % → 1,8 % sur HumanEval+, et toujours 5 % sur les familles
  de fonctions nouvelles en français. La porte, apprise avec l'ancien expert et qui ne lit que l'état du pivot, laisse
  47 % du poids aux modèles moins bons sur le code.
- **La bascule le fait passer dans le système** : quand l'expert écrit seul le corps, le système complet écrit juste
  **25 % des fonctions de familles jamais vues** (5 % avec le mélange, 0 % avec l'ancien expert). Pour le code, le
  passage de main doit être une bascule, pas un mélange.
- **Le maillon faible devient le pivot** : il traduit mal la demande en docstring et écrit des tests faux. Pistes :
  faire vérifier les `assert` par l'expert exécution, et continuer les sessions de l'expert code.
- **Le budget le permet** : 180M tokens lus sur 2 010M ; le solde (69,85 unités) couvre ~8 sessions de ce type,
  ~1,6 milliard de tokens au total. C'est 7 fois moins que la recette de la communauté (12 milliards) : la courbe des
  sessions dira où l'on plafonne.

**Limites.** Une graine ; pass@1 glouton sur 164 problèmes (±3 à 4 points) ; perte « avant » calculée sur processeur en
float32, « après » sur GPU en bfloat16 (écart négligeable devant 0,36).

**Reproduire.** `python -m corpus.python_edu --tokens 2000000000` (machine Colab sans GPU) ; session :
`scripts/colab.sh lancer train expert-code-edu-s1 "--optimizer muon --muon_lr 0.003 --learning_rate 2e-4
--warmup_ratio 0.02 --weight_decay 0.1 --max_seq_len 2048 --batch_size 5 --accumulation_steps 2 --max_tokens 180000000
--packing 1 --use_compile 1 --seed 47 --hidden_size 1024 --num_hidden_layers 18 --from_dir auto
--from_weight expert-code-250m-s2-t0"` ; banc : `cd trainer && python eval_humaneval.py
expert-code-edu-s1=../out/experts/expert-code-edu-s1_1024.pth@../out/experts/fiche_250m_code.json` (Docker requis) ;
modèle complet : même commande avec `complet=../out/assemblage/pivot-appel_1024.pth@fiche --experts code=…,exec=…
--mix ../out/assemblage/mix_appel.pth --device cuda` ; bascule : `eval_appel_code.py
../out/assemblage/pivot-code_1024.pth@fiche --experts code=../out/experts/expert-code-edu-s1_1024.pth@fiche --switch
--device cpu`.
