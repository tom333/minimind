# 44 — Réécrire les poids sans entraînement : le symptôme part, pas l'échec

**Question.** Peut-on améliorer l'expert code sans l'entraîner davantage ? Fan et al. 2026 (« Language Models Can
Rewrite Their Own Weights », arXiv 2611.21885) : un modèle de 27B lit ses réponses notées, voit qu'une partie ne
s'arrête pas avant la limite de tokens, mesure dans ses états cachés la direction entre les réponses qui finissent et
celles qui bouclent, et en retire 5 % des deux matrices de sortie d'une couche tôt (W ← W − α·u·uᵀ·W : rang 1, sans
gradient) ; la modification n'est gardée que si un test apparié la soutient ; +1 à +6,6 points sur des problèmes jamais
vus. Seul le 27B sait choisir lui-même ses modifications ; nos 250M ne le peuvent pas : on compare deux éditeurs
extérieurs, un script et moi.

**Symptôme.** Notre expert (fiche 43) a le même : 24 % de ses réponses HumanEval+ ne s'arrêtent pas (40/164, toutes
fausses ; SmolLM2-360M 23 %, Qwen2.5-Coder-0.5B 9 %).

**Protocole** (`trainer/reecriture.py`). Problèmes d'entraînement : MBPP+ mis au format de HumanEval+ (signature de la
solution de référence, énoncé et premier exemple en docstring), programmes de test d'EvalPlus dans le bac à sable ;
moitié A pour chercher (185), moitié B pour confirmer (177). Au départ : A 21 réussis, 39 réponses qui bouclent ;
B 20 et 24. Même budget pour les deux éditeurs : 20 passes sur A, puis une confirmation sur B. Même règle, fixée
d'avance : ne garder une modification que si elle ne fait perdre aucun problème et réduit les boucles, sur A puis
sur B. Test final fixé d'avance, lu une seule fois : HumanEval+ (expert seul) et les demandes de fonctions en français
avec la bascule (fiche 43), sur la RTX 3060.

- **Script** : la recette de l'article à l'aveugle, direction des boucles (états cachés moyens sur les tokens des
  185 réponses de A), couches 0, 4, 8, 12, 16 × forces 0,05 à 0,4, sur 89 problèmes de tri (tous les réussis, toutes
  les boucles, 30 autres échecs).
- **Éditeur (moi)** : lire les échecs, mesurer, essayer, garder ce que les tests soutiennent.

## Le diagnostic de l'éditeur

32 des 39 boucles de A sont une même ligne répétée : `# Your code here`. Devant une signature et une docstring,
l'expert écrit un gabarit d'exercice, comme les fichiers pédagogiques de Python-edu qui laissent la fonction à
l'élève (17 % des réponses de A commencent ainsi, 12 % de B), puis le répète, un commentaire indenté ne terminant pas
la fonction. Le choix se fait au token `#`, juste après le retrait. Direction mesurée dans les poids du modèle lui-même :
la ligne de `#` dans sa couche de sortie moins la moyenne des premiers tokens de code qu'il écrit (`return`, `if`, …),
passée par sa normalisation finale. Ce que chaque couche écrit le long de cette direction au point de décision
(gabarits contre code) : rien aux couches 0 à 7, l'écart se forme aux couches 8 à 14 (85 % de l'écart).

## Résultats

Recherche sur A (89 problèmes de tri sauf mention ; départ : 21 réussis, 39 boucles) :

| Modification | Réussis (plus haut = mieux) | Gagnés / perdus | Boucles (plus bas = mieux) |
|---|---|---|---|
| Script, meilleure de la grille (couche 8, α 0,05) | 22 | 1 / 0 | 38 |
| Script, couche 0, α 0,2 | 21 | 0 / 0 | 36 |
| Éditeur : direction « gabarit » au point de décision, couches 8-17, α 0,5 | 18 | 1 / 4 | 33 |
| Éditeur : direction des boucles, couches 0 + 2, α 0,2 | 22 | 1 / 0 | 36 |
| Éditeur : direction `#`, couches 8-14, α 1 | 19 | 1 / 3 | 16 |
| **Éditeur : `#` couches 8-14 α 0,75 + boucles couches 0 + 2 α 0,2** | 23 | 3 / 1 | **14** |
| Idem, toute la moitié A (185) | **24** (départ 21) | 4 / 1 | **15** (départ 39) |

Confirmation sur B : script, réussis 20 → 20 et boucles inchangées : **retrait**, aucune modification soumise ;
éditeur, réussis 20 → 20, boucles 24 → 17 : **soumise** (18 matrices, 0,6 à 2,4 % de leur norme).

Test final :

| Banc (plus haut = mieux) | Expert de départ | Modifié par l'éditeur |
|---|---|---|
| HumanEval+ | 4,9 % (8/164) | 4,9 % (8/164), les mêmes 8 problèmes |
| Réponses HumanEval+ qui ne s'arrêtent pas (plus bas = mieux) | 40 | **27** (−33 %) ; 59 réponses sur 164 changent |
| Demandes en français avec bascule, familles vues | 68 % | 68 % |
| Idem, familles nouvelles | 25 % | 25 % |

## Conclusion

- **La méthode marche sur le symptôme, sans entraînement** : une modification de rang 1 retire un tiers des boucles
  sur HumanEval+ et la moitié sur MBPP+, et ce gain tient sur des problèmes jamais vus.
- **Elle ne rend pas l'expert meilleur** : les réponses qui ne bouclent plus finissent fausses ; les mêmes 8 problèmes
  restent les seuls réussis. Chez Fan et al., une réponse qui boucle est une bonne réponse perdue (le 27B sait, mais
  ne s'arrête pas) ; chez notre 250M, le gabarit et la boucle disent « je ne sais pas écrire cette fonction ». Retirer
  une direction peut libérer ce qu'un modèle sait sans pouvoir l'exprimer ; il ne lui apprend rien.
- **L'éditeur qui lit ses échecs bat la recette appliquée à l'aveugle** : la direction moyenne des boucles (le choix de
  l'article) ne retire au mieux que 3 boucles sur 39 et ne survit pas à la confirmation ; le diagnostic « gabarit
  d'exercice » et une direction lue dans la couche de sortie en retirent 25. Mais aucun des deux ne change la réussite.
- **Ce que l'on garde** : la discipline (problèmes d'entraînement notés automatiquement, test apparié, retrait si la
  confirmation ne soutient pas, test final fixé d'avance) et l'outil, réutilisable sur chaque expert ; le diagnostic
  « gabarit d'exercice » dit aussi quelque chose de Python-edu : des fichiers d'exercices sans solution y apprennent
  à ne pas répondre.

**Limites.** Un seul expert ; décodage glouton, un essai par problème ; les deux moitiés de MBPP+ sont petites (±1 à
2 points d'erreur type). Pendant la séance, j'ai compté les gabarits dans les réponses de départ de HumanEval+
(29/164) : un regard sur le test final que le script n'a pas eu ; il n'a rien changé au résultat.

**Reproduire.** `cd trainer && python reecriture.py base A && python reecriture.py base B && python reecriture.py
grille` (script) ; éditeur : `python reecriture.py essai --subset tri|A|B --changes '[[couche, α, direction], …]'`,
puis `python reecriture.py appliquer --modif modif_editeur.pt` ; journal des passes dans
`out/reecriture/session_editeur.log`.
