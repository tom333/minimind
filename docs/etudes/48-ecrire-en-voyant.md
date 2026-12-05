# 48 — Écrire en voyant : Python note chaque ligne pendant l'écriture

**Question.** L'expert code écrit du Python qui se lance aussi souvent que celui des modèles publics, mais 62 % de
ses fonctions rendent une valeur fausse sur les exemples de l'énoncé : il a lu du code sans jamais le voir tourner.
Idée : changer la source d'information. Chaque ligne d'une fonction réelle est suivie de ce qu'elle a fait sur un
exemple, calculé par Python ; au banc, Python tourne pendant que le modèle écrit et inscrit ces notes après chaque
ligne. Barre annoncée sur HumanEval+ (plus haut = mieux) : 15 % ou plus = changement de catégorie, moins de 8 % =
échec. Repères : expert 4,9 %, SmolLM2-360M 9,8 %, Qwen2.5-Coder-0.5B 19,5 %.

**Protocole.**
- *Corpus* (`corpus/voir.py`) : fonctions courtes du corpus local de code, lancées dans le bac à sable sur des entrées
  essayées (une liste fixe de valeurs simples et les constantes de la fonction). Un appel est gardé s'il ouvre un
  chemin de plus dans le corps ; la fonction, si au moins la moitié de ses lignes est atteinte. Chaque ligne du corps
  est suivie de `# → note` calculée par Python sur l'exemple : valeurs affectées aux trois premières exécutions,
  `rend X`, `oui`/`non` pour les conditions, `non atteinte`, `erreur : Type`. La note d'une ligne est l'effet de la
  fonction écrite jusqu'à cette ligne (ce que le banc peut recalculer pendant l'écriture). Témoin : les mêmes
  documents sans notes. 20 % de code ordinaire ajouté aux deux ; bancs publics écartés.
- *Volume* : 29 909 fonctions (1 611 avec des exemples de leur auteur), 87 733 appels, 412 518 lignes notées
  (25,8 % « non atteinte ») ; « voir » 15,0M tokens, témoin 10,9M, plus 3,7M de code ordinaire chacun.
- *Entraînement* : une session Kaggle de 3 h 57 (2×T4, un bras par carte), reprise de l'expert code, Muon 0,003 et
  AdamW 2e-4, 1,8 passe : 33,7M tokens (voir), 26,3M (témoin).
- *Banc* (`trainer/eval_voir.py`) : HumanEval+ (164 problèmes), glouton, trois modes. *Nu* : l'énoncé seul.
  *Exemple* : le premier exemple de l'énoncé recopié en tête du corps. *Voir* : l'exemple, puis Python dans la
  boucle, chaque ligne écrite notée avant la suivante. 121 problèmes ont un exemple utilisable, les 43 autres sont
  écrits en mode nu. Bruit : ±1,7 point (un problème = 0,6 point).

## Résultats

HumanEval+ pass@1 (plus haut = mieux), problèmes réussis entre parenthèses :

| Modèle | Nu | Exemple | Voir (Python dans la boucle) |
|---|---|---|---|
| Expert de départ | **4,9 %** (8) | 3,0 % (5) | — |
| Témoin (mêmes fonctions, sans notes) | 3,0 % (5) | 3,7 % (6) | — |
| Voir | 3,0 % (5) | 3,7 % (6) | 3,7 % (6) |

- En mode voir, 34 fonctions sur 121 rendent la valeur de l'exemple, mais 6 seulement passent les tests cachés.
- Sur 636 lignes notées, 16 erreurs et 208 « non atteinte » : le modèle écrit la ligne suivante comme si de rien
  n'était (exemple typique : `groups.remove('(')  # → erreur : AttributeError`, puis la branche suivante).
- Les deux entraînements arrêtent l'écriture sans fin : fonctions de plus de 30 lignes, expert 26, témoin 1, voir 0.
  Longueur médiane inchangée (6 lignes).

## Conclusion

- **Échec selon la barre annoncée** : 3,7 % avec Python dans la boucle, sous les 8 % et sous l'expert de départ
  (4,9 %, écart dans le bruit).
- **Les notes n'apportent rien** : voir et témoin font jeu égal dans tous les modes. Ce que l'entraînement a changé
  tient au code réel lui-même (des fonctions qui s'arrêtent), pas aux valeurs.
- **Voir sans savoir corriger** : le modèle reçoit l'information (une erreur, une valeur fausse) mais n'a jamais
  appris quoi en faire. Le corpus ne contenait que du code juste, dont les notes confirment chaque ligne ; aucune
  note n'y contredit ce que la fonction devait faire.

**Limites.** Une graine, une session de 1,8 passe ; entrées essayées simples, donc des notes souvent triviales ; pas
de notes d'erreur ni de valeur attendue différente de la valeur obtenue dans le corpus ; le pas « corriger au lieu de
retirer » proposé avec cette idée n'est pas testé.

**Reproduire.** `python -m corpus.voir --files 10 --code_share 0.2` ; session Kaggle (`scripts/kaggle.sh`,
`MINIMIND_KAGGLE_KERNEL=minimind-voir`, mode `paralleles`, un bras par corpus, départ `expert-code-edu-s1`,
`--max_tokens 33690000` pour voir et `26290000` pour le témoin) ; `cd trainer && python eval_voir.py
voir=poids.pth@fiche.json --mode voir|exemple|nu --device cuda`.
