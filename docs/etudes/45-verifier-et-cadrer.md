# 45 — Vérifier son code et cadrer les modèles : le maillon faible est l'analyste

**Question.** Sans entraînement, le système peut-il tirer davantage de l'expert code (fiches 43 et 44) ? Deux leviers :
le système vérifie son propre code (plusieurs corps candidats, exécutés sur les exemples de l'énoncé) ; et, au lieu de
laisser le pivot décider seul du routage, les modèles sont cadrés par un processus écrit d'avance, à la manière de
CrewAI (pour la philosophie, pas pour la bibliothèque) : des rôles, des tâches au résultat attendu, des garde-fous,
un enchaînement fixe.

## 1. Le système vérifie son code (`trainer/verifier.py`)

L'expert écrit sa réponse gloutonne et 10 tirages (température 0,8, top-p 0,95) ; chaque candidat est exécuté dans le
bac à sable sur les exemples de l'énoncé (lignes `>>>` ou « f(x) ==> y » de la docstring de HumanEval+, l'assert
d'exemple de MBPP+), jamais sur les tests cachés ; le système garde le premier qui les passe, sinon le glouton.
Vérificateur contrôlé sur les solutions de référence : 120/122 passent leurs exemples sur HumanEval+ (les 2 autres
sont des erreurs connues du jeu), 351/351 sur MBPP+.

| Banc (plus haut = mieux) | Glouton | **Système qui vérifie** | Plafond (un des 11 candidats juste) |
|---|---|---|---|
| HumanEval+ (164) | 4,9 % | **7,9 %** | 9,1 % |
| MBPP+ (362) | 11,3 % | **18,8 %** | 22,1 % |

La sélection retrouve 13 des 15 bons candidats possibles sur HumanEval+, 68 des 80 sur MBPP+ ; des exemples peu
nombreux laissent passer des candidats faux (14 et 95 fois, le candidat choisi passe les exemples et rate les tests
cachés).

## 2. L'atelier (`trainer/atelier.py`)

Rôles : l'analyste (pivot) écrit la spécification (étiquette, signature, docstring anglaise) ; le développeur (expert
code) écrit 11 corps (garde-fous : compile, se termine, autre chose qu'un gabarit) ; le testeur exécute les candidats
sur les appels des assert de l'analyste (sans leurs valeurs attendues, souvent fausses) et groupe les candidats par
comportement ; le relecteur (pivot) dit si un comportement (« f(x) renvoie y ») est celui que la demande attend
(probabilité de « Oui » plutôt que « Non »). Demandes de fonctions en français (fiche 42), mêmes candidats pour tous
les choix :

| Choix (plus haut = mieux) | Familles vues | Familles nouvelles |
|---|---|---|
| Glouton : la bascule seule (fiche 43) | 68 % | 25 % |
| Comportement majoritaire, un appel d'exemple | 80 % | 28 % |
| Majoritaire, jusqu'à 5 appels (97 demandes sur 100 en ont un, 67 avant) | 78 % | 28 % |
| Majoritaire + valeurs attendues de l'analyste | **83 %** | 12 % |
| Relecteur seul | 22 % | 15 % |
| Majoritaire × relecteur | 72 % | 28 % |
| Plafond (un des 11 candidats juste) | 95 % | 50 % |

Le relecteur ne distingue rien : probabilité de « Oui » 0,56 pour les comportements justes comme pour les faux. Les
valeurs attendues de l'analyste aident sur les familles vues, qu'il a apprises par cœur, et nuisent sur les nouvelles,
qu'il invente.

**Pourquoi la majorité se trompe.** Sur les 8 familles nouvelles, l'analyste reprend le nom et la docstring de la
famille apprise la plus proche : « compte les consonnes » → `count_vowels`, « Count the vowels of a string. » ;
« vérifie si une liste est triée » → `is_prime(values)`, « Return True if the list is a list. » ; « somme des nombres
pairs » → « Return the sum of the numbers of a list. ». Seules 2 familles sur 8 reçoivent une spécification fidèle.
Le développeur code fidèlement la mauvaise spécification ; les candidats justes sont des écarts heureux.

## Conclusion

- **Vérifier son code paie, sans entraînement** : +3 points sur HumanEval+, +7,5 sur MBPP+ (×1,7), quand l'énoncé
  donne des exemples.
- **Cadrer les modèles paie sur ce qu'ils savent** : familles vues 68 % → 80-83 %. Sur les familles nouvelles,
  25 % → 28 % seulement.
- **Le maillon faible est l'analyste** : à 250M, le pivot ne comprend pas une demande nouvelle, il la ramène à une
  famille apprise. Aucune sélection ne corrige une spécification fausse, et le pivot ne sait pas non plus juger un
  résultat. Le cadrage montre où agir : la traduction de la demande en spécification.

**Limites.** Une graine de tirage ; 40 demandes de familles nouvelles, 8 familles (±7 points) ; un seul pivot.

**Reproduire.** `cd trainer && python verifier.py humaneval|mbpp` ; `python atelier.py` (RTX 3060, Docker requis).
