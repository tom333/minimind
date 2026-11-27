# 30 — Le terme tokens : le même à toutes les tailles, mais il ne se transporte pas

**Question.** Sur la RTX 3060, un budget de 4 h fixe le produit poids × tokens traités. Une partie de la loss ne dépend
que des tokens lus. Peut-on la payer sur un petit modèle, moins cher, puis agrandir le modèle sans la repayer ?

**Protocole.**
1. *Loi* ajustée sur sept essais partis de zéro, même recette (Muon), même corpus, même tokenizer : 21M, 71M et 150M
   paramètres à 50M et 200M tokens, plus le 71M à 1 milliard de tokens.
2. *Croissance* (`trainer/croissance.py`) : un modèle entraîné est agrandi en largeur et en profondeur sans changer ce
   qu'il calcule (écart relatif des scores inférieur à 2·10⁻⁴). Ses poids occupent le coin des matrices du grand modèle ;
   les dimensions ajoutées au flux résiduel partent de zéro ; ce qui les lit est aléatoire ; ce qui y écrit est nul ;
   les blocs ajoutés sont neutres ; les gains des normes sont corrigés.
   - *Tôt* : le 21M entraîné sur 200M tokens est agrandi en 71M, puis entraîné 50M tokens, à deux taux d'apprentissage.
   - *Tard* : notre 71M de 8 h (1 milliard de tokens) est agrandi en 152M, puis entraîné 50M tokens. Témoin : le même
     71M non agrandi, mêmes 50M tokens, même calendrier.

Bruit : 0,012. Plus bas = mieux.

## Résultats

Loi des essais partis de zéro (N = paramètres, D = tokens lus), écart maximal de 0,004 sur les sept points :

    loss = 2,398 + 0,485 × (N / 71M)^−0,279 + 0,578 × (D / 50M)^−0,641

| Modèle | 50M tokens | 200M tokens | Chute | Durée réelle pour 200M tokens |
|---|---|---|---|---|
| 21M | 3,655 | 3,323 | −0,332 | 39 min |
| 71M | 3,462 | 3,120 | −0,342 | 96 min |
| 150M | 3,375 | 3,028 | −0,347 | 196 min |

Vérification hors ajustement (27/11) : 150M entraîné en int8 (fiche 31) sur 270M tokens, 3 h 33. La loi donnait
2,99 ; mesuré : **2,983**.

Au même nombre de tokens, l'avance du 150M sur le 71M vaut −0,076 après 250 mises à jour (5M tokens), −0,062 à 22M
tokens et −0,092 à 196M : les courbes sont parallèles dès le début.

Croissance tôt (21M → 71M, puis 50M tokens) :

| Modèle | Loss | Durée totale |
|---|---|---|
| Agrandi, taux d'apprentissage réduit | **3,255** | 67 min |
| Agrandi, taux plein | 3,322 | 65 min |
| Repère : 71M de zéro, même durée (loi, entre deux mesures) | ~3,19 | 67 min |
| Repère : 71M de zéro, 50M tokens (mesuré) | 3,462 | 28 min |
| Repère : transmission totale (loi) | 3,09 | — |

Croissance tard (71M de 8 h → 152M, puis 50M tokens) :

| Modèle | Loss | Durée |
|---|---|---|
| Départ | 2,967 | — |
| Témoin, non agrandi | 2,941 | 26 min |
| **Agrandi** | **2,931** | 59 min |
| Repère : transmission totale (loi) | 2,875 | — |

Au pas 250, la loss remonte de 0,13 (tôt, taux réduit) et de 0,22 (tard, témoin compris : 2,967 → 3,186).

## Conclusion

- **Le terme tokens est le même à toutes les tailles** : de 21M à 150M, la chute entre 50M et 200M tokens ne varie que
  de 0,015, et l'avance d'un modèle plus grand est acquise dès les 250 premières mises à jour.
- **Il ne se transporte pas par croissance.** Tôt, les 200M tokens du 21M valent 50M tokens pour le 71M : 25 % de
  transmission, quand la rentabilité en demande 40 % (le 21M ne lit les tokens que 2,5 fois moins cher que le 71M). À
  durée égale, l'agrandi perd 0,07. Tard, 81M de poids ajoutés rapportent 0,010, dans le bruit, pour 2,2 fois le
  temps : 10 % de l'avantage de taille prévu.
- **Redémarrer l'entraînement coûte cher** : la moitié des 50M tokens sert à revenir au point de départ.
- **L'avance d'un grand modèle semble tenir à son départ aléatoire** : parti de zéro, il la prend en 250 mises à jour ;
  agrandi, ses dimensions ajoutées à zéro n'en prennent que 10 % en 2 297. C'est une interprétation, pas une mesure.
- **Notre run de 8 h n'avait pas fini sa descente** : le témoin gagne 0,026 en 50M tokens à taux plus bas, là où la loi
  prévoit 0,003.
- **Correction d'une estimation antérieure** : avec les débits réels (évaluations comprises), le meilleur modèle de
  4 h finit vers 3,00, pas 2,97 ; l'optimum est plat entre 100M et 150M paramètres. Avec l'int8, plus rapide, l'essai
  réel donne 2,983 en 3 h 33 (repère : 2,967 pour le 71M en 7 h 54).

**Limites.** Une graine par essai. Le protocole de croissance a deux défauts : le petit modèle avait fini sa descente du
taux d'apprentissage avant d'être réchauffé, et les dimensions ajoutées partent de zéro. Les méthodes publiées de
croissance (empilement de couches, clonage de neurones) les évitent ; elles ne sont pas testées ici. La loi repose sur
trois tailles et trois budgets.

**Reproduire.** Études `taille_21m.yaml`, `croissance.yaml`, `croissance_150m.yaml` ; `python croissance.py poids.pth
--tokenizer … --source … --cible … --nom …` (voir l'en-tête du script).
