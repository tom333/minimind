# 31 — Entraîner en entiers : 8 bits sans perte et plus vite, 4 bits et ternaire perdants

**Question.** Les cœurs tensoriels de la RTX 3060 calculent en entiers bien plus vite qu'en bf16. Peut-on entraîner
sur ce chemin sans perdre en qualité, et gagner du temps d'entraînement réel ? Jusqu'où descendre : 8 bits, 4 bits,
ternaire ?

**Principe.** Une couche linéaire fait trois produits par pas : la sortie, le gradient d'entrée et le gradient des
poids. Chacun passe en entiers en arrondissant ses deux facteurs avec une échelle par ligne, prise le long de la
dimension sommée ; le produit entier se remet alors exactement à l'échelle. Les poids gardent leur valeur précise
pour l'optimiseur ; les gradients sont arrondis au hasard (sans biais). Embedding et couche de sortie restent en bf16.
4 bits : valeurs de −7 à 7 passées dans le produit int8 (résultat exact d'un produit 4 bits ; la vitesse des cœurs
4 bits se mesure à part, avec CUTLASS). Ternaire : poids −1/0/+1, exacts sur 4 bits.

**Protocole.** 71M, recette de référence, 50M tokens, même graine ; bruit 0,012, plus bas = mieux. Durées réelles,
évaluations comprises. « Temps bf16 pour la même loss » : tokens dont le bf16 a besoin pour atteindre la loss de la
variante (loi de la fiche 30), convertis à sa vitesse.

## Résultats

Débit brut des produits de matrices (mille milliards d'opérations par seconde, plus haut = mieux) :

| Forme | bf16 | int8 | int4 | int8 creux 2:4 | int4 creux 2:4 |
|---|---|---|---|---|---|
| Carré 8 192 | 24,9 | 82,3 (cuBLAS) | 133,0 | 102,6 | 185,3 |
| 71M, FFN montée | 21,8 | 50,6 | 66,1 | 57,3 | 77,5 |
| 150M, FFN montée | 23,4 | 58,5 | 74,3 | 64,0 | 89,1 |

Qualité et durée (71M, 50M tokens) :

| Variante | Durée | Loss | Temps bf16 pour la même loss |
|---|---|---|---|
| bf16 | 28,1 min | 3,462 | — |
| int8, opérations PyTorch | 27,7 min | 3,464 | 28 min |
| **int8, noyaux Triton** | **24,1 min** | **3,462** | 28 min |
| Ternaire, activations 16 bits | 26,4 min | 3,562 | 22 min |
| 4 bits* | 27,3 min | 3,679 | 17 min |
| 4 bits, rotation de Hadamard des produits* | 44,4 min | 3,726 | 16 min |
| Ternaire 4 bits* | 27,3 min | 3,727 | 16 min |
| Ternaire 4 bits, rotation de l'entrée* | 39,4 min | 3,701 | 16 min |

\* durée d'un calcul 8 bits (PyTorch n'expose pas les cœurs 4 bits).

150M (lot 32 × 2), 50M tokens : bf16 3,375 en 60,5 min ; **int8, noyaux Triton : 3,376 en 46,5 min (−23 %)**.

Où part le temps d'un pas du 71M (temps de carte) :

| Poste | bf16 | int8, opérations PyTorch | int8, noyaux Triton |
|---|---|---|---|
| Produits des blocs | 290 ms (bf16) | 139 ms (int8) | 141 ms (int8) |
| Arrondis sur 8 bits | — | ~150 ms | ~100 ms |
| Reste (sortie, Muon, normes, attention) | ~310 ms | ~290 ms | ~275 ms |
| Total | 600 ms | 576 ms | 516 ms |

## Conclusion

- **Le 8 bits est sans perte et, avec des noyaux dédiés, plus rapide** : même loss à 0,002 près à chaque évaluation,
  −14 % de temps sur le 71M et −23 % sur le 150M. Le gain grandit avec la taille, parce que les produits de
  matrices y pèsent plus lourd.
- **Le gain tenait aux noyaux, pas au format** : composé d'opérations PyTorch, l'arrondi mangeait tout le gain des
  produits. Trois noyaux Triton le récupèrent : arrondi par ligne en une passe, arrondi par colonne qui écrit
  directement la transposée, produit int8 avec remise à l'échelle intégrée (repris de torchao, licence BSD).
- **Le 4 bits et le ternaire perdent** : +0,22 pour le 4 bits, +0,27 pour le ternaire 4 bits, l'équivalent de 40 %
  des tokens. Sur nos formes, les cœurs 4 bits ne vont que 1,4 à 1,65 fois plus vite que l'int8, et le mode creux 2:4
  n'apporte que 17 à 35 % : rien qui compense.
- **La rotation de Hadamard aide le ternaire (−0,026) mais aggrave le 4 bits** quand elle porte sur les trois
  produits (+0,05), et coûte 45 à 60 % de temps sous forme de produit de matrices.
- **Pistes essayées sans gain** : regrouper les projections q/k/v et porte/montée (~1 %, retiré) ; plusieurs lignes
  par programme d'arrondi (plus lent) ; couche de sortie en int8 (−8 %).

**Limites.** Une graine par variante ; 50M tokens. Les publications qui annoncent un 4 bits sans perte (NVFP4,
Quartet) utilisent des échelles par blocs de 16 à 32 valeurs, appliquées par le matériel des cartes Blackwell, et
BitNet v2 ne passe au 4 bits qu'en fin d'entraînement ; ni l'un ni l'autre n'est testé ici. Les arrondis restent
deux fois au-dessus de leur coût minimal en mémoire.

**Reproduire.** `--int8 all` (`--int_bits 4`, `--int_hadamard 1`, `--ternary row`) ; `model/int8.py`,
`model/int8_triton.py` ; études `int8.yaml`, `int4.yaml`, `ternaire_4bits.yaml`, `int8_triton.yaml` ;
`trainer/bench_speed.py`.
