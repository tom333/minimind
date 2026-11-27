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

Suite (après-midi du 27/11), int8 par défaut :

| Mesure | Résultat | Repère |
|---|---|---|
| Arrondi par ligne confié à torch.compile (fusionné avec la norme ou l'activation) | −0,7 % (71M) et −1,2 % (150M) de temps de carte par pas | noyau Triton dédié |
| 71M, entraînement réel, version finale | **22,5 min**, loss 3,463 | bf16 28,1 min, 3,462 (−20 %) |
| Muon à 4 itérations de Newton-Schulz au lieu de 5 | 22,9 min, loss 3,459 : aucun gain de temps mesurable | 5 itérations : 22,5 min, 3,463 |
| Muon à 3 itérations | 23,0 min, loss 3,479 (+0,016, au-dessus du bruit) | idem |
| Pas complet au banc, même séance : 71M / 150M / ~320M (24 × 1 024, lot 16) | +19 % / +20 % / **+28 %** de débit | bf16 |
| Essai de 4 h : 150M, 270M tokens (26 % du corpus) | **3 h 33, loss 2,983** ; 1,050 bit par octet en moyenne sur les cinq jeux de test | 150M bf16, 200M tokens : 3 h 16, 3,028, 1,075 ; 71M bf16, 1 Md de tokens : 7 h 54, 2,967, 1,041 |

Phases d'un pas, chronométrées une à une (`trainer/profile_components.py`, soir du 27/11) :

| Modèle, lot | Aller | Retour | Mise à jour | Pas complet | Débit |
|---|---|---|---|---|---|
| 71M, 64 séquences, int8 | 128 ms | 272 ms | 85 ms | 477 ms | 45 600 tokens/s |
| 71M, 64 séquences, bf16 | 172 ms | 353 ms | 89 ms | 612 ms | 35 500 tokens/s |
| 150M, 32 séquences, int8 | 115 ms | 259 ms | 202 ms | 570 ms | 19 100 tokens/s |
| 150M, 32 séquences, bf16 | 174 ms | 349 ms | 202 ms | 720 ms | 15 100 tokens/s |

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
  par programme d'arrondi (plus lent) ; couche de sortie en int8 (−8 %) ; Muon à 4 ou 3 itérations (aucun gain de temps
  mesurable, 3 itérations dégradent la loss). Confier l'arrondi par ligne au compilateur : −1 %, gardé.
- **Le gain grandit avec la taille** : +19 % de débit au banc pour le 71M, +20 % pour le 150M, +28 % pour un ~320M.
- **L'int8 accélère l'aller et le retour, pas la mise à jour** : −26 % et −23 % sur le 71M, −34 % et −26 % sur le
  150M. La mise à jour (Muon) ne dépend pas du lot : elle pèse 35 % du pas du 150M à 32 séquences, 21 % quand la
  recette cumule deux lots.
- **En 3 h 33, le 150M en int8 arrive à 0,016 du 71M de 7 h 54** (2,983 contre 2,967), et bat sur les cinq jeux de
  test le 150M bf16 de 3 h 16, qui n'avait lu que 200M tokens.

**Limites.** Une graine par variante ; 50M tokens. Les publications qui annoncent un 4 bits sans perte (NVFP4,
Quartet) utilisent des échelles par blocs de 16 à 32 valeurs, appliquées par le matériel des cartes Blackwell, et
BitNet v2 ne passe au 4 bits qu'en fin d'entraînement ; ni l'un ni l'autre n'est testé ici. Les arrondis restent
deux fois au-dessus de leur coût minimal en mémoire.

**Reproduire.** `--int8 all` (défaut automatique sur carte Ampere en bf16 ; `--int8 ""` pour le bf16) (`--int_bits 4`, `--int_hadamard 1`, `--ternary row`) ; `model/int8.py`,
`model/int8_triton.py` ; études `int8.yaml`, `int4.yaml`, `ternaire_4bits.yaml`, `int8_triton.yaml`, `muon_ns.yaml` ;
`trainer/bench_speed.py`.
