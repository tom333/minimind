# 47 — Apprendre à deux vitesses : une mémoire écrite vite, en RAM

**Question.** La fiche 46 a montré que des tables de n-grammes écrites vite (taux ×20) font gagner −0,084, et
qu'une table seize fois plus grande (537M paramètres) porte le gain à −0,119 sans coût de calcul. Idée : séparer
l'apprentissage en deux vitesses, le transformer lent pour les règles générales, des mémoires creuses écrites vite
pour les cas particuliers. Trois nouveautés à mesurer : la mémoire hors de la carte (en RAM, beaucoup plus grande),
une mémoire à adresses apprises (clés produit, fiche 09, cette fois écrite vite) et l'écriture par la surprise (pas
d'une ligne multiplié par la plus forte loss relative des tokens qui l'ont lue). Objectif : −0,25 à −0,30.

**Protocole.** Recette de la pile 6 (fiche 46) : 71M, 50M tokens, Muon, int8, graine 42, embeddings de valeurs, x0,
sauts en U, tête séparée, groupe rapide ×20, table de bi- et trigrammes externe (`model/ngram.py:NgramTable`) : lue
avant le passage avant, seules les lignes lues mises à jour après (Adam sans moment d'ordre 1, un second moment par
ligne), signe haché. Plus bas = mieux ; bruit de graine 0,012.

## Résultats

| Essai | Ce qui change | Loss à 50M tokens | Écart à la référence |
|---|---|---|---|
| Référence 71M (fiche 31) | — | 3,462 | — |
| Pile 6 (fiche 46) | table de 537M paramètres, sur la carte | 3,343 | −0,119 |
| **E1** | table de 2,1 milliards de paramètres (8,6 Go), **en RAM** | **3,333** | **−0,128** |
| E2 | E1 + mémoire à clés produit (262 144 lignes, couche 4, écriture ×20) | 3,335 | −0,127 |
| E3 | E1 + écriture par la surprise (pas jusqu'à ×4) | 3,347 | −0,115 |

Durée : ~26 min par essai, la table en RAM ne ralentit presque pas (7 min pour les 1 000 premiers pas, contre 6
sur la carte). E1 atteint la loss finale de la référence vers 35M tokens au lieu de 50M (~1,4 fois moins de données,
sans compter le refroidissement du taux qui lui manque à ce point).

### Essai long : le gain tient-il ?

Pile 6 sur 200M tokens (84 min), face à la référence au même calendrier (étude `regime`, 3,120) :

| Tokens lus | 21,8M | 43,5M | 87M | 109M | 131M | 152M | 174M | 200M |
|---|---|---|---|---|---|---|---|---|
| Référence | 3,937 | 3,720 | 3,515 | 3,433 | 3,339 | 3,251 | 3,175 | 3,120 |
| Pile 6 | 3,766 | 3,541 | 3,337 | 3,260 | 3,183 | 3,111 | 3,051 | 3,007 |
| Écart | −0,17 | −0,18 | −0,18 | −0,17 | −0,16 | −0,14 | −0,12 | −0,11 |

L'écart tient jusqu'à ~110M tokens puis se resserre pendant la descente finale du taux, et finit à −0,113 (−0,119
sur 50M) : ce n'est pas un simple démarrage plus rapide. La pile 6 atteint la loss finale de la référence à ~150M
tokens au lieu de 200M (×1,34), soit ~63 min au lieu de ~84 à débit égal.

### Variantes du mécanisme (50M tokens, face à la pile 6)

| Variante | Loss | Débit | Temps pour la loss de la référence | Facteur |
|---|---|---|---|---|
| Pile 6 (bi- et trigrammes, 64 valeurs par ligne) | 3,343 | 35,0k tokens/s | 17,1 min | ×1,41 |
| V1 : lignes de 256 valeurs, quatre fois moins nombreuses | 3,337 | 30,9k | 19,2 min | ×1,25 |
| V2 : vecteurs ajoutés aussi avant la sortie (`--ngram_out`) | 3,338 | 32,8k | 18,0 min | ×1,34 |
| V3 : bi-, tri- et 4-grammes, mémoire égale | 3,339 | 33,6k | 17,6 min | ×1,36 |
| V4 : + n-gramme à trous (t, t−2), mémoire égale (`--ngram_skips 2`) | 3,340 | 33,8k | 17,6 min | ×1,37 |

Toutes les variantes restent dans le bruit en loss (−0,003 à −0,006) et coûtent un peu de débit : la pile 6 reste
la plus rapide en temps réel. Le mécanisme est saturé sous cette forme.

## Conclusion

- **La mémoire hors carte marche** : 2,1 milliards de paramètres en RAM, presque sans coût de temps ; c'est la voie
  pour des tables qui dépassent la mémoire de la carte.
- **Mais la taille de la table de n-grammes sature** : ×16 (33M → 537M) rapportait −0,035 ; ×4 de plus, −0,009.
- **Les adresses apprises n'ajoutent rien** : même écrite vite, la mémoire à clés produit ne retient rien que les
  n-grammes ne retiennent déjà, à cette taille et sur ce budget (−0,02 au tout début, rien à la fin).
- **L'écriture par la surprise nuit** (+0,013) : pousser plus fort les lignes mal prédites ajoute du bruit.
- **Bilan de la méthode à deux vitesses** : −0,128, au-dessus du seuil de 0,1 mais loin du gros gain visé (−0,25 à
  −0,30). Tout le gain vient des tables de n-grammes écrites vite ; les deux idées nouvelles n'ont rien rapporté.

**Limites.** Une graine par essai ; 50M tokens ; une seule position et une seule taille pour la mémoire à clés
produit ; une seule forme d'écriture par la surprise.

**Reproduire.** Recette de la fiche 46 avec `--ngram_table_rows 16777216 --ngram_table_store cpu` (E1),
`--memory_layers 4 --memory_keys 512 --memory_lr_ratio 20` (E2), `--ngram_surprise 4` (E3) ; journaux dans
`out/vitesse/`.
