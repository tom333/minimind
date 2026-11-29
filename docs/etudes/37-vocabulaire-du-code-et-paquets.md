# 37 — Lire le code plus vite : vocabulaire étendu et entraînement par paquets

**Question.** Deux façons de traiter plus de texte par unité de calcul. Notre tokenizer, appris sur de la prose,
découpe mal le code : faut-il l'étendre ? Et lire le texte par paquets de plusieurs tokens au début de
l'entraînement (Patch-Level Training, Shao et al., ICLR 2025) divise-t-il le coût par deux, comme publié ?

**Principe.**
- *Vocabulaire* (`corpus/espaces.py`) : un token par suite de 2 à 32 espaces, ajouté au vocabulaire de 16 000. Les
  autres tokens gardent leur numéro ; un modèle déjà entraîné reçoit 31 lignes d'embedding, chacune initialisée à la
  moyenne des tokens qui l'écrivaient avant (`trainer/etendre_vocab.py`).
- *Paquets* (`--patch_size`, `--patch_ratio`) : pendant les deux premiers tiers des tokens, chaque position lit la
  moyenne des embeddings de 4 tokens et prédit les 4 tokens du paquet suivant, sur des lots 4 fois plus grands (même
  calcul par pas) ; le dernier tiers est lu token par token. Aucun paramètre nouveau.

**Protocole.** 21M (8 × 384), recette de référence, graine 42, RTX 3060. Vocabulaire : les mêmes 30 227 fichiers
Python (premier lot du corpus de code), découpés des deux façons ; 50M tokens chacun en fenêtres de 1 024 ; bits par
octet sur 1 000 fichiers de dépôts tenus à part, la seule mesure comparable entre deux découpages. Paquets : corpus
bilingue, 50M tokens en fenêtres de 340. Bruit : 0,012 de loss. Plus bas = mieux.

## Résultats

Le découpage du code (400 fichiers Python tenus à part) :

| Mesure | Vocabulaire actuel | Vocabulaire étendu | Repère |
|---|---|---|---|
| Caractères par token | 1,91 | 2,51 | 4,02 sur de l'anglais |
| Tokens qui ne sont que des espaces | 34 % | — | — |
| Tokens pour les mêmes fichiers | 1 475 171 | 1 120 049 (−24 %) | — |
| Prose découpée à l'identique | — | 400 documents sur 400 | — |

Test à 21M, mêmes fichiers, 50M tokens et 10 minutes chacun :

| Vocabulaire | Bits/octet, code Python | Bits/octet, code étiqueté (fiche à venir) |
|---|---|---|
| Actuel | 0,839 | 0,828 |
| **Étendu** | **0,783** | **0,775** |

Extension d'un modèle déjà entraîné (expert code 250M, 24 fichiers lus en entier) : prose anglaise 1,066 → 1,068 bit
par octet ; code 0,556 → 0,794 tant que les nouveaux tokens n'ont pas été appris.

Entraînement par paquets, 21M, corpus bilingue :

| Essai | Tokens lus | Pas | Durée | Loss |
|---|---|---|---|---|
| Témoin | 50M | 2 297 | 10 min | 3,656 |
| Paquets de 4, à tokens égaux | 50M | 1 148 | 6 min | 3,992 |
| Paquets de 4, à temps égal | 100M | 2 296 | 9 min | 3,659 |

## Conclusion

- **Le vocabulaire étendu est un gain net sur le code** : −0,056 bit par octet (−6,7 %) à calcul égal, sans rien
  changer à la prose. Il est retenu pour tous les experts et le modèle de départ : la couture (fiche 36) suppose que
  tous lisent la même suite de tokens. Un modèle déjà entraîné doit réapprendre l'indentation avec les nouveaux tokens
  (session 2 de l'expert code, à mesurer).
- **L'entraînement par paquets ne rapporte rien à 21M** : à temps égal, lire deux fois plus de texte par paquets ne
  fait que rejoindre le témoin (+0,003, dans le bruit) ; à tokens égaux, il perd 0,336. Le gain publié (même qualité
  pour deux fois moins de calcul, de 370M à 2,7 Md de paramètres) ne se retrouve pas à cette taille. Les
  architectures qui replient plusieurs tokens en un (pyramide, « Hourglass ») reposent sur la même idée : écartées
  pour l'instant.

**Limites.** Une graine ; 21M seulement ; un seul réglage des paquets (4 tokens, deux tiers du budget) ; vocabulaire
jugé sur du Python seulement.

**Reproduire.** `python -m corpus.espaces` ; `trainer/etendre_vocab.py ancien.pth nouveau.pth` ;
`train_pretrain.py --patch_size 4 --patch_ratio 0.667` ; essais `vocab-base`, `vocab-etendu`, `paquets-*` dans
l'expérience MLflow `minimind-essais`.
