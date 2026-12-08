# 64 — Le 2 Md creux : pré-tests de faisabilité (processeur, lien PCIe, vocabulaire du code, tables sûres)

**Question.** L'utilisateur, le 9 décembre : « reprenons notre modèle à 2Md, comment optimiser l'entraînement ?
quelles sont les pistes ? quel serait l'architecture ? », puis « lance P0 et P1 et en fonction, on lancera P2 ».
Proposition faite : un 2 Md creux. Le cœur (notre 250M : attention et FFN partagé, 1 024 × 18) vit sur la carte ;
20 experts par couche (demi-FFN SwiGLU 1 024 × 1 632, 5,01M paramètres chacun, 1 805M en tout), routage top-1, vivent
en mémoire vive avec leur état d'AdamW ; une copie int8 monte sur la carte, AdamW tourne sur le processeur avec une
mise à jour de retard. Chaque token ne traverse qu'environ 345M paramètres (1,36 fois le 250M), d'où un débit visé de
8 000 à 9 000 tokens/s. Avant d'écrire une à deux journées de code (P2), quatre conditions mesurées sans entraîner :
la mise à jour des experts tient-elle sur le processeur (P0.a) ? le lien PCIe cache-t-il les transferts (P1) ? un
vocabulaire du code raccourcit-il assez le code (P0.b, piste 4) ? les tables de n-grammes savent-elles assez souvent le
token suivant pour que ce token saute la moitié haute des couches (P0.c, piste 3) ?

**Protocole** (écrit avant toute mesure : `docs/etudes/scripts/64/choix.txt`, 9 décembre 10:31 ; ajout de 10:37 après
P0.a et P1, signalé comme tel). Repères communs : mise à jour de 20 480 tokens (celle des sessions de l'expert code) ;
débit visé 9 000 tokens/s (le plus exigeant pour cacher le travail annexe), soit T = 2,28 s de carte par mise à jour.
Processeur : AMD Ryzen 5 5500 (6 cœurs, DDR4) ; carte : RTX 3060 sur PCIe 3 × 16 (15,75 Go/s théoriques par sens).

## 1. P0.a — la mise à jour des experts tient sur le processeur : GO

AdamW et requantification int8 par ligne (le travail du processeur à chaque mise à jour), 5 fils, mesurés à 1/8 et
1/4 de la masse des experts et extrapolés à 1 805M (les deux tailles s'accordent à 2 et 4 % près, la règle demandait
15 %). Mémoire vive disponible au début de la mesure : 29,4 Go sur 62 (bureau, services et 15 Go de swap pris).

| Variante | Octets par paramètre | ns par paramètre | 1 805M mis à jour en | Taille max., temps | Taille max., mémoire | Taille max. |
|---|---|---|---|---|---|---|
| F32 : tout en float32 (AdamW fusionné de PyTorch) | 17 | 1,32 | 2,39 s | 1,72 Md | 1,37 Md | 1,37 Md |
| **C10 : maîtres float32 ; gradients, m, v en bfloat16** (boucle compilée) | 11 | **0,93** | **1,68 s** | 2,45 Md | 2,12 Md | **2,12 Md** |

Repères : T = 2,28 s (plus bas = mieux pour le temps) ; seuil GO 1 805M (plus haut = mieux pour la taille max.).

- **GO** : en C10, les 1 805M de paramètres d'experts se mettent à jour en 1,68 s, sous les 2,28 s de carte d'une mise
  à jour (26 % de marge) ; la taille max. vient de la mémoire (2,12 Md), pas du temps (2,45 Md).
- **Le tout-float32 ne passe pas** : 2,39 s et 17 octets par paramètre, 1,37 Md au plus. L'état compact est une
  condition, et son effet sur la convergence n'est pas mesuré ici.
- La requantification pèse un tiers du travail (0,14 s sur 0,42 s à 1/4). Une mise à jour de 15 100 tokens suffirait
  à cacher les 1 805M (les sessions en lisent 20 480).
- Sans verdict : à 6 fils, 0,95 ns par paramètre, pas mieux qu'à 5 (le calcul est limité par la mémoire) ; le
  sixième cœur reste à la boucle d'entraînement.

## 2. P1 — le lien PCIe cache les transferts : GO

| Débit (Go/s), mémoire épinglée | Vers la carte | Vers la mémoire vive |
|---|---|---|
| Seul, blocs de 10 / 100 / 200 Mo | 13,35 / 13,41 / 13,41 | 13,09 / 13,14 / 13,14 |
| Seul, 100 Mo non épinglés | 12,97 | 9,35 |
| **Les deux sens à la fois, la carte calculant** | **11,57** | **11,28** |

Repère : 15,75 Go/s théoriques par sens (plus haut = mieux).

- Par mise à jour, les gradients des experts descendent (3,61 Go) et leur copie int8 remonte (1,81 Go) : **0,48 s**,
  sous le seuil de 0,57 s (25 % de T) ; le calcul ne ralentit que de **0,8 %** (seuil 10 %). **GO.**
- Le lien rend 85 % du théorique seul, 72 % sous charge dans les deux sens.

### Lecture sans verdict : la couche d'experts coûte 1,7 fois le dense de même calcul

Aller et retour d'une couche, bfloat16, millisecondes (plus bas = mieux). Le débit visé supposait des experts aussi
efficaces que le dense de même calcul (rapport 1).

| Implémentation | 4 096 tokens | 20 480 tokens |
|---|---|---|
| Experts, un seul tenseur découpé par expert (mon premier code) | 61 à 66 | 98 à 105 |
| Experts, un tenseur par expert (boucle) | 14,8 | 53,9 |
| Experts, produits groupés à capacité fixe (1,25) | 14,6 | 53,9 |
| Dense de même calcul actif (1 632) | 6,1 à 6,3 | 29,3 à 31,4 |
| FFN partagé du 250M (3 264) | 11,8 à 12,7 | 56,2 à 59,7 |

- Mon premier code était 3,3 à 10 fois plus lent que le dense : en découpant un seul tenseur, le retour recrée un
  gradient pleine taille pour chaque expert. Remesuré (ajout de 10:37, dans le budget de P1) avec deux implémentations
  correctes, qui se valent : **1,7 fois le dense à 20 480 tokens, 2,3 fois à 4 096**.
- Conséquence : le débit estimé du creux passe de ~8 900 à ~7 500 tokens/s (estimation, pas une mesure) ; il faut de
  gros micro-lots, et un noyau de routage plus soigné reste à gagner.

## 3. P0.b — un vocabulaire continué raccourcit le code : GO

Vocabulaires appris sur 30M tokens de code (13 754 documents de la session 2 de l'expert code), mesurés sur ses
2 000 documents de validation (8,9 Mo) et sur la validation fr65 (français 5,2 Mo, anglais 3,0 Mo). Le décodage des
caches est exact (réencodé : 0 % d'écart). Facteur net = facteur brut corrigé du calcul de la couche de sortie, plus
grande.

| Vocabulaire | Taille | Code (tokens par octet) | Français | Anglais | Facteur brut sur le code | Facteur net |
|---|---|---|---|---|---|---|
| V0 : l'actuel | 16 031 | 0,403 | 0,260 | 0,252 | 1 | 1 |
| V1 : neuf, appris sur le code seul | 32 000 | 0,269 | **0,351** | 0,227 | 1,50 | 1,43 |
| V2 : l'actuel + 4 096 fusions de code | 20 127 | 0,308 | 0,258 | 0,248 | 1,31 | 1,29 |
| V2 : + 8 192 | 24 223 | 0,299 | 0,258 | 0,241 | 1,35 | 1,32 |
| **V2 : + 16 384** | 32 415 | **0,291** | 0,256 | 0,231 | 1,39 | **1,32** |

Repères : plus bas = mieux en tokens par octet ; seuil GO 1,3 sur le facteur net de la meilleure V2.

- **GO** : notre vocabulaire, prolongé de 16 384 fusions apprises sur le code (BPE continué), écrit le même code avec
  1,39 fois moins de tokens, 1,32 fois moins de calcul une fois payée la couche de sortie ; 8 192 fusions donnent
  presque autant (1,32).
- La prose n'y perd rien : une fusion ajoutée ne peut pas allonger un texte (français −1 %, anglais −8 %).
- Un vocabulaire neuf (V1) va plus loin sur le code (1,43) mais allonge le français de 35 % et oblige à réapprendre
  tous les embeddings : incompatible avec un départ de nos poids.

## 4. P0.c — les tables ne savent pas assez souvent : NO-GO

Tables de comptage sur 200M tokens d'entraînement (code : corpus de la session 2 ; prose : fr65). Un token est
« sûr » si le plus long contexte (1 à 3 tokens) vu au moins c fois donne un suivant qui en fait au moins une part τ.
Règle sur c ≥ 8 et τ = 0,95 ; f et p mesurés sur toute la validation (3,59M tokens de code ; amendement de 10:49,
écrit avant tout résultat de P0.c, sur la remarque de la relecture), L sur les 100 premières fenêtres, les seules lues
par le modèle (la fusion, point de départ actuel ; loss moyenne 1,480).

| Code, contexte vu au moins 8 fois | τ = 0,90 | **τ = 0,95** | τ = 0,99 |
|---|---|---|---|
| f : part des tokens sûrs | 15,1 % | **12,4 %** | 7,2 % |
| p : la table a raison | 94,8 % | **96,5 %** | 97,2 % |
| L : part de la loss du modèle portée par ces tokens | 3,8 % | **2,9 %** | 1,8 % |
| F : débit au plus, si ces tokens sautent les 9 couches du haut | ×1,078 | **×1,063** | ×1,035 |

Repères : seuils GO F ≥ 1,2 (il faut f ≥ ~35 %), p ≥ 0,9, L ≤ 0,10 ; plus haut = mieux pour f, p et F.

- **NO-GO** : la précision y est (96,5 %) et ces tokens portent peu de loss (2,9 %), mais ils sont trop rares :
  12,4 % des tokens de code, ×1,06 de débit au plus. Même la case la plus large (vu 2 fois, τ = 0,9) ne donne que
  17 % et ×1,09. La prose fait moins encore (5 % à c ≥ 8, τ = 0,95). La piste 3 est écartée sous cette forme.
- Mesure stable : sur les 100 fenêtres, f = 11,6 % et p = 96,7 % ; sur toute la validation, 12,4 % et 96,5 %
  (écarts de 6 % et 0,2 %, sous le seuil de 20 % fixé pour le signaler).
- F est un plafond : un token qui saute les couches du haut doit encore leur fournir ses clés et valeurs pour les
  tokens suivants.
- Lecture sans verdict : sur ces tokens où la table a raison à 96,5 %, le modèle a une loss moyenne de 0,37 nat (il
  leur donne ~0,69 de probabilité, moyenne géométrique). Les comptes savent mieux que lui sur ces tokens : c'est ce
  qu'exploitent les tables de la fiche 47, à l'entrée du modèle, pas un saut de couches.

## Décision pour P2

- **Faisabilité : GO.** La mise à jour des experts tient sur le processeur (P0.a) et les transferts se cachent (P1),
  à condition d'un état compact (C10) et d'une mémoire vive qui ne se remplisse pas davantage.
- **Pistes annexes** : le vocabulaire continué (piste 4) est GO, à tester à part pour ne pas brouiller la comparaison
  creux / dense ; les tables qui décident (piste 3) sont écartées sous cette forme.
- **Le coût par token, recalculé avec les mesures** (estimation, pas une mesure de bout en bout). Pour tenir en
  mémoire et garder la couche d'experts efficace, le creux doit lire un micro-lot de 20 480 tokens par mise à jour en
  recalculant les activations au retour. Par mise à jour : aller-retour du cœur 1,46 s (fiche 63), recalcul 0,49 s,
  experts 0,97 s (18 couches × 53,9 ms), leur recalcul 0,32 s, optimiseur du cœur 0,34 s ; soit 3,57 s, **~5 700
  tokens/s**, contre 11 400 pour le dense au même banc. Le creux coûte donc ~2 fois plus par token, et non 1,36.
- **Conséquence** : pour atteindre la loss finale du dense en 60 % de son temps (la règle proposée), le creux devra y
  arriver avec ~3,3 fois moins de tokens. Leviers pour baisser le coût : produits groupés en int8 (fiche 31 : −20 à
  −28 % de temps), routage fusionné, recalcul partiel ; ou un creux de 1,15 Md (10 experts par couche), qui
  tiendrait en mémoire sans recalcul (~6 700 tokens/s estimés).

**Limites.** Mesures de composants, pas d'entraînement : la qualité du creux (seul P2 la dit), l'effet de m et v en
bfloat16, celui d'une mise à jour de retard, la vitesse d'apprentissage des embeddings formés de leurs parties ne sont
pas mesurés. Points relevés par la relecture du code (aucun ne change un chiffre enregistré) :
- P0.a : extrapolé de 451M à 1 805M (linéaire, vérifié entre 226M et 451M). La mémoire disponible (29,4 Go) compte le
  cache récupérable et a été lue à un instant, bureau ouvert : les 1 805M demandent ~26 Go, le GO tient avec 17 % de
  marge seulement. Le tampon int8 n'était pas épinglé (choix.txt le voulait épinglé ; écart non mesuré, sans doute
  faible).
- P0.a et P1 mesurés séparément : AdamW est limité par la mémoire du processeur, et les copies PCIe (5,4 Go par mise
  à jour) passent par la même mémoire. Leur recouvrement n'est pas testé.
- P1 : le ralentissement de 0,8 % est probablement du temps de mise en file côté processeur, compté d'un seul côté
  (biais prudent). Boucle de calcul à deux produits bfloat16, pas le SwiGLU à trois ni les noyaux int8 des sessions.
  Couche d'experts : routeur aléatoire non entraîné (argmax, répartition proche de l'uniforme) ; la variante groupée
  calcule 25 % de plus (capacité 1,25) et laisse passer les tokens en excès par le seul FFN partagé.
- P0.b : le facteur net dépend du calcul actif. Il vaut 1,32 pour le creux (327,8M hors sortie) ; pour le 250M
  dense, le même vocabulaire donnerait 1,30 tout juste. Un seul corpus de code, celui de la session 2. Contrôle :
  V2 sans aucune fusion redonne exactement le décompte de V0 (3 584 697 tokens).
- P0.b et P0.c supposent la validation disjointe de l'apprentissage, quasi-doublons compris (licences, code
  recopié) ; des doublons gonfleraient un peu les gains de vocabulaire et la précision des tables.

**Coût.** Carte : 9 s pour P1, moins d'une minute pour la lecture refaite des experts. Processeur : P0.a 2 min 30
(5 et 6 fils), P0.b ~3 min, P0.c 16 min (dont 15 de lecture par le modèle), validation entière 1 min.

**Reproduire.** Depuis la racine, processeur seul (`CUDA_VISIBLE_DEVICES=''`) :
`python docs/etudes/scripts/64/adamw_cpu.py 5 out/evals/etude64_p0a_5fils.json` (et `6 …_6fils.json`),
`vocabulaire.py out/evals/etude64_p0b.json`, `tables_sures.py out/evals/etude64_p0c.json` puis
`tables_sures.py validation out/evals/etude64_p0c_validation.json` ; carte : `lien_pcie.py out/evals/etude64_p1.json`
puis `lien_pcie.py experts out/evals/etude64_p1_experts.json`. Règles : `docs/etudes/scripts/64/choix.txt`. MLflow :
expérience `minimind-bench-debit`, runs `etude64-*`.
