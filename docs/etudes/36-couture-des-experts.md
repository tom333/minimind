# 36 — Faire communiquer des experts : la couture

**Question.** Des experts entraînés séparément peuvent-ils s'échanger leurs états internes, et faire ainsi mieux que
le simple routage de la fiche 32, où un seul expert lit chaque texte ?

**Principe.** Branch-Train-Stitch (Zhang et al., EMNLP 2025), `trainer/couture.py`. Une base et ses experts, tous
gelés, lisent le même texte bloc par bloc. Tous les deux blocs, une couche de couture : alternativement, la base mêle
à son état une projection de l'état de chaque expert (porte softmax entre modèles, par dimension), puis chaque expert
mêle à son état une projection de celui de la base (porte sigmoïde). La dernière couture ramène les experts dans la
base, dont la sortie est celle de l'ensemble. Les portes ne lisent que l'état de la base : rien ne leur dit la langue
du texte. Projections à l'identité et portes à zéro au départ ; seules les coutures apprennent.

**Protocole.** Test de mécanisme à 71M : notre 71M de 8 h (base) et ses deux experts de la fiche 32 (français, 32,8M
tokens de plus ; anglais, 17,2M), cousus après les blocs 2, 4, 6 et 8 (10,6M paramètres appris, 214M gelés). Coutures
entraînées sur 10M tokens du corpus bilingue (13,5 min sur la RTX 3060, AdamW 3e-4). Loss de validation par langue sur
les 2 000 documents habituels. Bruit : 0,012. Plus bas = mieux.

## Résultats

| Système | Modèles lus par token | Loss | Loss FR | Loss EN |
|---|---|---|---|---|
| Base seule (71M de 8 h) | 1 | 2,967 | 2,823 | 3,228 |
| Expert français seul | 1 | 3,080 | 2,781 | 3,624 |
| Expert anglais seul | 1 | 3,514 | 3,709 | 3,157 |
| Routage par langue (fiche 32) | 1 | 2,914 | 2,781 | 3,157 |
| Couture, avant entraînement | 3 | 2,929 | 2,790 | 3,180 |
| **Couture, après entraînement** | 3 | **2,878** | **2,740** | **3,129** |

Portes, part de chaque modèle dans l'état de la base (moyenne sur les dimensions et sur les tokens de chaque langue) :

| Couture | Texte français : base / expert FR / expert EN | Texte anglais : base / expert FR / expert EN |
|---|---|---|
| Après le bloc 4 | 0,67 / 0,19 / 0,15 | 0,68 / 0,16 / 0,16 |
| Après le bloc 8 (sortie) | 0,45 / **0,39** / 0,16 | 0,40 / 0,14 / **0,45** |

## Conclusion

- **La couture bat le routage de 0,036** (trois fois le bruit), dans les deux langues : −0,041 en français et −0,028
  en anglais face au bon expert seul. La base et l'expert, lus ensemble, en savent plus que l'expert seul.
- **Les portes trouvent seules le bon expert** : à la dernière couture, l'expert de la langue du texte pèse 0,39 à
  0,45, l'autre 0,14 à 0,16, sans que rien ne leur donne la langue.
- **Le prix** : trois modèles lus par token (calcul ×3 à l'usage) contre un pour le routage.
- C'est le mécanisme de la voie retenue le 29/11 : des experts entraînés séparément, réunis ensuite.

**Limites.** Une graine ; test à 71M (pas un verdict) ; les experts sont des copies d'une même base, ce qui permet de
partir de projections à l'identité ; mesure sur la validation, pas sur les jeux de test ; experts découpés par langue,
qui ont peu à s'apprendre (le gain devrait être plus net entre compétences qui se combinent).

**Reproduire.** `cd trainer && python couture.py base=../out/experts/s71_768.pth
fr=../out/etude_experts-71m/experts-71m-t3_768.pth en=../out/etude_experts-71m/experts-71m-t2_768.pth`.

## À 250M : le modèle de départ et l'expert code (30/11)

**Protocole.** Notre 250M généraliste (2 sessions, 6 h 26) et l'expert code de la fiche 38 (session 2), tous deux au
vocabulaire étendu (fiche 37 ; le modèle de départ n'a pas appris les nouveaux tokens), cousus après les blocs 3, 6, 9,
12, 15 et 18 (15,7M paramètres appris, 507M gelés). Coutures entraînées sur 10M tokens (40 % de français, 20 %
d'anglais, 40 % de code), lots de 8 blocs de 340 tokens, 32 à 36 min sur la RTX 3060. Validation par groupe : 600
documents français, 300 anglais, 600 de code tenus à part, et 300 questions-réponses Stack Exchange jamais lues (prose
et code mêlés). Deux sorties : la tête du modèle de départ seule (comme dans l'article), ou un mélange appris, token
par token, des têtes des deux modèles, chacune lisant l'état propre de son modèle (`--mix_heads 1`).

| Système | Loss | Français | Anglais | Code | Questions-réponses |
|---|---|---|---|---|---|
| Modèle de départ seul | 3,086 | 2,565 | 3,124 | 3,305 | 3,668 |
| Expert code seul | 2,622 | 4,783 | 3,172 | 1,251 | 3,268 |
| Meilleur des deux par groupe (routage idéal) | 1,968 | 2,565 | 3,124 | 1,251 | 3,268 |
| Couture, tête du modèle de départ | 2,097 | 2,550 | 3,083 | 1,503 | 3,336 |
| **Couture, mélange des têtes** | **1,957** | **2,541** | **3,065** | **1,260** | **3,243** |
| Témoin : mélange des têtes seul, sans couture (18 min) | 1,965 | 2,569 | 3,083 | 1,255 | 3,251 |

Part de la tête de l'expert code dans la sortie mélangée : 0,99 sur le code, 0,83 sur les questions-réponses, 0,50 sur
l'anglais, 0,03 sur le français.

- **Avec la tête du modèle de départ seule, l'ensemble perd 0,25 sur le code** : il reprend l'état de l'expert (porte
  à 0,98) mais le décode avec une tête qui n'a jamais appris le code.
- **Avec le mélange des têtes, l'ensemble égale ou bat le meilleur modèle sur chaque domaine** : français −0,024,
  anglais −0,059, code +0,009 (dans le bruit), questions-réponses −0,025. Il bat le routage idéal, qui connaît pourtant
  le domaine de chaque texte (1,957 contre 1,968).
- **Le gain sur les questions-réponses, où prose et code se mêlent, est celui que seule la collaboration peut
  donner** : aucun des deux modèles seul ne fait mieux que 3,268.
- Prix : les deux modèles lus pour chaque token (calcul ×2 à l'usage), 15,7M paramètres de couture.
- **Le témoin sans couture fait presque aussi bien** : l'essentiel du gain vient du choix, token par token, du modèle
  qui écrit (déjà −0,017 sur les questions-réponses face au meilleur modèle seul). Les échanges d'états internes
  n'ajoutent que −0,028 en français et −0,018 en anglais (deux fois le bruit), rien de mesurable sur le code (+0,005) ni
  sur les questions-réponses (−0,008). Ce gain sur la prose peut venir de la capacité ajoutée (15,7M paramètres appris
  sur ce mélange) plutôt que de l'expert code lui-même.
- **Conclusion pratique** : à cette taille et avec 10M tokens d'entraînement des coutures, l'assemblage efficace est un
  mélange appris des sorties des experts ; les coutures sont un supplément modeste, qui couple les modèles bloc à bloc.
