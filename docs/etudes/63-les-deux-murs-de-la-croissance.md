# 63 — Les deux murs de la croissance, mesurés ; le « départ à chaud » de Muon sur de vraies mises à jour

**Question.** L'utilisateur, le 8 décembre : « la limite reste la vitesse d'entrainement […] le vrai problème est
là » ; « 250M n'est pas un objectif, c'est un point de départ » ; « Avant, comment franchir les 2 murs connus ? » ;
« Ne te limite pas aux solutions publiées, on peut trouver les nôtres ». Par la loi de la fiche 30, la vitesse paie
surtout en taille, et deux murs s'opposent à la taille sur la RTX 3060 : le coût fixe de l'optimiseur à chaque mise à
jour (mur 1) et la mémoire (mur 2). Où sont-ils, mesurés et non estimés ? Et notre première piste pour le mur 1, le
« départ à chaud » (réutiliser l'orthogonalisation d'une mise à jour pour les suivantes), tient-elle sur de vraies
mises à jour du 250M ?

**Protocole** (écrit avant toute mesure : `docs/etudes/scripts/63/choix.txt`, 9 décembre 00:24:01 ; ajouts de
00:35:41 avant toute mesure ; ajout de 01:01:39 après les mesures, signalé comme tel).
- *Banc de croissance* : un pas d'entraînement dans les conditions des sessions (fenêtre 2 048, produits en entiers
  8 bits, bfloat16, `torch.compile`, Muon + AdamW), tokens tirés au hasard, 5 tailles de 254M à 1 079M ; temps d'un
  micro-pas (aller + retour), d'une mise à jour, mémoire.
- *Vraies mises à jour* : l'expert code 250M en fin de session 2, recette de la session 2, taux de pointe ; deux
  régimes, A (20 480 tokens par mise à jour, celui des sessions) et B (4 096) ; pour 15 matrices (q, v, o, up, down
  des couches 0, 9 et 17), le gradient reçu par Muon à 25 mises à jour consécutives. Référence : le facteur
  orthogonal exact de chaque mise à jour (décomposition en 64 bits). Qualité d'une méthode : cosinus avec ce facteur
  (1 = parfait, plus haut = mieux).
- *Départ à chaud* : à une mise à jour, Muon standard en gardant le produit P de ses polynômes ; aux suivantes,
  X = P·U, puis rien (« 0 itération ») ou une garde et une itération convergente (« 1 itération »).
- *Règle fixée d'avance* : RÉUSSI si une variante fait au moins aussi bien que Muon à 4 itérations (médiane et
  10ᵉ centile, dans les deux régimes ; la fiche 31 a mesuré 4 itérations sans perte en entraînement, 3 itérations
  +0,016) sur une période dont le coût mesuré est au plus la moitié de celui de Muon. Facteur visé pour franchir le
  mur 1 : ÷10 ; plancher pour mériter une course : ÷2.

## 1. Mur 2 : la mémoire

| Taille (largeur × couches) | Paramètres | Micro-lot des sessions (2 × 2 048) | Micro-lot de 1 × 2 048 | Mémoire tenue (poids + optimiseurs) | Maximum |
|---|---|---|---|---|---|
| 1 024 × 18 | 254M | **tient** | non mesuré | 2,00 Gio (8,5 o/param) | 5,84 Gio |
| 1 024 × 36 | 491M | casse (après la 1ʳᵉ mise à jour) | **tient** | 3,77 Gio (8,2) | 8,23 Gio |
| 1 536 × 18 | 556M | casse (après la 1ʳᵉ mise à jour) | **tient**, à la limite (10,47 Gio réservés) | 4,29 Gio (8,3) | 8,72 Gio |
| 1 536 × 24 | 732M | casse (1ᵉʳ aller-retour) | casse (après la 1ʳᵉ mise à jour) | 5,62 Gio (8,2) | — |
| 2 048 × 20 | 1 079M | casse (1ᵉʳ aller-retour) | non mesuré | — | — |

Repère : la carte a 12 Gio, l'affichage en prend environ 1, PyTorch casse vers 10,5 Gio réservés. Plus bas = mieux.

- **Au micro-lot des sessions, seul le 250M tient.** L'estimation d'avant mesure (600 à 700M) ne vaut qu'avec un
  micro-lot de 1 : 556M passe de justesse, 732M non.
- *Où part la mémoire* (par différence) : 4 octets par paramètre pour les poids, 4,2 à 4,4 pour les états des
  optimiseurs (l'élan de Muon, en 32 bits), 4 pour les gradients pendant le pas — soit 12,2 à 12,5 octets par
  paramètre ; plus les activations : 2,9 Gio (254M, 4 096 tokens), 2,6 (491M, 2 048 tokens), 2,4 (556M, 2 048).

## 2. Mur 1 : le coût fixe de l'optimiseur

| Taille | Micro-pas (aller + retour) | Mise à jour | ms par million de paramètres Muon | Part de l'optimiseur, 20 480 tokens par mise à jour | Idem, 4 096 tokens |
|---|---|---|---|---|---|
| 254M (1 024 × 18) | 291 ms pour 4 096 tokens | 339 ms | 1,43 | 18,9 % (11 413 tokens/s) | 53,8 % (6 500) |
| 491M (1 024 × 36) | 317 ms pour 2 048 tokens | 671 ms | 1,41 | 17,5 % (5 330 tokens/s) | 51,4 % (3 138) |
| 556M (1 536 × 18) | 298 ms pour 2 048 tokens | 1 019 ms | 1,92 | 25,5 % (5 119 tokens/s) | 63,1 % (2 536) |

Repères : 10 400 tokens/s en session réelle pour le 250M (fiche 35, lecture des données comprise) ; mise à jour
« environ 400 ms » (fiche 35). Part de l'optimiseur : plus bas = mieux.

- **La loi se vérifie** : à largeur égale la mise à jour suit les paramètres (1,43 puis 1,41 ms par million) ; une
  largeur ×1,5 coûte ×1,34 par paramètre (×1,5 attendu).
- **Le plafond d'un optimiseur gratuit est bas au régime des sessions** : débit ×1,23 (254M), ×1,21 (491M), ×1,34
  (556M). L'estimation d'avant mesure (24 % du pas, ×1,3) était trop haute pour le 250M. À 4 096 tokens par mise à
  jour le plafond est ×2,1 à ×2,7.
- L'aller-retour fait 74 à 83 % du pas au régime des sessions. Le débit complet est de 2,6 à 2,9 · 10¹² paramètres
  × tokens par seconde aux trois tailles : le coût par token suit la taille.

Ce que coûte un pas d'optimiseur pour les 126 matrices du 250M (ms par mise à jour, médiane de 20 séries, plus bas =
mieux ; repère : Muon standard) :

| Pas d'optimiseur | ms | Face à Muon standard |
|---|---|---|
| Muon, 5 itérations (standard) | 331 | — |
| Muon, 4 itérations | 266 | ÷1,24 |
| Muon, 2 itérations | 154 | ÷2,1 |
| Type Dion2, moitié des lignes | 145 | ÷2,3 |
| Type Dion2, quart des lignes | 80 | ÷4,2 |
| Type Dion2, huitième des lignes | 64 | ÷5,1 |
| Départ à chaud, 1 itération (rafraîchissement : 376 ms) | 139 | ÷2,4 |
| Départ à chaud, 0 itération | 59 | ÷5,6 |
| Plancher : élan, decay et ajout aux poids, sans orthogonalisation | 32,5 | ÷10,2 |

L'orthogonalisation fait 90 % du coût. Le pas de type Dion2 (ma lecture de l'article, pas leur code) gagne ÷4,2 au
quart des lignes, là où le compte d'opérations de Newton-Schulz annonçait ÷15 : le choix des lignes et la mise à jour
creuse pèsent autant que le calcul. Sa qualité n'est pas mesurée ici.

## 3. Ce que Muon orthogonalise vraiment

Médiane sur les 15 matrices [minimum ; maximum] :

| Lecture | Régime A (20 480 tokens) | Régime B (4 096 tokens) | Repère |
|---|---|---|---|
| Cosinus du gradient frais avec l'élan | −0,050 [−0,080 ; −0,012] | −0,035 [−0,052 ; −0,008] | 0 = aucun lien |
| Cosinus entre deux gradients successifs | 0,034 [0,011 ; 0,056] | 0,029 [0,006 ; 0,054] | 0 = aucun lien |
| Part du gradient frais dans la mise à jour (norme) | 0,62 [0,58 ; 0,67] | 0,60 [0,57 ; 0,63] | 0,56 pour un gradient de bruit pur |
| Cosinus entre mises à jour à 1 / 4 / 16 d'écart | 0,77 / 0,59 / 0,21 | 0,77 / 0,59 / 0,21 | 0,80 / 0,68 / 0,37 pour du bruit pur |
| Plus grande valeur singulière sur la médiane | 37 [13 ; 185] | 54 [19 ; 229] | 1 = spectre plat |
| Valeurs singulières sous 1/485 de la norme (5 itérations de Muon ne les remontent pas à 1) | 1 % [0 ; 31 %] | 5 % [0 ; 38 %] | matrices carrées : 17,5 % et 23 % |

- **Le gradient d'une mise à jour est presque perpendiculaire à tout ce qui précède**, et il fait 60 % de la norme de
  ce que Muon orthogonalise. Deux mises à jour successives se ressemblent moins que ne le voudrait du bruit pur,
  ce qui s'accorde avec un gradient frais allant légèrement contre l'élan (cosinus négatif).
- Les deux régimes donnent presque les mêmes lectures : cinq fois plus de tokens par mise à jour n'y changent rien.

## 4. Le départ à chaud : ÉCHEC

Cosinus avec le facteur exact, médiane / 10ᵉ centile sur 45 valeurs (15 matrices × 3 départs) ; plus haut = mieux :

| Méthode | A, âge 1 | A, âge 4 | A, âge 16 | B, âge 1 | B, âge 4 | B, âge 16 |
|---|---|---|---|---|---|---|
| Muon, 5 itérations (standard) | 0,983 / 0,946 | 0,983 / 0,946 | 0,983 / 0,946 | 0,983 / 0,938 | 0,983 / 0,927 | 0,983 / 0,932 |
| **Muon, 4 itérations (seuil)** | 0,957 / 0,854 | 0,958 / 0,855 | 0,959 / 0,858 | 0,948 / 0,837 | 0,937 / 0,823 | 0,942 / 0,824 |
| Muon, 3 itérations | 0,838 / 0,700 | 0,840 / 0,703 | 0,841 / 0,703 | 0,821 / 0,678 | 0,805 / 0,667 | 0,811 / 0,668 |
| Muon, 2 itérations | 0,715 / 0,566 | 0,717 / 0,570 | 0,716 / 0,569 | 0,682 / 0,547 | 0,673 / 0,529 | 0,676 / 0,536 |
| Départ à chaud, 0 itération | 0,549 / 0,377 | 0,527 / 0,375 | 0,523 / 0,386 | 0,488 / 0,354 | 0,440 / 0,294 | 0,434 / 0,338 |
| Départ à chaud, 1 itération | 0,655 / 0,445 | 0,627 / 0,428 | 0,590 / 0,436 | 0,580 / 0,464 | 0,515 / 0,375 | 0,491 / 0,391 |
| Ne rien recalculer (ancien facteur) | 0,741 / 0,652 | 0,597 / 0,514 | 0,264 / 0,213 | 0,770 / 0,687 | 0,677 / 0,581 | 0,320 / 0,262 |

- **Dès un âge de 1, le départ à chaud est loin du seuil** (0,55 et 0,66 contre 0,957 ; 0,49 et 0,58 contre 0,948) :
  période tenue K = 1 pour les deux variantes, la règle donne ÉCHEC. Il fait même moins bien que de ne rien
  recalculer : un P périmé amplifie le gradient frais dans les directions où l'ancienne mise à jour était faible
  (norme rendue ×2,0 à ×3,7 celle du facteur exact ; avec la garde, 0,11 à 0,15).
- À l'âge 0, le calcul est juste (0,983 comme Muon ; 0,999 avec l'itération) : l'échec vient de l'âge, pas du code.
- Par forme, à l'âge 1 (A) : matrices carrées 0,43 et 0,49 (Muon à 5 itérations n'y fait que 0,955, à 4 itérations
  0,892) ; 1 024 × 3 264 : 0,77 et 0,83 ; 512 × 1 024 : 0,55 et 0,66.
- *Lectures sans verdict* : en 32 bits, mêmes valeurs à 0,001 près aux âges 1 et plus ; avec le P exact du pré-test synthétique du
  8 décembre, médiane 0,56 et 0,67 mais 10ᵉ centile 0,03 et 0,04 ; avec une itération aux coefficients de Muon, 0,71 (A) et
  0,65 (B).
- **Le pré-test synthétique du 8 décembre avait réussi à tort** : son modèle de l'élan supposait une mise à jour qui
  change peu d'un pas au suivant.

## 5. Lectures après coup (choisies en connaissant le résultat ; sans verdict)

Sur les mêmes mises à jour, aux instants 16, 20 et 24, sur processeur (`apres_coup.py`). Seuil à ces instants : Muon
à 4 itérations, 0,959 / 0,858 (A) et 0,942 / 0,824 (B).

- *Le spectre décroît lentement* : valeurs singulières n° 1, 4, 16, 64, 256 rapportées à la médiane : 36, 14, 7,2,
  4,4, 1,8 (A) ; les 4, 16 et 64 premières directions portent 35 %, 54 % et 73 % de la masse. Et ces directions se
  renouvellent vite : une mise à jour plus tard on retrouve 51 % du sous-espace des 4 premières, 58 % de celui des 16
  premières ; 8 mises à jour plus tard, 20 % et 35 % (repères : 0,4 % et 1,6 % au hasard, 100 % si elles duraient).
- *Un préconditionneur de long cours* (moyenne de U Uᵀ sur les 16 mises à jour précédentes) reproduit mieux Muon
  que le P d'une seule mise à jour, sans approcher le seuil : 0,70 / 0,52 (A) et 0,63 / 0,44 (B) sans itération ;
  0,80 / 0,63 et 0,76 / 0,56 avec la garde et une itération aux coefficients de Muon (0,76 / 0,60 et 0,72 / 0,52
  avec l'itération convergente) — moins que Muon à 3 itérations (0,84 / 0,70 et 0,81 / 0,67). Une moyenne sur 8
  mises à jour donne la même chose à 0,02 près ; vieille de 9 à 17 mises à jour, elle perd 0,07 à 0,11. La plus
  grande valeur singulière de ce qu'il rend vaut 14 (A) et 18 (B), pour 1 si la mise à jour ressemblait au passé :
  le gradient frais apporte des directions que la moyenne ne connaît pas.
- *Une orthogonalisation fidèle moins chère existe, pour un gain modeste* : normaliser par la plus grande valeur
  singulière au lieu de la norme de Frobenius vaut une itération (4 itérations : 0,982 / 0,906 en A, 0,977 / 0,872
  en B, au-dessus du seuil ; 3 itérations : 0,937 / 0,793, en dessous) ; retirer d'abord les 64 directions
  dominantes permet 2 itérations (0,978 / 0,914 ; 0,973 / 0,900), les 16 premières 3 itérations (0,984 / 0,940).
  Ces directions et la plus grande valeur singulière étaient ici données par la décomposition exacte ; en
  entraînement il faudrait les estimer à chaque mise à jour, puisqu'elles se renouvellent. Coût non mesuré ; d'après le tableau du § 2, ÷1,2 à ÷2 au mieux.

## 6. Ce que valent les deux murs d'après la loi de la fiche 30

Loss prévue par la loi (corpus généraliste, ajustée jusqu'à 150M : extrapolation ; bruit 0,012 ; plus bas = mieux),
aux débits mesurés ici (au-delà de 556M : 2,85 · 10¹² paramètres × tokens par seconde supposés), entraînement depuis
zéro :

| Budget de carte | 254M aujourd'hui | 254M, optimiseur gratuit | 556M aujourd'hui (micro-lot de 1) | 1 Md si la mémoire le permettait | 2 Md | Taille optimale |
|---|---|---|---|---|---|---|
| 40 h | 2,800 | 2,792 | 2,774 | 2,780 | 2,823 | 650M : 2,773 |
| 200 h | 2,760 | 2,757 | 2,708 | 2,683 | 2,672 | 2 Md : 2,672 |

- Mur 1, au régime des sessions : −0,003 à −0,008 pour le 250M (dans le bruit), −0,006 à −0,018 pour le 556M.
- Grandir jusqu'à 556M, possible dès aujourd'hui : −0,026 à 40 h, −0,052 à 200 h.
- Mur 2 franchi, au-delà de 556M : rien à 40 h (l'optimum est à 650M), −0,025 à −0,036 à 200 h.

## Conclusion

- **Le départ à chaud est écarté** par la règle fixée d'avance, et la cause est mesurée : ce que Muon orthogonalise
  est fait à 60 % d'un gradient frais sans lien avec le passé. Rien de ce qui a été calculé aux mises à jour
  précédentes ne prédit le facteur orthogonal de la suivante.
- **Le mur 2 est plus près que prévu** (au micro-lot des sessions, rien au-dessus du 250M ne tient ; 556M avec un
  micro-lot de 1) et sa composition est connue : un tiers pour les poids, un tiers pour l'élan, un tiers pour les
  gradients, plus 2,4 à 2,9 Gio d'activations.
- **Le mur 1 est plus bas que prévu au régime des sessions** : 19 % du pas à 254M, 25 % à 556M. Le rendre gratuit
  vaut ×1,2 à ×1,3 ; il ne devient gros (×2,1 à ×2,7) que si l'on veut cinq fois plus de mises à jour par token, ce
  dont le bénéfice n'est pas mesuré à cette échelle.
- **Aucun des deux murs ne cache un facteur 10** : d'après la loi, au-delà de ce qui est déjà possible aujourd'hui
  (556M), les deux ensemble valent environ −0,04 de loss à 200 h et rien à 40 h. Environ les trois quarts du pas
  sont l'aller-retour, proportionnel aux paramètres × tokens.

**Limites.** Un seul modèle (l'expert code en fin de session 2) ; 25 mises à jour consécutives au taux de pointe,
optimiseur reparti de zéro (élan à 95 % de sa masse) ; régime B au taux non réglé ; 15 matrices sur 126. Le cosinus
est une condition nécessaire, pas la qualité d'entraînement. Banc sur tokens tirés au hasard, 4 mises à jour mesurées
par taille, affichage sur la même carte, débits sans lecture des données (11 413 tokens/s contre 10 400 en session) ;
254M mesuré au micro-lot de 2, les deux autres tailles au micro-lot de 1. Coût de Dion2 d'après ma lecture, pas son code ; sa qualité non mesurée.
Loi extrapolée au-delà de 150M. Les lectures du § 5 ont été choisies après coup.

**Coût.** 29 min 23 s de carte sur les 30 accordées (vidages 7 min 11 s, pré-test 35 s, banc 12 min 41 s, banc au
micro-lot de 1 : 8 min 56 s) ; sur processeur, décomposition exacte 3 min 55 s, lectures après coup 2 min 50 s (refaites une fois).

**Reproduire.** Depuis la racine : `FIN=0200 bash docs/etudes/scripts/63/lancer.sh` (RTX 3060). Règles :
`docs/etudes/scripts/63/choix.txt`. Sorties : `out/evals/croissance_63_*.json`, `pretest_63.json`,
`pretest_63_bilan.json`, `apres_coup_63.json` ; les gradients écrits (`out/etude63/A`, `B` : 8,5 Go) permettent de
refaire les lectures sans carte. MLflow : expérience `minimind-bench-debit`, run `etude63-murs-et-depart-a-chaud`
(le dernier de ce nom fait foi ; les deux précédents portent l'étiquette `statut` : le premier précède le banc au
micro-lot de 1, le deuxième contient une lecture après coup à la mauvaise échelle, corrigée avant cette fiche).
