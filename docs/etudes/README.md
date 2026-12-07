# Études

Journal des expériences menées sur ce dépôt, du 16 au 29 novembre 2026. Chaque fiche répond à une
question, avec son protocole, ses mesures, sa conclusion et ses limites. Les résultats négatifs y figurent
au même titre que les autres.

## Règles communes

- **Matériel** : une RTX 3060 (12 Go). Un essai standard dure 20 minutes (50M tokens).
- **Mesure** : loss de validation sur 2 000 documents tirés au hasard, jamais vus à l'entraînement. Plus bas = mieux.
- **Bruit** : 0,012 de val_loss entre deux graines avec la recette finale. Un écart plus petit n'est pas interprété.
- **Repères** : hasard 8,76 ; fréquences des tokens seules 7,40 ; réglages d'origine à 50M tokens 2,95.
- **Budget** : 20 minutes suffisent pour juger une optimisation. Un ajout de capacité se juge sur un run long (étude 06).
- **Suivi** : chaque run est enregistré dans MLflow, chaque campagne dans une étude Optuna.
- **Calcul** : depuis le 27 novembre, les produits de matrices des blocs passent en int8 par défaut sur carte Ampere (sans perte, −14 à −23 % de temps, fiche 31) ; `int8: ""` dans une étude rétablit le bf16 des fiches antérieures.

## Synthèse

| # | Question | Résultat | Verdict |
|---|---|---|---|
| [01](01-debit-entrainement.md) | Où part le temps de calcul ? | débit utile ×3 sans toucher au modèle ; 53 % du calcul portait sur du remplissage | gain |
| [02](02-validation-et-bruit.md) | Peut-on se fier à la mesure ? | la validation initiale ne contenait que de l'anglais ; bruit mesuré à 0,012 | correction |
| [03](03-learning-rate-et-reglages.md) | Réglages et retouches publiées | learning rate d'origine déjà bon ; WSD, plafonnement des logits et initialisation à zéro n'apportent rien | négatif |
| [04](04-taille-de-batch.md) | Taille de batch | −0,42 de val_loss en divisant le batch par quatre | gain majeur |
| [05](05-optimiseur-muon.md) | Muon contre AdamW | −0,14 pour 15 % de temps en plus | gain |
| [06](06-loi-d-echelle.md) | Que rapporte un token de plus ? | run long à 2,006, dans la plage prédite (1,89 à 2,18) | prédiction vérifiée |
| [07](07-architecture.md) | Profondeur, largeur, têtes, experts | aucune variante ne bat l'architecture d'origine | négatif |
| [08](08-matrices-structurees.md) | Matrices structurées dans le FFN | moins bon de 0,058, mémoire ×2,5, temps ×2,4 | négatif |
| [09](09-couche-memoire.md) | Couche mémoire à clés produit | −0,010 pour +80 % de paramètres | négatif |
| [10](10-compression-des-poids.md) | Redondance des poids | 2 fois plus petit sans perte mesurable ; ni voisinage, ni neurones morts | constat |
| [11](11-poids-ternaires.md) | Poids à trois valeurs | voir la fiche | gain sous condition |
| [12](12-ajustement-conversation.md) | Du modèle de langue à l'assistant | val_loss 2,38 → 1,26 ; réglage d'origine dix fois trop bas | gain |
| [13](13-evaluation-et-raisonnement.md) | Au-delà de la moyenne | tokens rares deux fois plus durs ; 10 % de réussite sur deux opérations enchaînées | constat |
| [14](14-corpus.md) | Les données | corpus bilingue de 1,02 milliard de tokens, traçable et diffusable | construction |
| [15](15-plateforme.md) | La plateforme | Dagster, Optuna et MLflow, avec partage automatique du GPU | construction |
| [16](16-poids-ternaires-suite.md) | Ternaire : recette et agrandissement | seul le taux d'apprentissage compte (×2) ; 104M ternaire comble la moitié de l'écart à 3× moins de mémoire | gain partiel |
| [17](17-acceleration.md) | Accélérer l'entraînement | aucun gain gratuit ; à temps égal, rien ne bat le modèle d'origine | négatif |
| [18](18-mixture-of-depths.md) | Router les tokens | +33 % de débit pour un peu de loss ; défaut de compilation de 15 min trouvé et contourné | gain sous condition |
| [19](19-modele-150m.md) | Vers 150M | −0,087 de loss dès 50M tokens ; 14 à 20 h par milliard sur la RTX 3060 | constat |
| [20](20-gpu-externes.md) | GPU externes | fp16 sur T4 sans perte ; Kaggle, Colab, distribué, SkyPilot | construction |
| [21](21-diffusion-et-hybride.md) | Diffusion et hybride | mécanisme fonctionnel ; ni plus rapide ni meilleur à cette taille | négatif à cette échelle |
| [22](22-industrialisation.md) | Industrialisation | traçabilité, tests, registre, bancs standards | construction |
| [23](23-distillation-repetition-generation.md) | Distillation, répétition, génération | distillation −0,095 à tokens égaux, nulle à temps égal ; 3 relectures +0,093 ; pénalité de répétition 1,2 adoptée | gain sous condition |
| [24](24-tables-de-ngrammes.md) | Tables de n-grammes à l'entrée | −0,018 pour un coût nul ; l'avance fond pendant l'entraînement | gain faible |
| [25](25-heritage.md) | Hériter des poids d'un modèle existant | un 150M taillé dans Qwen3-0.6B dépasse notre 71M de 8 h en 2 h | gain majeur |
| [26](26-comptage.md) | Que remplace le comptage ? | le comptage vaut 9 minutes d'entraînement, mais ajoute −0,045 bit/octet au modèle de 8 h | gain |
| [27](27-negatifs-revisites.md) | Résultats négatifs, testés autrement | distillation hors ligne et réduction de largeur se rachètent ; embedding par comptage −0,033 à 200M tokens ; boucle, hybride, comptage pendant l'entraînement : négatifs | gain partiel |
| [28](28-ce-que-l-heritage-transmet.md) | Ce que l'héritage transmet | la langue oui, le raisonnement non : la coupe, les données et le contexte l'ont jeté ; le parent résout 53 % du calcul d'école | constat |
| [29](29-300m-profond-raisonnement.md) | Un 300M profond qui calcule | 24,8 % au calcul d'école (SmolLM2-360M : 4,8 %), mais 2 % en français et compréhension au hasard | gain partiel |
| [30](30-terme-tokens-et-croissance.md) | Payer le terme tokens sur un petit modèle, puis l'agrandir ? | le terme tokens est le même de 21M à 150M ; agrandir n'en transmet que 25 % (tôt) et 10 % (tard) | négatif |
| [31](31-entrainement-en-entiers.md) | Entraîner en entiers sur les cœurs tensoriels | int8 sans perte, −20 % de temps à 71M et −23 % à 150M avec des noyaux dédiés (+28 % de débit à ~320M) ; 4 bits et ternaire 4 bits : +0,22 et +0,27 | gain |
| [32](32-experts-separes.md) | Experts entraînés séparément, routés ou en collaboration | un expert par langue bat le modèle bilingue à calcul égal (−0,034 de loss à 71M, de zéro) ; deux experts 150M en parallèle, 4 h d'horloge : 1,010 bit par octet, meilleur modèle de zéro du projet ; collaboration peu utile | gain |
| [33](33-raisonnement.md) | Raisonnement : problèmes générés, profondeur, boucle | 0 → 15 % de bonnes réponses de 1 à 6 étapes avec 15 % de problèmes, 26 % en repartant du 71M de 8 h, presque rien au-delà de 6 étapes ; profondeur et boucle (avec ou sans portes) sans effet | gain partiel |
| [34](34-deepcrossattention.md) | DeepCrossAttention : connexions résiduelles apprises | −0,001 de loss (bruit 0,012) pour 22 % de temps en plus, à 71M et 50M tokens | négatif à cette échelle |
| [35](35-fenetre-de-contexte.md) | Ce que coûte la fenêtre de 340 tokens | 85 % des tokens privés d'une partie de leur contexte, rien de lisible au-delà ; 1 024 ou 2 048 tokens : −0,06 à −0,08 sur les textes longs, +0,04 à +0,08 sur les courts | gain sous condition |
| [36](36-couture-des-experts.md) | Faire communiquer des experts : la couture | 71M : 2,878 contre 2,914 pour le routage ; 250M (départ + expert code, sorties mêlées) : égale ou bat le meilleur modèle sur chaque domaine, −0,025 sur les questions-réponses qui mêlent prose et code ; calcul ×2 à ×3 à l'usage | gain |
| [37](37-vocabulaire-du-code-et-paquets.md) | Vocabulaire du code, entraînement par paquets | +31 tokens d'espaces : −24 % de tokens et −6,7 % de bits par octet sur le code ; paquets de 4 : rien à temps égal | gain / négatif |
| [38](38-expert-code.md) | Un expert « code » à partir de notre 250M | 2,19 → 0,56 bit par octet sur du code jamais lu en deux sessions (SmolLM2 360M : 0,45) ; bibliothèques de référence −29 % ; anglais intact, français oublié | gain |
| [39](39-expert-execution.md) | Un expert qui exécute les programmes de tête | traces générées et exécutées, sans enseignant : 92 % de 1 à 5 étapes, 70 % de 41 à 80 étapes (jamais vues) en une session de 4 h ; renforcement (GRPO) : rien de mesurable en 240 mises à jour | gain |
| [40](40-pivot-conversation.md) | Le pivot apprend à converser | format du dialogue appris (−1,48 de loss des réponses en français, −0,68 sur Stack Exchange), mais le fond est faux presque partout à 250M | gain partiel |
| [41](41-passer-la-main.md) | Le pivot passe la main à l'expert | conversations d'appel générées par programme : programmes donnés en français, 0 % → 24 % (pivot seul) → **72 %** (assemblage, l'expert exécution écrit la trace) | gain |
| [42](42-passer-la-main-au-code.md) | Passer la main à l'expert code | le pivot récite les familles apprises (100 % vues, 0 % nouvelles) ; l'expert code, même dans son format, n'écrit presque aucune fonction juste (2 %, 0 %) : rien à transmettre | négatif |
| [43](43-expert-code-python-edu.md) | L'expert code nourri à Python-edu | banc HumanEval+ étalonné (SmolLM2-360M 9,8 %, Qwen2.5-Coder-0.5B 19,5 %) ; une session Colab L4 de 180M tokens (8,2 unités) : perte −27 % sur du code jamais lu, HumanEval+ 1,2 % → 4,9 % (p = 0,11) ; mêlé par la porte, le modèle complet n'en profite presque pas (0,6 % → 1,8 %) ; par bascule (l'expert écrit seul le corps), fonctions en français de familles jamais vues : 5 % → **25 %** | gain |
| [44](44-reecrire-les-poids.md) | Réécrire les poids sans entraînement (d'après Fan et al. 2026) | modification de rang 1, sans gradient : boucles de l'expert −33 % sur HumanEval+ (40 → 27), mais les mêmes 8 problèmes réussis ; le script à l'aveugle ne trouve rien qui tienne, l'éditeur qui lit ses échecs (gabarits « # Your code here » de Python-edu) retire le symptôme, pas l'échec | négatif sur la réussite |
| [45](45-verifier-et-cadrer.md) | Vérifier son code et cadrer les modèles (à la CrewAI) | candidats vérifiés sur les exemples de l'énoncé : HumanEval+ 4,9 % → 7,9 %, MBPP+ 11,3 % → 18,8 % ; atelier à rôles fixes : familles vues 68 % → 83 %, nouvelles 25 % → 28 % ; l'analyste ramène chaque demande nouvelle à une famille apprise, et le pivot ne sait pas juger un résultat | gain / diagnostic |
| [46](46-apprendre-plus-vite.md) | Apprendre plus vite : les ingrédients de la course nanoGPT | embeddings de valeurs, sauts en U, tête séparée et tables de n-grammes apprises vite : −0,084 à 50M tokens (71M), autant que le 150M en ~25 min au lieu de 46,5 ; sans le groupe rapide, rien ; pas le gain radical visé (0,1) | gain partiel |
| [47](47-apprendre-a-deux-vitesses.md) | Apprendre à deux vitesses : une mémoire écrite vite, en RAM | table de n-grammes de 2,1 milliards de paramètres en RAM, presque sans coût de temps : −0,128 par rapport à la référence (~1,4 fois moins de données) ; la taille sature, la mémoire à adresses apprises n'ajoute rien, l'écriture par la surprise nuit | gain partiel |
| [48](48-ecrire-en-voyant.md) | Écrire en voyant : Python note chaque ligne pendant l'écriture | 30 000 fonctions réelles, chaque ligne suivie de son effet calculé par Python ; HumanEval+ 3,7 % avec Python dans la boucle, autant que le témoin sans notes et sous l'expert de départ (4,9 %) : le modèle voit ses erreurs mais n'a jamais appris à corriger | négatif |
| [49](49-faire-evoluer-une-population.md) | Faire évoluer une population de modèles (algorithmes génétiques) | 6 experts code de 250M vivent, apprennent de leurs essais justes, meurent ou se reproduisent ; en 15 générations (4 h), note doublée sur des problèmes du corpus jamais vus (17,6 → 35,7 %, témoins sans sélection 30,9 et 34,0 %), mais HumanEval+ 4,9 → 2,1 % et MBPP+ 11,3 → 4,8 % : apprendre de ses seuls succès apprend à écrire court, jusqu'à une seule ligne `return` partout | négatif |
| [50](50-quatre-niches-de-taches.md) | Quatre niches de tâches pour l'évolution (écrire, compléter, corriger, prédire) | 8 lignées de l'expert code 250M apprennent chacune dans une tâche, de leurs seuls succès (15 générations, 4 h) ; sur des fonctions jamais vues, corriger 30,6 → 63,4 et prédire 28,3 → 37,3, écrire progresse mieux par ces deux tâches que par elle-même, compléter se détruit (−13 et −20) ; réponses d'une ligne disparues (23 % → 0 à 6 %), mais aucune lignée ne dépasse l'expert sur HumanEval+ (4,9 % → 0 à 3,7 %) ni MBPP+ (11,3 % → 7,5 à 10,5 %) | négatif sur les bancs publics |
| [51](51-cibler-l-acquis.md) | Cibler l'acquis d'une lignée (activité, taille, hasard) | de ce qu'a appris une lignée « corriger », 30 % des modifications des poids, prises parmi les plus grandes, portent 97 % du gain (30,6 → 62,1 ; lignée entière 63,2 ; 30 % au hasard : 39,0) ; le critère d'activité ne fait pas mieux que la taille ; mais gain et recul vont ensemble sur les bancs publics (HumanEval+ et MBPP+ réunis : 49 problèmes pour l'expert, 37 à 39 dès 80 % de l'énergie gardée) : filtrer revient à doser ; l'apprentissage déplace tous les poids de 0,8 %, dont 44 % (plongements) sans effet | négatif |
| [52](52-chercher-au-lieu-de-savoir.md) | Chercher, calculer, tirer au lieu d'apprendre : l'expert, le corpus et Python | sans aucun entraînement, le même expert passe de 4,9 % à 14,6 % sur HumanEval+ et de 11,3 % à 31,8 % sur MBPP+ : 100 tirages vérifiés sur les exemples de l'énoncé (57 min de carte, 6,5 s par problème ; 30 tirages donnent déjà 13,4 % et 26,2 %), un index de fonctions exécutées interrogé par mots, un vote par comportement ; l'expert a un tirage juste pour 148 problèmes de MBPP+ sur 362 mais n'en résout que 41 du premier coup ; sans réseau, l'index fait mieux que sa réponse gloutonne sur MBPP+ (57 à 59 contre 41) et plafonne vers 55 000 fonctions ; le juge est le goulot (152 réponses justes disponibles, 115 rendues) ; réparer un candidat à un token près ne donne rien | gain majeur, payé à l'usage |
| [53](53-un-meilleur-juge.md) | Un meilleur juge, mis au point hors des bancs publics | banc maison de 600 problèmes tirés de fonctions d'auteur jamais lues (tests cachés vérifiés, aucun modèle) ; la moitié des votes perdus l'étaient dans un groupe où justes et faux ont les mêmes sorties sur les sondes ; des sondes tirées des constantes du code des candidats et un test différentiel les départagent (banc maison 149 → 158), mais HumanEval+ (24) et MBPP+ (115 → 116) ne bougent pas : sur MBPP+, 34 des 36 réponses justes perdues sont contredites par la majorité des candidats, le juge par la majorité est à sa limite | négatif sur les bancs publics |
| [54](54-ecrire-avec-l-index-sous-les-yeux.md) | Écrire avec l'index sous les yeux (génération augmentée par recherche, sans entraînement) | une fonction voisine trouvée par BM25 et écrite avant l'énoncé : sur le banc maison la réponse gloutonne passe de 35 à 50 et, à 100 candidats, 198 problèmes ont un candidat juste contre 182, mais le système en rend 131 contre 123 (p = 0,45) ; sur MBPP+ « premier » gagne 14 à 17 problèmes de 11 à 101 candidats et c'est la recherche qui porte ce gain (témoin au hasard : p = 0,001), rien sur HumanEval+ ; avec le juge coder l'écart tombe à +3 à 101 candidats et +7 à 202 (124 contre 117, p = 0,19) ; ni une meilleure requête (même la solution cachée) ni un index 18 fois plus grand n'ajoutent rien : 44 puis 45 problèmes sur 600 ont un voisin proche | tendance sur MBPP+, non établi à 100 candidats |
| [55](55-l-expert-juge-ses-candidats.md) | L'expert juge ses propres candidats (Coder-Reviewer) | la probabilité de l'énoncé sachant le code (reviewer) choisit moins bien que le hasard à 250M (MBPP+ : 78 contre 91) ; celle du candidat sachant l'énoncé (coder) vaut le vote sans le battre (111 contre 108) et préfère d'abord les réponses courtes ; trois mélanges du vote et de la note restent entre 108 et 111 pour 142 problèmes où un candidat juste existe ; sonde : l'expert écrit 21 % d'exemples nouveaux justes | négatif pour la méthode nommée |
| [56](56-la-lignee-corriger-repare-les-brouillons.md) | La lignée « corriger » répare les brouillons de l'expert (deux experts qui communiquent) | une réparation passe les exemples 0,9 fois sur 100 (tirage neuf : 12) et recopie le brouillon deux fois sur trois ; l'union avec les réparations fait moins bien qu'autant de tirages ordinaires (MBPP+ : 73 contre 81 ; somme publique : 0 gagné, 10 perdus, p = 0,002) ; l'expert de départ en correcteur fait plutôt mieux que la lignée (65 réparations qui passent contre 29) | négatif net |
| [57](57-apprendre-ses-voisins-au-moment-de-repondre.md) | Apprendre ses voisins au moment de répondre (TTT-NN), poids remis après chaque réponse | 20 pas de gradient sur les voisins BM25 : la loss de la solution de référence baisse de 5 % (hasard : 1,6 %) et de 27 à 38 % quand un voisin proche existe ; la réponse gloutonne du banc maison double (14 → 27, p = 0,007) et les tirages justes aussi, mais sur des problèmes déjà résolus par tirage : « premier » à 11 candidats 36 contre 32 (p = 0,58), match nul à temps de carte égal (52 contre 52) ; sur MBPP+, où 107 problèmes ont un voisin proche, rien (72 contre 71 ; 94 contre 100 à coût égal) | négatif pour le système |
| [58](58-les-lignees-ecrivent-a-cote-de-l-expert.md) | Les lignées de la fiche 50 écrivent à côté de l'expert (une population sans fusion) | trois lignées écrivent chacune 11 candidats, réunis à ceux de l'expert : sur les bancs publics, rien (à 44 candidats, 150 problèmes avec un candidat juste contre 149, 110 rendus contre 107) ; sur le banc maison, chaque lignée écrit nettement mieux que l'expert (« premier » à 11 candidats 93 à 100 contre 73, p de 0,002 à 0,035), y compris sur les 489 problèmes sans fonction proche apprise : un acquis réel, mais propre aux fonctions de dépôt ; le banc maison ne prédit pas les bancs publics | négatif sur les bancs publics |
| [59](59-fusion-evolutive-des-acquis.md) | Fusion évolutive des acquis des lignées, et premiers terrains des vrais cas | génome de 8 × 19 coefficients (acquis × groupe de couches), 14 générations en 233 min : 27,9 % de problèmes entièrement justes sur 1 024 tenus à part contre 14,6 % pour l'ancêtre et 26,9 % pour la meilleure lignée seule (palier dès la génération 3) ; banc maison « premier » à 11 : 94 contre 73 pour l'expert (V2 oui, p = 0,024) et 100 pour corriger 2 (V1 non, p = 0,52) ; MBPP+ glouton en recul (26 contre 40, p = 0,016) ; DS-1000 à 0 pour tous (format non suivi) ; construits : bogues dans un fichier complet (1 442 tâches de banc, 827 de niche), « lire loin » (8 192 tokens), bancs nettoyés du code déjà vu (11 à 12 %), écriture par lots sans matrice des scores | négatif pour V1, positif pour V2 |
| [60](60-genes-rope.md) | Lire 8 192 tokens sans réentraînement : gènes de RoPE choisis par CMA-ES (à la LongRoPE) | perte sur les noms lus loin 2,46 → 0,80 nats par token (fenêtre courte → génome), YaRN 0,835 (V2 oui, 175 contre 104) ; classement de la recherche inversé en validation (−0,92) : la moyenne de CMA-ES retenue ; mais bogues dans les fichiers longs à 2 % quelle que soit la lecture (V3, V4 non) | gain sur la lecture, rien sur la tâche |

## Le chemin parcouru, à budget égal (50M tokens)

| Étape | val_loss |
|---|---|
| Réglages d'origine | 2,95 |
| + warmup et weight decay | 2,91 |
| + batch de 64 séquences au lieu de 256 | 2,49 |
| + optimiseur Muon | 2,35 |

Ce gain de 0,60 dépasse celui d'un doublement des données (0,49 entre 50M et 100M tokens). Dans le même
temps, sur six techniques tirées de publications récentes, une seule a tenu à cette échelle : Muon. Les cinq
autres (noyaux Liger, calendrier WSD, plafonnement des logits avec initialisation à zéro, matrices
structurées, couche mémoire) n'apportent rien de mesurable ou dégradent le modèle.

## Crédit

Le modèle et les scripts de base viennent de [MiniMind](https://github.com/jingyaogong/minimind) (Apache 2.0).
Les études, l'outillage d'expérimentation, la chaîne de données bilingue et les variantes d'architecture
testées ici sont propres à ce dépôt.
