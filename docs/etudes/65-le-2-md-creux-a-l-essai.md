# 65 — Le 2 Md creux à l'essai : débit (P2a), pas de test d'apprentissage

**Résultat.** Pas de gain : le creux tourne à 3 380 tokens/s (20 experts par bloc, 2,06 Md de paramètres) et 4 090
(10 experts, 1,16 Md), contre 10 820 pour le dense. Les deux variantes sont sous le seuil de 5 000 fixé d'avance, donc
P2b (le test d'apprentissage de 4 h) n'est pas lancé. La lecture après coup trouve un défaut d'implémentation : le fil
d'AdamW tient le verrou de Python et freine le fil qui pilote la carte. Il coûte ~1,6 s sur les 6,0 s d'une mise à
jour. Corrigé, le creux à 20 experts plafonnerait vers 4 750 tokens/s (estimation), encore sous le seuil.

**Question.** P2 de la fiche 64, accepté le 9 décembre : « go, on teste comme ça et on avise à la fin ».
- Le cœur reste la Fusion 254M ; son FFN devient le FFN partagé.
- Chaque bloc reçoit E experts SwiGLU 1 024 × 1 632, recyclés de ce FFN, avec down nul.
- Routeur top-1 en float32, loss d'équilibre de Switch, capacité 1,25.
- Experts en mémoire centrale (maîtres float32, m et v en bfloat16), copie int8 sur la carte.
- AdamW (lr 6e-4) sur le processeur pendant la mise à jour suivante, sans écrêtage : l'écrêtage à 1,0 ne voit que le
  cœur.
- P2a mesure le débit. P2b devait comparer, sur du code jamais lu, le creux pendant 1 h 30 et le dense pendant 2 h 30.

**Protocole.** Règles écrites avant toute mesure : `docs/etudes/scripts/65/choix.txt`, 13:35. Un ajout de 14:02,
avant tout débit valide, explique le premier essai et ses corrections.

**Données.** Fichiers 240 à 255 de codeparrot/github-code-clean : même source, même filtre et mêmes dépôts tenus à part
que la lignée, jamais lus par elle ni par nos bancs (qui viennent des fichiers 80 à 239). On obtient :
- entraînement : 159M tokens (60 789 fichiers) ;
- validation : 693 fichiers, soit 1,95M tokens.

**Mesure.** Trois passes de 40 mises à jour de 20 480 tokens, débit pris entre la 10e et la 40e (compilation exclue) :
- creux à 20 experts et creux à 10 experts : micro-lot unique de 10 × 2 048, les 18 blocs recalculés au retour ;
- dense : conditions de session (2 × 2 048, 5 cumuls, compilé en entier).

## 1. P2a — le débit : aucune variante au seuil, pas de P2b

| Passe | Tokens/s | Repère | Mémoire max de la carte | Mémoire centrale max | Verdict |
|---|---|---|---|---|---|
| Creux, 20 experts (1,805 Md d'experts) | **3 380** | seuil 5 000 (plus haut = mieux) | 6,84 Gio | 29,5 Go (plafond 32,2) | sous le seuil |
| Creux, 10 experts (0,90 Md d'experts) | **4 090** | seuil 5 000 | 5,80 Gio | 16,0 Go | sous le seuil |
| Dense, la Fusion en session | 10 820 | fiche 63 : ~11 400 au banc | 5,84 Gio | 2,6 Go | sans règle |

- Le creux coûte 3,2 fois (20 experts) et 2,6 fois (10 experts) le dense par token. La fiche 64 estimait 2 fois.
- Le routage s'équilibre vite. À la 40e mise à jour :
  - tokens en surnombre : 0,8 % (20 experts) et 0,5 % (10 experts), contre 5,6 % à la 10e ;
  - expert le plus chargé : ×1,35 et ×1,25 la moyenne. À l'équilibre parfait : 0 % et ×1.
- Les val_loss après 40 mises à jour ne disent rien de l'apprentissage, si tôt et au même départ :
  - 1,0765 (20 experts), 1,0782 (10 experts), 1,0742 (dense) ;
  - l'écart est de l'ordre du bruit entre graines (0,012).
- Durée d'une évaluation sur toute la validation : creux 98 s, dense 45 s.

## 2. Le premier essai : trois défauts d'implémentation, aucune mesure

Ces défauts sont consignés dans l'ajout de 14:02 de choix.txt.

- **13:41 — mémoire centrale épuisée.**
  - Cause : les 2 processus de chargement de données, créés par fork *après* l'allocation des experts, gardaient une
    copie de chaque page qu'AdamW réécrivait.
  - Le swap s'est rempli et le noyau a tué des processus des pods microk8s : chatbot (chainlit), flaresolverr (chromium,
    Xvfb) et un python. Une dizaine de pods ont redémarré (cert-manager, gpu-operator, radarr, sonarr, txtai…) ; tous
    étaient de nouveau en marche à 13:42.
  - Corrections :
    - `--num_workers 0`, imposé avec `--experts` ;
    - chaque run est confiné à 30 Gio de mémoire centrale par cgroup, sans swap
      (`systemd-run --user --scope -p MemoryMax=30G -p MemorySwapMax=0`), si bien qu'un débordement ne tue que lui ;
    - la compilation se fait dans le processus (`TORCHINDUCTOR_COMPILE_THREADS=1`), car son pool de processus compte
      dans le plafond : deux diagnostics y ont été tués avant ce réglage.
- **13:44 et 13:45 — la carte déborde au premier retour** (9,9 Gio alloués à 20 experts, 9,7 à 10).
  - Cause : la loss d'équilibre, gardée en attribut du module, retenait le graphe recalculé de chaque bloc. On trouvait
    ~0,3 Gio par bloc déjà traité : normes, attention, sorties int8, entrée du routeur.
  - Les allocations vivantes au moment du débordement, regroupées par ligne de code, l'ont montré
    (`docs/etudes/scripts/65/memoire.py`).
  - Correction : la loss passe par le graphe du bloc (`_AuxLoss` dans `model/creux.py`, qui lui rend un gradient 1 au
    retour). Pic du retour remesuré : 5,83 Gio. Un test vérifie que le routeur reçoit le même gradient avec ou sans
    recalcul.
- **Passe dense perturbée** par 8 s de tests sur la carte pendant sa fenêtre de mesure : refaite.

## 3. Lecture après coup, sans verdict : où passe le temps

`docs/etudes/scripts/65/debit.py` reproduit le montage du creux. La carte est synchronisée entre les phases.
Médianes de 8 mises à jour :

| Phase (s par mise à jour) | Creux, 20 experts | Cœur seul, même montage | Écart |
|---|---|---|---|
| Aller | 2,50 | 0,53 | +1,97 |
| Retour (recalcul compris) | 2,93 | 1,74 | +1,20 |
| Optimiseurs du cœur | 0,35 | 0,36 | 0 |
| Attente à la frontière (copies, fil d'AdamW) | 0,18 | 0 | +0,18 |
| **Total** | **5,96** (3 440 tokens/s) | 2,62 (7 810 tokens/s) | +3,34 |
| AdamW des experts, dans son fil | 1,85 | — | — |

- **Le retour coûte ce que la fiche 64 prévoyait.** Les experts ajoutent 1,20 s pour leur recalcul et leur retour ;
  l'estimation était de 1,29 s.
- **L'aller coûte 1,97 s de plus au lieu de ~0,3 s.** L'excédent (~1,65 s) correspond à la durée du fil d'AdamW
  (1,85 s), qui tourne pendant l'aller.
- **Cause vérifiée** (`docs/etudes/scripts/65/verrou.py`, sans carte) :
  - une boucle Python du fil principal ne garde que 15 % de sa vitesse pendant que les noyaux compilés d'AdamW tournent
    dans un fil (1,47 s de travail) ;
  - elle garde 76 % pendant des opérations ATen ordinaires, qui rendent le verrou ;
  - les noyaux processeur générés par torch.compile gardent le verrou de Python (GIL) pendant tout leur calcul : leur
    liaison Python ne le rend pas (aucun `Py_BEGIN_ALLOW_THREADS` dans `torch/_inductor`) ;
  - le fil principal n'obtient donc le verrou qu'entre deux appels de noyau (~37 ms chacun ici), pour une tranche
    d'environ 5 ms (l'intervalle de bascule de Python) : ~12 %, l'ordre mesuré ;
  - rapporté au creux (72 appels de ~26 ms par mise à jour, 1,85 s en tout), le fil qui pilote la carte perdrait
    ~1,55 s, l'ordre de l'excédent de l'aller (~1,65 s).
  - La première version du test comptait sur une fenêtre fixe d'une seconde, plus longue que le travail du fil : ses
    parts (53 % et 94 %) étaient diluées par la fin de fenêtre sans concurrence. Elle a été corrigée après la revue du
    code.
- **Le recalcul et la compilation bloc par bloc coûtent au cœur 0,73 s par mise à jour.** Dans le même montage, le cœur
  seul prend 2,62 s par mise à jour, contre 1,89 s pour le dense en session.
- **Estimation sans le défaut** : ~4,3 s par mise à jour à 20 experts, soit ~4 750 tokens/s ; ~4 900 tokens/s à 10
  experts. Les deux restent sous le seuil.
- Pour atteindre la loss du dense en 60 % de son temps (la règle de P2b), le creux devrait apprendre environ 3,8 fois
  plus par token que le dense.

## Conclusion

Tel que construit, le creux est trop lent pour la règle de P2a : P2b n'est pas lancé. La conception tient sur trois
points :
- la mémoire : 6,8 Gio sur la carte, 29,5 Go en mémoire centrale à 20 experts ;
- l'équilibre du routage ;
- le retour des experts, au coût prévu.

Le défaut du verrou de Python se corrige, par exemple en confiant AdamW à un processus séparé qui partage la mémoire des
experts. Mais même corrigé, le creux resterait sous le seuil d'après la décomposition mesurée. Le reste de l'écart vient :
- du recalcul et des opérations non compilées autour du cœur (+0,73 s) ;
- de la couche d'experts (~1,5 s, aller compris) ;
- des 25 % de calcul perdus à la capacité.

La suite est une décision : corriger et remesurer, lancer P2b en lecture sans verdict pour connaître l'apprentissage
par token, ou laisser le creux.

Suite donnée : la fiche 66 corrige le verrou et optimise le creux (5 620 tokens/s, au-dessus du seuil), puis lance
P2b : NO-GO, les experts n'apportent presque rien.

**Limites.**
- Débit mesuré sur 30 mises à jour de 20 480 tokens, au départ de la Fusion. Le routage n'était pas encore stabilisé
  (surnombre en baisse), et la phase de 4 h n'est pas mesurée.
- Le dense lit ses données sans processus de chargement, comme le creux. Ses deux passes, aux mêmes réglages, diffèrent
  de 3,7 % (11 230 tokens/s au premier essai, perturbé, contre 10 820) : c'est l'ordre du bruit d'une passe à l'autre,
  bien en deçà de l'écart des deux creux au seuil (−32 % et −18 %).
- La décomposition (section 3) synchronise la carte entre les phases. Son total (3 440 tokens/s) concorde avec P2a
  (3 380).
- L'estimation « sans le défaut » retire l'excédent de l'aller : ce n'est pas une mesure. Un AdamW dans un processus
  séparé pourrait aussi se disputer la bande passante de la mémoire avec les copies PCIe (point non mesuré de la
  fiche 64).
- La mémoire centrale à 20 experts (29,5 Go) comptait une copie bfloat16 des experts à la sauvegarde ; les experts sont
  désormais sauvés en float32, sans copie.

**Coût.**
- Carte : ~37 min, soit 13 min pour le premier essai, 5 pour le diagnostic mémoire, 16 pour P2a et 3 pour la
  décomposition.
- Processeur : téléchargement 11 min, mise en tokens 3 min.
- Incident : redémarrage de pods microk8s à 13:41 (section 2).

**Reproduire.** Depuis la racine :
1. `python -I docs/etudes/scripts/52/telecharger_python.py dataset/code/brut/suite 240 255`
2. `python -m corpus.code --raw dataset/code/brut/suite --out dataset/code/suite/code_suite.jsonl --english_share 0 --tokenizer dataset/code/tokenizer_fr65_16k_code`
3. `FIN=1700 bash docs/etudes/scripts/65/lancer_p2a.sh`, qui écrit le bilan dans `out/evals/etude65_p2a.json`.
4. Lectures après coup :
   - `python docs/etudes/scripts/65/memoire.py 20 10 SORTIE.json`
   - `python docs/etudes/scripts/65/debit.py 20 SORTIE.json` (et `0` pour le cœur seul)
   - `CUDA_VISIBLE_DEVICES='' python docs/etudes/scripts/65/verrou.py SORTIE.json`

Le code du creux est dans `model/creux.py`. Dans `trainer/train_pretrain.py`, il s'active avec `--experts`,
`--expert_lr`, `--expert_threads`, `--recompute` et `--loss_chunk`. Tests : `tests/test_creux.py`. MLflow,
expérience minimind-bench-debit : runs etude65-p2a-*, etude65-p2a-bilan, etude65-p2a-decoupe-*, etude65-memoire-*.
