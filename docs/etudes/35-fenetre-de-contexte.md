# 35 — La fenêtre de contexte : ce que coûtent 340 tokens

**Question.** Nos modèles s'entraînent en fenêtres de 340 tokens (~1 300 caractères). Que coûte cette fenêtre, un
modèle sait-il lire plus loin que ce qu'il a vu, et faut-il l'agrandir ?

**Principe.** `trainer/eval_contexte.py` relit des zones de 1 020 tokens de la validation de trois façons : en
fenêtres de 340 (comme à l'entraînement), en fenêtres de 340 décalées d'une demi-fenêtre (mêmes tokens, 170 tokens de
contexte en plus ou en moins), et en une seule fenêtre de 1 020. Le « contexte utile » d'un token est le nombre de
tokens de son propre document visibles avant lui.

**Protocole.** Mesures sur notre 71M de 8 h (1 Md de tokens, fenêtres de 340). Puis test de mécanisme : un 71M de zéro,
50M tokens, recette de référence, entraîné en fenêtres de 340, 1 024 et 2 048 à nombre de tokens égal (lots de 64, 21
et 10 séquences), sur deux T4 de Kaggle. Bruit : 0,012 de loss. Plus bas = mieux.

## Résultats

La géométrie du corpus : nos documents font 1 054 tokens en moyenne (médiane 583), un fichier Python 3 531 (médiane
1 797). En fenêtres de 340, **85 % des tokens ont le passé de leur document coupé** ; contexte utile moyen : 152 tokens.

Les mêmes tokens, relus avec 170 tokens de contexte en plus (71M de 8 h) :

| Contexte court → long | Tokens | Loss court | Loss long | Gain (± erreur type) |
|---|---|---|---|---|
| 1-15 → 171-185 | 2 983 | 3,859 | 2,800 | 1,059 ± 0,036 |
| 16-47 → 186-217 | 6 218 | 3,167 | 2,845 | 0,322 ± 0,015 |
| 48-95 → 218-265 | 8 915 | 2,969 | 2,832 | 0,137 ± 0,009 |
| 96-135 → 266-305 | 7 191 | 2,982 | 2,898 | 0,084 ± 0,007 |
| 136-169 → 306-339 | 5 880 | 2,934 | 2,868 | 0,066 ± 0,007 |

Le gain ne s'éteint pas au bord de la fenêtre (cinq fois le bruit). Un modèle formé en fenêtres de 340 **ne sait pas
lire au-delà** : sur les mêmes tokens, la loss passe de 2,89 à 5,85 entre le 340e et le 680e token d'une fenêtre de
1 020, puis à 7,20.

Test de mécanisme, 71M de zéro, 50M tokens :

| Fenêtre d'entraînement | Durée (une T4) | Loss dans sa fenêtre | Loss en blocs de 340 | Débuts de documents | Blocs coupés |
|---|---|---|---|---|---|
| 340 | 46,9 min | 3,461 | 3,461 | 3,395 | 3,142 |
| 1 024 | 51,0 min | **3,397** | 3,502 | 3,434 | 3,185 |
| 2 048 | 50,4 min | **3,379** | 3,544 | 3,477 | 3,229 |

Débit du 250M (18 × 1 024, int8) sur la RTX 3060, à ~4 100 tokens par pas : 614 ms (340), 634 ms (1 024), 653 ms
(2 048) ; mémoire 4,9 Go dans les trois cas. Hors coût fixe de l'optimiseur (~400 ms par mise à jour), le calcul par
token coûte 16 % de plus en 1 024 et 27 % en 2 048. Mesuré en session réelle (expert code, fenêtre de 2 048) : 10,4k
tokens par seconde, contre 12,0k en fenêtre de 340.

## Conclusion

- **La fenêtre de 340 coûtait cher et bornait l'usage** : 85 % des tokens privés d'une partie de leur contexte, et
  aucune lecture possible au-delà de ~1 300 caractères (calcul d'école à 8 exemples, fichiers de code, conversations).
- **Une fenêtre longue paie sur les textes longs** (−0,064 en 1 024, −0,082 en 2 048, conformes à l'estimation tirée
  des mesures ci-dessus : 0,077 et 0,096), **mais coûte sur les textes courts** (+0,04 à +0,08 sur les débuts de
  documents) : à tokens égaux, le modèle voit trois à six fois moins de débuts de documents.
- **Elle se rattrape en reprise** : l'expert code, parti du 250M formé en fenêtres de 340, a appris la fenêtre de
  2 048 sans difficulté (fiche à venir).
- Le choix se fait donc par expert : 2 048 pour le code, à régler pour la prose.

**Limites.** Une graine ; 50M tokens ; mesures de la première partie sur un seul modèle (71M de 8 h).

**Reproduire.** `trainer/eval_contexte.py poids.pth` ; essais Kaggle `fenetre-1024` et `fenetre-2048` (recette de
`calendrier_wsd.yaml`, `--max_seq_len 1024 --batch_size 21` et `--max_seq_len 2048 --batch_size 10`, fp16).
