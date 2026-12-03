# 46 — Apprendre plus vite : les ingrédients de la course nanoGPT

**Question.** La durée d'entraînement est la limite du projet. Peut-on faire apprendre plus vite le même modèle, sur
les mêmes données, sans enseignant ? La course nanoGPT (modded-nanogpt, licence MIT) cherche exactement cela à notre
échelle : atteindre la loss d'un GPT-2 de 124M avec le moins de calcul possible. Elle y parvient en moins de 330M
tokens, contre 10 milliards pour la référence llm.c (×30), et ~14 fois plus vite pour un 350M. Nous n'avions repris
que deux de ses ingrédients (Muon, taille du lot), plus RoPE et QK-norm déjà présents. Seuil fixé par l'utilisateur :
un gain d'au moins 0,1 de loss, pas des écarts de l'ordre du bruit de graine (0,012).

**Protocole.** Recette de référence de la fiche 31 : 71M (8 blocs × 768), 50M tokens du corpus bilingue, Muon 0,01,
AdamW 7e-4, lot de 64 séquences de 340 tokens, int8, graine 42 ; plus bas = mieux. Ingrédients ajoutés en options,
désactivés par défaut (`--value_embeds`, `--x0_mix`, `--unet_skips`, `--untie`, `--fast_lr_ratio`) :
- embeddings de valeurs : 3 tables mêlées aux valeurs de l'attention des 3 premiers et 3 derniers blocs (motif en U) ;
- l'entrée normalisée x0 mêlée à l'entrée de chaque bloc (poids appris) ; sauts en U entre blocs symétriques ;
- tête de sortie séparée de l'embedding, hors de Muon ;
- un groupe AdamW rapide (taux ×20) pour les tables d'entrée et les poids de mélange, tables de valeurs initialisées
  à l'échelle des valeurs de l'attention (écart type 0,5 au lieu de 0,02).

## Résultats

| Essai | Ce qui change | Loss à 50M tokens | Écart |
|---|---|---|---|
| Référence 71M | — | 3,462 | — |
| Pile 1 | embeddings de valeurs, x0, sauts en U, tête séparée | 3,450 | −0,011 |
| Pile 2 | pile 1 + groupe rapide ×20, tables à l'échelle, x0 normalisé | 3,406 | −0,055 |
| Pile 3 | pile 2 + plafonnement des logits à 15, Muon ×2, groupe ×50 | 3,409 | −0,053 |
| **Pile 4** | pile 2 + tables de bigrammes et trigrammes (fiche 24) apprises vite (×20) | **3,378** | **−0,084** |
| Pile 5 | pile 4 avec aussi les 4-grammes | 3,380 | −0,082 |
| Repère : 150M (10 × 1 024), même recette | deux fois plus de calcul par token | 3,376 | 46,5 min |

Écart de la pile 4 au fil de l'entraînement : −0,27 à 5M tokens, −0,14 à 11M, −0,13 à 22M, −0,11 à 33M, −0,09 à
44M, −0,084 à 50M. Durée : ~25 min contre 22,5 (lots de 32 avec accumulation, pour la mémoire des tables).

## Conclusion

- **Gain réel, pas radical** : −0,084 à la fin (sept fois le bruit), sous le seuil de 0,1 ; −0,10 à −0,14 au milieu
  de l'entraînement. Rapporté à la référence 71M, ~1,3 fois moins de données pour la même loss.
- **La taille sans le calcul** : la pile 4 fait autant que le 150M à tokens égaux, en ~25 min au lieu de 46,5. Elle
  ajoute ~65M paramètres de tables (tête séparée, tables de valeurs, n-grammes) lus pour presque rien, sur 71M de
  calcul : l'inverse du ternaire, qui réduit la mémoire sans réduire le calcul.
- **Ce qui compte** : des raccourcis par table (valeurs, n-grammes) appris vite. Sans le groupe rapide, les mêmes
  ingrédients ne rapportent rien (pile 1) ; c'est sans doute pourquoi les tables de n-grammes de la fiche 24 voyaient
  leur avance fondre. Plafonnement des logits, Muon ×2 et 4-grammes n'ajoutent rien.
- **Pourquoi pas ×30** : la course part d'une référence faible (AdamW, gros lots, réglages d'origine) ; notre
  référence avait déjà pris l'essentiel (taille du lot −0,42, Muon −0,14). L'avance de la pile se resserre avec
  l'entraînement : elle accélère surtout l'apprentissage des régularités locales.

**Limites.** Une graine par essai ; 50M tokens seulement ; à confirmer sur un entraînement long et sur les experts
de 250M (code), où la tâche jugée est HumanEval+, pas la loss.

**Reproduire.** `train_pretrain.py` avec la recette de la fiche 31 et `--value_embeds 3 --x0_mix 1 --unet_skips 1
--untie 1 --fast_lr_ratio 20 --ngram_orders 2,3 --memory_lr_ratio 20 --batch_size 32 --accumulation_steps 2` ;
journaux dans `out/vitesse/`.
