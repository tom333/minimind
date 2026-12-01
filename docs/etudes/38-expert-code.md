# 38 — Un expert « code » à partir de notre 250M

**Question.** Le premier expert du modèle de développement : copié de notre 250M généraliste et poursuivi seul sur
du Python, où se situe-t-il face aux modèles publics ? Que rapportent ensuite le vocabulaire étendu (fiche 37) et le
code des bibliothèques de référence ?

**Principe.** L'expert part du 250M de la session 2 (fiche 30 et suivantes ; 2,859 de loss, 6 h 26). Il est entraîné
seul, sur sa carte, puis réuni plus tard aux autres par couture (fiche 36).
- *Session 1* : 75 % de code Python GitHub sous licence permissive (`corpus/code.py`) et 25 % d'anglais, fenêtre de
  2 048 tokens (fiche 35).
- *Session 2* : vocabulaire étendu aux suites d'espaces (31 tokens ajoutés à l'expert, `trainer/etendre_vocab.py`) ;
  26 bibliothèques de référence, code et documentation (30 %, `corpus/bibliotheques.py` : PyTorch, pandas, NumPy,
  SciPy, scikit-learn, Matplotlib, CPython, Django, FastAPI, Gradio, Streamlit, Chainlit…) ; code GitHub étiqueté
  « bonnes pratiques » avec paires test d'abord (45 %, `corpus/pratiques.py`) ; anglais (25 %).

**Protocole.** RTX 3060, int8, recette de reprise (Muon 0,003, AdamW 2e-4, cosinus), lots de 2 × 2 048 tokens cumulés
5 fois. Mesures en bits par octet (comparables entre découpages), blocs de 2 048 tokens, sur des fichiers tenus à
part : 1 000 fichiers Python de dépôts GitHub jamais lus, 959 documents étiquetés de ces mêmes dépôts, 258 fichiers
des 26 bibliothèques. Bancs anglais de lm-evaluation-harness. Plus bas = mieux, sauf les bancs.

## Résultats

| Modèle | Coût cumulé | Code GitHub | Code étiqueté | Bibliothèques |
|---|---|---|---|---|
| 250M de départ (blocs de 340) | 6 h 26 | 2,186 | 2,156 | — |
| Expert, session 1 (125M tokens, 3 h 30) | 9 h 56 | 0,598 | 0,593 | 0,883 |
| **Expert, session 2 (140M tokens, 3 h 45)** | **13 h 41** | **0,564** | **0,545** | **0,625** |
| Repère : SmolLM2 360M | — | 0,450 | 0,456 | 0,589 |

Juste après l'ajout des 31 tokens, l'expert retombait de 0,556 à 0,794 bit par octet (24 fichiers lus en entier) ; il
était revenu à 0,632 après 20M tokens de la session 2, à 0,573 après 61M.

Bancs anglais (précision en %, plus haut = mieux) :

| Épreuve | 250M de départ | Expert, session 1 | Expert, session 2 | SmolLM2 360M |
|---|---|---|---|---|
| HellaSwag (±0,4) | 28,0 | 27,8 | 28,1 | 56,3 |
| ARC facile (±1,0) | 38,4 | 37,3 | 37,8 | 67,9 |
| PIQA (±1,2) | 55,5 | 55,7 | 56,1 | 72,1 |
| SciQ (±1,6) | 59,7 | 59,5 | 61,9 | 86,5 |
| Belebele (±1,4) | 23,4 | 23,6 | 23,9 | 26,2 |

Ce que l'expert oublie (session 1, blocs de 340) : anglais 1,081 → 1,105 bit par octet ; web français 1,087 → 1,836 ;
Wikipédia 0,550 → 1,073.

## Conclusion

- **En deux sessions, l'expert passe de 2,19 à 0,56 bit par octet sur du code GitHub jamais lu** ; l'écart à SmolLM2
  360M (des milliers de milliards de tokens lus) tombe de 33 % à 25 %.
- **Les bibliothèques de référence rapportent le plus** : −29 % sur leur code et leur documentation tenus à part,
  à 6 % de SmolLM2 360M.
- **Le vocabulaire étendu se rattrape en reprise** : l'expert réapprend l'indentation en ~60M tokens, puis passe sous
  son score d'avant (0,598 → 0,564).
- **L'anglais ne bouge pas** (bancs dans le bruit), grâce au quart d'anglais des données. **Le français est oublié** :
  dans l'assemblage, il viendra du modèle de départ.

**Limites.** Une graine. Les fichiers de test des bibliothèques viennent des mêmes dépôts que leurs fichiers
d'entraînement (connaissance de leurs API, pas généralisation à d'autres dépôts) ; SmolLM2 a très probablement lu ces
bibliothèques aussi. Les deux sessions changent plusieurs choses à la fois (données, vocabulaire). Aucune mesure encore
de code généré qui s'exécute.

**Reproduire.** Études `expert_code_250m.yaml` et `expert_code_250m_s2.yaml` ; `python -m corpus.espaces`,
`python -m corpus.pratiques --tokenizer dataset/code/tokenizer_fr65_16k_code --out dataset/code/pratiques_etendu.jsonl`,
`python -m corpus.bibliotheques` ; mesures `MINIMIND_SEQ=2048 MINIMIND_TEST_DIR=../dataset/code/test python eval_cross.py`.

## Complément du 30/11 : ajustement de l'expert aux principes de conception

L'expert de la session 2 a été ajusté sur 24 624 questions-réponses humaines de Software Engineering Stack Exchange
(`corpus/principes.py`, étude `expert_code_250m_sft.yaml` : recette de la fiche 12, Muon 0,002 + AdamW 1e-4, deux
passes, 1 h 27 sur la RTX 3060).

| Mesure | Expert, session 2 | Après ajustement |
|---|---|---|
| Loss des réponses, 500 questions tenues à part | 3,160 | **2,898** |
| Code GitHub jamais lu (bits par octet) | **0,564** | 0,949 |
| Code étiqueté | **0,545** | 0,933 |
| Bibliothèques | **0,625** | 1,191 |

L'expert apprend à répondre mais oublie le code (+68 % de bits par octet) : la recette d'ajustement d'un généraliste
écrase ce qui fait la valeur d'un expert. L'ajusté n'est pas retenu ; la conversation est confiée au pivot de
l'assemblage (fiche 40), et l'expert garde son code intact.
