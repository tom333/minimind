# 40 — Le pivot de l'assemblage apprend à converser

**Question.** Dans l'assemblage d'experts (fiche 36), un modèle tient la conversation : le pivot. Ajusté à la
conversation sans toucher aux experts, apprend-il le format du dialogue en français, et que sait-il dire ?

**Principe.** Le 250M généraliste (6 h 26), au vocabulaire étendu, ajusté sur une sélection de conversations
(`corpus/sft_pivot.py`) : 137 253 conversations, dont 90 795 en français (openhermes_fr, french_instruct, smoltalk_fr,
french_alpaca, OpenAssistant), 24 624 questions-réponses humaines de Stack Exchange (développement) et 21 834
conversations anglaises. Les conversations générées par d'autres modèles ne servent qu'au format du dialogue
(décision du 30/11) ; seules les réponses comptent dans la loss.

**Protocole.** Recette de la fiche 12 (Muon 0,002 + AdamW 1e-4), une passe, fenêtre de 1 024 tokens, deux T4 de Kaggle
en fp16 (chaque carte ses propres lots, correctif du 30/11), arrêt à 8 h au pas 14 980 sur 16 907 (89 %). Mesures sur
processeur : loss des réponses sur 200 conversations françaises tenues à part (même source que l'entraînement) et 200
questions Stack Exchange jamais lues ; réponses à cinq questions, décodage glouton, pénalité de répétition 1,2.

## Résultats

| Loss des réponses (plus bas = mieux) | Avant | Après |
|---|---|---|
| Conversations françaises tenues à part | 2,685 | **1,205** |
| Questions Stack Exchange (humaines) | 3,658 | **2,983** |

Repère : l'expert code ajusté sur les seules questions Stack Exchange atteignait 2,898 (fiche 38), en perdant son code.

Loss de validation pendant l'entraînement : 2,233 (pas 2 000), 1,947 (10 000), 1,807 (14 000).

Réponses du pivot (extraits) :

| Question | Réponse | Verdict |
|---|---|---|
| Qu'est-ce que le principe YAGNI ? | « un ensemble de règles qui permet aux développeurs de créer, modifier ou supprimer des fonctionnalités… » | Faux |
| Fonction Python de moyenne | `if not liste: return 0`, `sum(liste) / len(liste)`, puis des `input()` hors sujet | À moitié |
| Liste ou tuple en Python ? | « des objets de type `List<T>` », un tuple écrit entre crochets | Faux |
| Capitale de l'Australie ? | « New York » | Faux |
| Qu'est-ce qu'une API REST ? | « Responsive Transfer Protocol… » | Faux |

## Conclusion

- **Le format du dialogue s'apprend très bien** : français fluide, ton d'assistant, code mis en forme ; −1,48 de loss
  sur les réponses françaises, −0,68 sur les questions techniques humaines, sans abîmer aucun expert.
- **Le fond est faux presque partout** : à 250M et ~0,3 milliard de tokens de connaissances, le modèle sait la forme,
  pas les faits. Les connaissances devront venir des experts (branchés par le mélange des sorties, à réentraîner sur
  des conversations) et, pour le développement, d'une recherche dans la documentation (couche agentique).

**Limites.** Une graine ; ajustement arrêté à 89 % ; jeu de test français de même source que l'entraînement (format
très régulier) ; cinq questions seulement pour le jugement qualitatif.

**Reproduire.** `python -m corpus.sft_pivot` ; étude `pivot_sft.yaml` ou noyau Kaggle (`MINIMIND_KAGGLE_SFT_FILE=sft_pivot.jsonl`) ;
`trainer/eval_reponses.py` ; `trainer/discuter.py poids.pth@fiche.json "question"`.
