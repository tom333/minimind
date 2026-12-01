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

## Complément : les experts branchés dans la conversation (01/12)

Assemblage par mélange des sorties (fiche 36, `--every 0 --mix_heads 1`) : le pivot conversationnel, l'expert code
(fiche 38) et l'expert exécution (fiche 39), 761M paramètres gelés ; seule la porte apprend (25 min, 10M tokens d'un
mélange de conversations au gabarit de dialogue, de code, de traces et de prose). La porte lit l'état final du pivot.

Loss par token par domaine (blocs de 340 tokens, plus bas = mieux) :

| Domaine | Pivot seul | Expert code seul | Expert exécution seul | Meilleur des trois | **Assemblage** |
|---|---|---|---|---|---|
| Conversations françaises | 2,201 | 3,428 | 3,477 | 2,201 | **2,035** |
| Questions-réponses Stack Exchange | 3,423 | 3,403 | 4,010 | 3,403 | **3,136** |
| Code | 2,743 | 1,252 | 1,873 | 1,252 | 1,277 |
| Traces d'exécution | 2,371 | 1,876 | 0,545 | 0,545 | 0,570 |
| Prose française | 3,885 | 4,753 | 4,879 | 3,885 | **3,756** |

Part de chaque tête dans la sortie : sur du code brut, l'expert code 0,83 ; sur les traces, l'expert exécution 0,94 ;
sur les conversations Stack Exchange, le pivot 0,50 et l'expert code 0,44 ; sur les conversations françaises, le pivot
0,80. Loss des seules réponses (200 conversations tenues à part) : françaises 1,204 → 1,199 (bruit), Stack Exchange
2,981 → **2,905**.

En génération (décodage glouton), le pivot écrit 81 à 100 % des tokens, même dans les réponses en code : le code des
conversations (blocs Markdown, commentaires en français) ressemble plus à ce que le pivot a appris qu'au code brut de
l'expert. Une question d'exécution posée en français (« que renvoie f(3) ? ») n'appelle pas l'expert exécution, qui ne
reconnaît que le format de ses traces. Les réponses restent pauvres sur le fond.

- **Les experts aident dans la conversation** : −0,17 à −0,27 de loss sur les conversations face au meilleur modèle
  seul, −0,08 sur les seules réponses techniques ; aucune perte sur leurs domaines (+0,025).
- **Mais ils n'écrivent que dans leur format** : pour qu'un expert serve dans le dialogue, il faut que le pivot lui
  passe la main dans ce format (écrire le programme et « # exécution de … », puis lire la valeur rendue). C'est la
  couche agentique : un protocole d'appel des experts, appris sur des conversations générées par programme.
