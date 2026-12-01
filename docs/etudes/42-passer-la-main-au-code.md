# 42 — Passer la main à l'expert code : rien à transmettre

**Question.** Le protocole qui a marché avec l'expert exécution (fiche 41) marche-t-il avec l'expert code ? À une
demande de fonction en français, le pivot écrit l'en-tête et la docstring dans le format de l'expert, l'expert écrit le
corps, et des tests cachés jugent la fonction.

**Principe.** `corpus/appel_code.py` : 44 familles de tâches écrites à la main (énoncé français, nom, docstring anglaise,
solution de référence, générateur d'entrées), dont 8 tenues à part, jamais vues. Conversations d'appel : ligne
d'étiquettes « # pratiques : fonctions courtes ; documenté ; tests », en-tête, docstring, corps, un test, une phrase.
Banc (`trainer/eval_appel_code.py`) : 100 demandes en français (60 de familles vues, avec d'autres constantes et
tournures ; 40 de familles nouvelles), décodage glouton ; la première fonction de la réponse est exécutée sur cinq cas
cachés dans un bac à sable Docker sans réseau, en lecture seule, mémoire, processus et durée limités
(`trainer/bac_a_sable.py`).

**Protocole.** Le pivot de la fiche 41 ajusté une passe sur 24 000 conversations (12 000 appels au code, 6 000 appels
à l'exécution, 6 000 ordinaires ; 44 min), puis la porte de l'assemblage réentraînée (50 min, lots de 4). Contrôle :
l'expert code seul, à qui l'on donne directement l'étiquette, l'en-tête et la docstring (processeur).

## Résultats

Fonctions qui passent leurs cinq tests cachés (plus haut = mieux ; ±6 à 8 points) :

| Système | Familles vues | Familles nouvelles |
|---|---|---|
| Pivot de la fiche 41 | 7 % | 0 % |
| Assemblage de la fiche 41 | 3 % | 5 % |
| **Pivot ajusté à l'appel au code, seul** | **100 %** | **0 %** |
| Assemblage : pivot ajusté + experts | 65 % | 5 % |
| Contrôle : expert code seul, dans son format | 2 % | 0 % |

Appel à l'exécution (banc de la fiche 41) avec le nouvel assemblage : formules 64 % (inchangé), programmes 60 % (72 %
avant, −12 points, à la limite du bruit).

Exemple de l'expert code seul, famille nouvelle : pour « Count the consonants of a string. », il écrit
`return len(text)`, puis un test sans rapport.

## Conclusion

- **Le pivot apprend les familles par cœur** : 100 % sur les familles vues, avec d'autres constantes et tournures, et
  0 % sur les familles nouvelles. Il récite des solutions ; il ne programme pas.
- **L'expert code n'a rien à transmettre** : même dans son propre format, il n'écrit presque aucune fonction juste
  (2 % et 0 %). Il prolonge du code de façon vraisemblable (0,56 bit par octet), mais écrire une fonction correcte à
  partir d'une description est une autre capacité, qu'il n'a pas appris à 250M avec 265M tokens de code.
- **Le protocole ne transmet qu'une capacité que l'expert possède** : l'expert exécution avait appris à simuler, sur 60M
  tokens de traces justes (fiche 39) ; rien d'équivalent n'existe pour l'écriture de fonctions.
- **Ce qui manquerait** : des données « description → fonction juste » en grand nombre et vérifiées par exécution
  (comme les traces), ou un renforcement par exécution des tests ; mais avec 0 à 2 % de réussite au départ, le signal
  serait très rare.

**Limites.** 44 familles écrites à la main, simples et proches entre elles ; un seul essai par demande ; une graine.

**Reproduire.** `python -m corpus.appel_code` ; ajustement `train_pretrain.py --task sft --data_path
../dataset/code/sft_appel_code.jsonl --from_weight pivot-appel` ; `eval_appel_code.py` (Docker requis).
