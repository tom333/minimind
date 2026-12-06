# 56 — La lignée « corriger » répare les brouillons de l'expert

**Question.** La direction du projet est celle d'experts entraînés à part qui communiquent. À la fiche 50, une lignée
de l'expert code a appris à corriger : sur des fonctions jamais vues, elle répare 63,6 % des bogues injectés
(expert : 30,6 %). L'expert écrit, Python exécute les exemples de l'énoncé ; si la lignée reçoit le brouillon qui
échoue et l'appel qui le fait échouer, dans le format où elle a appris, le système résout-il plus de problèmes que
l'expert seul tirant autant de candidats ? Aucun entraînement.

**Protocole** (écrit avant toute mesure : `docs/etudes/scripts/56/choix.txt`).
- *Brouillons* : parmi la réponse gloutonne et les 10 premiers tirages de l'expert (passes à 100 tirages des fiches
  52 et 53), les textes distincts qui ratent les exemples de l'énoncé.
- *Invite du correcteur*, format appris par la lignée (`corpus/taches.py`, tâche corriger) : `# Buggy version`,
  l'énoncé et le brouillon, `# <appel> returns <valeur> instead of <attendu>` (ou `raises <erreur>`) pour le premier
  exemple qui échoue, exécuté dans le bac à sable, puis `# Fixed version` et l'énoncé.
- *Une réparation tirée par brouillon* (T 0,8, top-p 0,95, 256 tokens), jugée comme un candidat ordinaire. Un essai
  à blanc avait montré que la réparation gloutonne recopie le brouillon 3 fois sur 4, d'où le tirage.
- *Correcteurs* : la lignée « corriger 2 » (`out/evolution/niches_s1_temoin2_1024.pth`) ; témoin : l'expert de départ
  dans le même rôle, mêmes invites, même graine.
- *Mesure* : union des 11 candidats ordinaires et des réparations, contre autant de candidats ordinaires pris dans
  les 100 tirages (11 + nombre de réparations, problème par problème) ; règle « premier » et plafond.
- *Verdicts fixés d'avance*, somme MBPP+ et HumanEval+, test du signe bilatéral, p < 0,05 : « la réparation aide »
  si « premier » de l'union bat « premier » d'autant de candidats ordinaires ; « le spécialiste compte » si la lignée
  bat l'expert dans le rôle du correcteur. Le banc maison n'a pas été mesuré (resserrement écrit avant la mesure).

## Résultats

Plus haut = mieux. Repère : sur MBPP+, un tirage ordinaire passe ses exemples 12,0 fois sur 100 (fiche 53).

| | MBPP+ (362), lignée corriger | MBPP+, expert en correcteur | HumanEval+ (164), lignée corriger | HumanEval+, expert en correcteur |
|---|---|---|---|---|
| Réparations tirées | 3 276 | 3 276 | 1 241 | 1 241 |
| Identiques au brouillon | 2 185 (67 %) | 1 893 (58 %) | 803 (65 %) | 679 (55 %) |
| Passent les exemples | 29 (0,9 %) | 65 (2,0 %) | 1 (0,1 %) | 13 (1,0 %) |
| Justes | 12 | 30 | 0 | 4 |
| « Premier » : 11 ordinaires seuls | 71 | 71 | 12 | 12 |
| « Premier » : union avec les réparations | 73 | 74 | 12 | 12 |
| « Premier » : autant de candidats ordinaires | **81** | **81** | **14** | **14** |
| Plafond : union / autant d'ordinaires | 90 / 102 | 91 / 102 | 15 / 19 | 15 / 19 |
| Problèmes nouveaux (aucun juste parmi 101 ordinaires) | 0 | 0 | 0 | 0 |
| Minutes de carte (écriture) | 6,0 | 7,5 | 8,0 | 7,8 |

- **Verdict « la réparation aide » : non, et l'écart est dans l'autre sens.** Somme des deux bancs, union avec la
  lignée contre autant de candidats ordinaires : « premier » 0 problème gagné, 10 perdus (p = 0,002) ; plafond 0
  gagné, 16 perdus (p < 0,001).
- **Verdict « le spécialiste compte » : non.** La lignée contre l'expert en correcteur : 1 gagné, 2 perdus. L'expert
  de départ, qui n'a jamais appris à corriger, répare plutôt mieux (65 réparations qui passent contre 29).
- **Une réparation vaut 6 à 13 fois moins qu'un tirage neuf** : elle passe les exemples 0,9 à 2,0 fois sur 100,
  contre 12 pour un tirage ordinaire, au même coût de carte.
- **Le brouillon ancre le correcteur.** Deux réparations sur trois recopient le brouillon tel quel ; les autres le
  modifient sans le sauver. La lignée a appris des bogues d'un seul token injectés dans une fonction juste ; les
  brouillons de l'expert sont faux autrement (mauvaise idée, cas oubliés), et leur lecture détourne aussi l'expert de
  départ des réponses qu'il aurait tirées sans eux.

## Conclusion

- **Négatif, nettement.** Deux experts qui se passent un brouillon faux font moins bien qu'un seul qui retire. Sur
  des modèles bien plus grands (Code Llama, GPT-3.5, GPT-4), Olausson et al. (arXiv 2306.09896, ICLR 2024) trouvent
  déjà qu'une fois le coût de la réparation compté, ses gains sont souvent modestes et parfois nuls.
- **Ce que la lignée a appris ne sert pas ici** : son gain de la fiche 50 (30,6 → 63,6 %) porte sur des bogues
  d'un token, pas sur les erreurs réelles de l'expert. La fiche 52 avait déjà trouvé qu'une réparation à un token
  près ne donne rien.
- **Pour la communication entre experts** : le canal « brouillon faux + appel qui échoue » ne transmet rien d'utile
  à cette taille. Reste à mesurer des experts qui écrivent chacun de leur côté (étude 58, écrite, non lancée).

**Limites.** Une seule réparation par brouillon, une graine ; un seul format d'invite, celui appris par la lignée ; un
seul tour (pas de réparation de la réparation) ; banc maison non mesuré ; brouillons limités aux 11 premiers candidats.

**Reproduire.** Depuis `trainer/` : `python ../docs/etudes/scripts/56/reparer.py mbpp` puis `… humaneval` (RTX 3060,
17 min chacun, bac à sable compris), puis `… bilan` (processeur). Entrées : passes à 100 tirages
(`out/evals/verifier_<banc>_k100.jsonl`). Sorties : `out/evals/reparer_<banc>.{jsonl,json}`,
`reparer_comparaison.json` ; MLflow : expérience `minimind-evolution`, runs `reparer_mbpp`, `reparer_humaneval`,
`reparer_comparaison`.
