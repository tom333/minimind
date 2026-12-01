# 41 — Le pivot passe la main à l'expert : un protocole appris

**Question.** Dans l'assemblage (fiches 36 et 40), un expert n'écrit que dans son propre format : une question posée en
français (« que renvoie f(3) ? ») n'appelait jamais l'expert exécution. Le pivot peut-il apprendre à lui passer la
main, en réécrivant la question dans son format, puis à reprendre la réponse ?

**Principe.** `corpus/appel_execution.py` génère des conversations où l'assistant réécrit le programme dans le format
des traces (« # exécution de f(3) »), écrit la trace et la valeur rendue, puis conclut en une phrase (« f(3) renvoie
7. »). Deux sortes de questions : une fonction décrite par une formule (« f(x) renvoie x * 2 + 1 »), réécrite en étapes ;
un programme donné dans la question. Programmes réellement exécutés : réponses justes par construction, sans
enseignant. Dans l'assemblage, l'expert exécution reconnaît son format et écrit la trace ; la porte, réentraînée,
choisit qui écrit chaque token.

**Protocole.** Le pivot conversationnel (fiche 40) ajusté une passe sur 24 000 conversations : 12 000 appels générés et
12 000 conversations ordinaires (42 min sur la RTX 3060, lots de 4 cumulés 4 fois). Puis la porte de l'assemblage
(pivot ajusté + expert code + expert exécution) réentraînée sur les données de la fiche 40 et 5 000 appels (27 min).
Banc (`trainer/eval_appel.py`) : 100 questions en français jamais vues, 50 par sorte (±7 points), décodage glouton,
valeur exacte. Plus haut = mieux.

## Résultats

| Système | Formules | Programmes donnés |
|---|---|---|
| Pivot conversationnel (fiche 40) | 0 % | 0 % |
| Pivot ajusté à l'appel, seul | 66 % | 24 % |
| **Assemblage : pivot ajusté + experts** | 64 % | **72 %** |

Repère : l'expert exécution seul, sur des programmes de même longueur donnés dans son format, trouve 82 à 92 % des
valeurs (fiche 39).

Part de chaque tête dans la sortie, sur les conversations d'appel : expert exécution 0,57, pivot 0,34, expert code
0,09. Sur les questions-réponses Stack Exchange : expert code 0,56. Loss par domaine de l'assemblage : appels 1,005 ;
code 1,276 ; traces 0,571 ; conversations françaises 2,138 ; Stack Exchange 3,176.

Réponse de l'assemblage à « Que renvoie f(3) si f(x) renvoie x * 2 + 1 ? » (le pivot écrit 88 % des tokens,
l'expert exécution 12 %, c'est-à-dire la trace) :

```
def f(x):
    y = x * 2
    y = y + 1
    return y

# exécution de f(3)
# ligne 2 : y = 6
# ligne 3 : y = 7
# retour : 7

f(3) renvoie 7.
```

## Conclusion

- **La collaboration par un protocole en texte marche** : sur les programmes donnés, l'assemblage trouve 72 % des
  valeurs contre 24 % pour le pivot seul. Le pivot met la question au format de l'expert, l'expert exécute, le pivot
  conclut. C'est la première forme de couche agentique du projet, apprise sans enseignant.
- **Sur les formules courtes, le pivot seul suffit** (66 % contre 64 %, dans le bruit) : une ou trois étapes, il les
  calcule lui-même.
- **Le reste ne s'améliore pas** : les questions de connaissances (YAGNI) restent fausses ; la fonction des nombres
  pairs, juste avec l'assemblage précédent, est fausse ici (décodage glouton, un seul essai). Les réponses commencent
  par une balise `</think>` héritée des données de conversation, à nettoyer.

**Limites.** 50 questions par sorte ; programmes du générateur de la fiche 39 ; une graine ; deux changements à la fois
(pivot ajusté et porte réentraînée) pour l'assemblage.

**Reproduire.** `python -m corpus.appel_execution` ; ajustement `train_pretrain.py --task sft --data_path
../dataset/code/sft_appel.jsonl --from_weight pivot-sft` ; `couture.py --every 0 --mix_heads 1 --save …` ;
`eval_appel.py pivot.pth@fiche --experts … --mix …`.
