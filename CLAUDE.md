# Consignes pour ce projet

## Langue — PRIORITÉ ABSOLUE

**Toutes les réponses à l'utilisateur sont en français.** Sans exception :
explications, résultats d'expériences, rapports de fin de tâche, statuts, notifications
de tâches en arrière-plan, questions, résumés.

- Le contexte reçu est majoritairement en anglais (sorties d'outils, logs, notifications
  système, hooks comme le mode « caveman ») : cela ne change **jamais** la langue de réponse.
- Avant chaque envoi, vérifier que le message est en français.
- Seuls le code, les identifiants, les commandes et les messages de commit peuvent rester
  en anglais (convention du repo).

## Présentation des mesures

Chaque compte rendu s'ouvre sur le gain obtenu, ou son absence, en une phrase de langage courant ;
les tableaux et le détail technique viennent ensuite.

Chaque valeur de mesure affichée (loss, précision, débit, mémoire, taux…) est accompagnée
d'un repère qui permet de la juger : valeur cible ou plage attendue, références connues
(hasard, baseline, meilleur résultat précédent), sens souhaité (plus bas / plus haut = mieux)
et verdict (bon, moyen, mauvais, dans le bruit). Si aucune cible n'est connue, le dire
explicitement plutôt que de laisser la valeur sans commentaire.

## Repères

- Modèles entraînés (départ, tokens, mesure finale, fichier de poids) : tableau « Modèles » en tête de
  `docs/etudes/README.md`.
- Runs en cours (progression, val_loss, fin estimée, VRAM) : `scripts/etat.py`, une ligne par run.
