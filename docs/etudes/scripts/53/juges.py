"""Règles de choix du juge, comparées sur une table de table_juge.py (out/evals/table_juge_<banc>.json) sans relancer
le bac à sable. Candidats d'un problème : ceux qui passent les exemples de l'énoncé, tirages de l'expert (textes
identiques réunis, `count` = nombre de tirages) puis fonctions de l'index ; aucun : réponse gloutonne. Seule la
colonne « right » vient des tests cachés : elle ne sert qu'à noter le choix.

Règles, fixées le 2026-12-06 avant la première mesure sur le banc maison :
  premier             le premier candidat (« expert d'abord » de la fiche 52)
  accord              fiche 52 : groupes de sorties identiques sur les 20 premières sondes, textes distincts comptés
                      une fois ; le plus grand groupe, à égalité le plus tôt ; son premier candidat
  accord pondéré      le même, chaque tirage compte (un texte tiré 30 fois pèse 30)
  accord 40           accord sur toutes les sondes (jusqu'à 40, dont 20 à deux transformations)
  consensus 20        accord partiel, à la manière de MBR-exec (Shi et al. 2022) : la note d'un candidat est le nombre
                      de paires (autre tirage, sonde) où leurs sorties sont identiques, sur les 20 premières sondes ;
                      la meilleure note, à égalité le plus tôt
  consensus 40        le même sur toutes les sondes
  consensus 40 sans constantes
                      le même, sans choisir un candidat qui rend la même valeur sur toutes les sondes (3 au moins)
                      quand un autre candidat varie : l'exemple recopié en dur est le faux positif typique d'un énoncé
                      à un seul exemple
Règles du second tour, fixées le 2026-12-06 après l'analyse du premier tour sur le banc maison (la moitié des votes
perdus le sont dans un groupe qui contient les candidats justes : les sondes ne les distinguent pas des faux), avant
leur mesure ; elles demandent une table construite avec --riches (sondes tirées des constantes du code des candidats) :
  accord riche            accord sur toutes les sondes, anciennes et tirées des constantes
  accord riche pondéré    le même, chaque tirage compte
  consensus riche         consensus sur toutes les sondes
Règles du troisième tour, fixées le 2026-12-06 après le second tour (156 au mieux ; 27 groupes gagnants mêlés le
restent), avant leur mesure ; elles demandent une table construite avec --fuzz (test différentiel : valeurs types du
genre de chaque argument) :
  consensus fuzz          consensus sur toutes les sondes
  consensus fuzz domaine  le même, sur les seules sondes où la moitié des tirages au moins rendent une valeur (pas
                          d'erreur) : deux candidats justes peuvent différer hors du domaine de la fonction
  accord fuzz domaine     accord exact sur ces mêmes sondes
Les règles des tours précédents ne lisent que leurs sondes (« old », puis jusqu'à « rich ») : sur une table plus
large, elles redonnent leurs notes.
Repères : hasard (espérance d'un candidat tiré au hasard parmi ceux qui passent) et plafond (un candidat juste).

Usage : python -I juges.py corpus|humaneval|mbpp[_riches|_fuzz] [--no_mlflow] [--only premier,accord]   (--only : contrôle, rien d'enregistré)"""
import json
import os
import sys

ROOT = "/data/projets/perso/minimind"
sys.path.insert(0, ROOT)

bench = sys.argv[1]
table = json.load(open(os.path.join(ROOT, "out", "evals", f"table_juge_{bench}.json"), encoding="utf-8"))
rows = table["problems"]


def votable(row):
    return len(row["candidates"]) > 1 and row["probes"]


def outputs(cand, width, row=None, keep=None):
    """Sorties d'un candidat sur les `width` premières sondes anciennes ; width = 0 : anciennes et riches ; width = -1 :
    toutes ; `keep` : rangs des sondes gardées (filtre de domaine)."""
    if cand["outputs"] is None:
        return None
    if keep is not None:
        return [cand["outputs"][i] for i in keep if i < len(cand["outputs"])]
    if width == -1:
        return cand["outputs"]
    if not width:
        return cand["outputs"][: row.get("rich", len(cand["outputs"]))] if row is not None else cand["outputs"]
    return cand["outputs"][: min(width, row.get("old", width))] if row is not None else cand["outputs"][:width]


def domain(row):
    """Rangs des sondes où la moitié des tirages au moins rendent une valeur."""
    cands = [c for c in row["candidates"] if c["outputs"] is not None]
    total = sum(c["count"] for c in cands)
    width = max((len(c["outputs"]) for c in cands), default=0)
    return [i for i in range(width) if 2 * sum(c["count"] for c in cands if i < len(c["outputs"]) and not c["outputs"][i].startswith("ERR:")) >= total]


def accord(row, width=20, weighted=False, keep=None):
    groups = {}
    for c, cand in enumerate(row["candidates"]):
        key = json.dumps(outputs(cand, width, row, keep)) if cand["outputs"] is not None else f"échec {c}"
        groups.setdefault(key, []).append(c)
    weight = lambda g: sum(row["candidates"][c]["count"] for c in g) if weighted else len(g)  # noqa: E731
    return max(groups.values(), key=lambda g: (weight(g), -g[0]))[0]


def consensus(row, width=40, constants=True, keep=None):
    cands = row["candidates"]
    outs = [outputs(c, width, row, keep) for c in cands]
    score = []
    for c, mine in enumerate(outs):
        if mine is None:
            score.append(-1)
            continue
        total = (cands[c]["count"] - 1) * len(mine)  # ses propres doublons sont d'autres tirages identiques
        for d, other in enumerate(outs):
            if d != c and other is not None:
                total += cands[d]["count"] * sum(a == b for a, b in zip(mine, other))
        score.append(total)
    allowed = range(len(cands))
    if not constants:
        flat = [o is not None and len(o) >= 3 and len(set(o)) == 1 and not o[0].startswith("ERR:") for o in outs]
        if not all(flat):
            allowed = [c for c in allowed if not flat[c]]
    return max(allowed, key=lambda c: (score[c], -c))


RULES = {
    "premier": lambda row: 0,
    "accord": lambda row: accord(row),
    "accord pondéré": lambda row: accord(row, weighted=True),
    "accord 40": lambda row: accord(row, width=40),
    "consensus 20": lambda row: consensus(row, width=20),
    "consensus 40": lambda row: consensus(row),
    "consensus 40 sans constantes": lambda row: consensus(row, constants=False),
}
if table.get("rich"):
    RULES |= {
        "accord riche": lambda row: accord(row, width=0),
        "accord riche pondéré": lambda row: accord(row, width=0, weighted=True),
        "consensus riche": lambda row: consensus(row, width=0),
    }
if table.get("fuzz"):
    RULES |= {
        "consensus fuzz": lambda row: consensus(row, width=-1),
        "consensus fuzz domaine": lambda row: consensus(row, keep=domain(row)),
        "accord fuzz domaine": lambda row: accord(row, keep=domain(row)),
    }
only = next((a.split("=", 1)[1] if "=" in a else sys.argv[sys.argv.index(a) + 1] for a in sys.argv if a.startswith("--only")), "")
if only:
    RULES = {name: rule for name, rule in RULES.items() if name in only.split(",")}
choices = {name: [] for name in RULES}
for row in rows:
    for name, rule in RULES.items():
        if not row["candidates"]:
            choices[name].append(row["greedy"])
        else:
            pick = rule(row) if votable(row) or name == "premier" else 0
            choices[name].append(row["candidates"][pick]["right"])
n = len(rows)
chance = sum(sum(c["right"] for c in row["candidates"]) / len(row["candidates"]) if row["candidates"] else row["greedy"] for row in rows)
ceiling = sum(any(c["right"] for c in row["candidates"]) if row["candidates"] else row["greedy"] for row in rows)
open_ = sum(any(c["right"] for c in row["candidates"]) and not all(c["right"] for c in row["candidates"]) for row in rows)
print(f"{bench} : {n} problèmes, index de {table['index_functions']} fonctions ; un candidat passe les exemples pour {sum(bool(r['candidates']) for r in rows)} ; "
      f"vote possible pour {sum(bool(votable(r)) for r in rows)} ; le choix compte (candidats justes et faux) pour {open_} ; plafond {ceiling} ; hasard {chance:.1f}")
base = choices.get("accord", choices[next(iter(choices))])
result = {"problems": n, "ceiling": ceiling, "chance": round(chance, 1), "choice_matters": open_}
for name, got in choices.items():
    won = sum(g and not b for g, b in zip(got, base))
    lost = sum(b and not g for g, b in zip(got, base))
    print(f"  {name:30s} {sum(got):4d} / {n} ({100 * sum(got) / n:.1f} %) ; face à « accord » : {won} gagnés, {lost} perdus")
    result[name.replace(" ", "_").replace("é", "e")] = sum(got)
if only:
    sys.exit(0)
json.dump({**result, "choices": {name: [bool(x) for x in got] for name, got in choices.items()}}, open(os.path.join(ROOT, "out", "evals", f"juges_{bench}.json"), "w", encoding="utf-8"))
if "--no_mlflow" not in sys.argv:
    from trainer import evolution
    from trainer.provenance import git_commit

    tags = {"git_commit": git_commit(), "fichiers": f"out/evals/juges_{bench}.json, out/evals/table_juge_{bench}.json", "methode": "règles de choix comparées sur la table du juge"}
    mlflow = evolution.tracker("minimind-evolution", f"juges_{bench}", {"bench": bench, "index": table["index"], "k": table["k"], "rules": ", ".join(RULES)}, tags)
    evolution.track(mlflow, "log_metrics", result)
    evolution.track(mlflow, "end_run")
