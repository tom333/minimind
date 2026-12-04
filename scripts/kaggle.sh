#!/usr/bin/env bash
# Pilotage de Kaggle (GPU gratuit) depuis ce PC. Prérequis : jeton d'API dans ~/.kaggle/access_token (chmod 600).
#   scripts/kaggle.sh donnees                     crée ou met à jour le jeu de données privé (tokens en cache + tokenizer, ~2 Go)
#   scripts/kaggle.sh lancer diagnostic|bench     mesure la machine avec notre banc de débit
#   scripts/kaggle.sh lancer train NOM "ARGS"     entraînement (ARGS = options de train_pretrain.py) ; relancer la
#                                                 même commande après une session coupée : le run reprend où il s'était arrêté
#   scripts/kaggle.sh etat | sorties              état du dernier lancement / téléchargement de out/ dans out/kaggle/
#   scripts/kaggle.sh code                        envoie le code enregistré (git archive HEAD) dans un jeu privé ; avec
#                                                 MINIMIND_KAGGLE_CODE=1, `lancer` l'utilise au lieu de cloner GitHub
#   MINIMIND_KAGGLE_RUNS='[["nom", "ARGS", "corpus"], …]' scripts/kaggle.sh lancer paralleles NOM
#                                                 plusieurs entraînements en même temps, une carte chacun ; « corpus »
#                                                 (facultatif) choisit le cache de tokens du run parmi ceux du jeu de
#                                                 données (les autres y sont ajoutés par MINIMIND_KAGGLE_EXTRA)
set -euo pipefail
cd "$(dirname "$0")/.."
KAGGLE="uv run --quiet kaggle"
USER_K=$($KAGGLE config view | sed -n 's/^- username: //p')
CORPUS=${MINIMIND_KAGGLE_CORPUS:-pretrain_fr65}
# dossier du corpus et tokenizer (ex. dataset/code et dataset/code/tokenizer_fr65_16k_code pour les experts du code)
DATA_DIR=${MINIMIND_KAGGLE_DATA_DIR:-dataset/fr_en}; TOKENIZER=${MINIMIND_KAGGLE_TOKENIZER:-dataset/fr_en/tokenizer_fr65_16k}
# un jeu de données Kaggle par corpus : le script distant prend le premier cache de tokens qu'il trouve
DATASET="$USER_K/minimind-fr-en$([ "$CORPUS" = pretrain_fr65 ] || printf '%s' "-${CORPUS#pretrain_fr65}")"; KERNEL="$USER_K/${MINIMIND_KAGGLE_KERNEL:-minimind-gpu}"; BUILD=$PWD/out/kaggle_build   # sur le même disque que le corpus : liens physiques, pas de copie

case "${1:-}" in
  donnees)
    mkdir -p "$BUILD/data" && find "$BUILD/data" -mindepth 1 -delete; mkdir -p "$BUILD/data/$(basename "$TOKENIZER")"
    if [ -n "${MINIMIND_KAGGLE_SFT_FILE:-}" ]; then ln -f "$PWD/$DATA_DIR/$MINIMIND_KAGGLE_SFT_FILE" "$BUILD/data/"   # conversations (ajustement)
    else for f in train_rand2000.npy val_rand2000.npy val_rand2000.langs.json; do ln -f "$PWD/$DATA_DIR/$CORPUS.jsonl.$f" "$BUILD/data/"; done; fi
    cp -f "$TOKENIZER"/* "$BUILD/data/$(basename "$TOKENIZER")/"
    for f in ${MINIMIND_KAGGLE_EXTRA:-}; do ln -f "$(readlink -f "$f")" "$BUILD/data/$(basename "$f")"; done   # ex. poids de départ
    printf '{"title": "%s", "id": "%s", "licenses": [{"name": "other"}]}\n' "${DATASET#*/}" "$DATASET" > "$BUILD/data/dataset-metadata.json"
    if $KAGGLE datasets status "$DATASET" >/dev/null 2>&1; then $KAGGLE datasets version -p "$BUILD/data" -m "mise à jour" --dir-mode zip
    else $KAGGLE datasets create -p "$BUILD/data" --dir-mode zip; fi ;;   # privé par défaut
  lancer)
    mode=$2; name=${3:-$mode}; args=${4:-}; mkdir -p "$BUILD/kernel"
    # la sortie de la session précédente n'est attachée (pour la reprise) que si le notebook existe déjà
    EXISTE=non; $KAGGLE kernels status "$KERNEL" >/dev/null 2>&1 && EXISTE=oui
    python3 - "$mode" "$name" "$args" <<PY
import json, sys
mode, name, args = sys.argv[1:4]
config = {"mode": mode, "name": name, "args": args.split(), "ref": "experiments", "runs": json.loads(__import__("os").environ.get("MINIMIND_KAGGLE_RUNS", "[]")), "repo": "https://github.com/tom333/minimind",
          "gpus": int(__import__("os").environ.get("MINIMIND_KAGGLE_GPUS", "1")), "sft_file": __import__("os").environ.get("MINIMIND_KAGGLE_SFT_FILE", ""), "max_hours": float(__import__("os").environ.get("MINIMIND_KAGGLE_HOURS", "11")), "mlflow_uri": "https://mlflow.tgu.ovh", "input": "/kaggle/input", "out": "/kaggle/working/out"}
src = open("cloud/run.py").read().replace("__CONFIG__", repr(config))
open("$BUILD/kernel/run.py", "w").write(src)
meta = {"id": "$KERNEL", "title": "$(basename $KERNEL)", "code_file": "run.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": ["$DATASET"] + (["$USER_K/minimind-code"] if __import__("os").environ.get("MINIMIND_KAGGLE_CODE") == "1" else []), "kernel_sources": ["$KERNEL"] if mode == "train" and "$EXISTE" == "oui" else [], "competition_sources": []}
json.dump(meta, open("$BUILD/kernel/kernel-metadata.json", "w"), indent=1)
PY
    $KAGGLE kernels push -p "$BUILD/kernel" --accelerator "${MINIMIND_KAGGLE_GPU:-NvidiaTeslaT4}" ;;
  code)
    mkdir -p "$BUILD/code" && find "$BUILD/code" -mindepth 1 -delete
    git archive --format=tar.gz -o "$BUILD/code/minimind-code.tar.gz" HEAD
    printf '{"title": "minimind-code", "id": "%s/minimind-code", "licenses": [{"name": "other"}]}\n' "$USER_K" > "$BUILD/code/dataset-metadata.json"
    if $KAGGLE datasets status "$USER_K/minimind-code" >/dev/null 2>&1; then $KAGGLE datasets version -p "$BUILD/code" -m "$(git log -1 --format=%h)"
    else $KAGGLE datasets create -p "$BUILD/code"; fi ;;
  etat) $KAGGLE kernels status "$KERNEL" ;;
  sorties) mkdir -p out/kaggle && $KAGGLE kernels output "$KERNEL" -p out/kaggle && ls -la out/kaggle ;;
  *) sed -n 2,8p "$0" ;;
esac
