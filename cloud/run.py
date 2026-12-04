"""
Script exécuté SUR la machine distante (Kaggle ou Colab). Il n'est pas lancé à la main : scripts/kaggle.sh
ou scripts/colab.sh y injecte la configuration (CONFIG) puis l'envoie.

Déroulé : diagnostic de la machine → clone du dépôt → environnement Python identique au nôtre (uv) →
branchement des données → reprise d'un run interrompu si un point de reprise existe → exécution du mode
demandé. Tout ce qui doit survivre va dans CONFIG["out"] (sortie du notebook Kaggle, dossier Colab ou Drive).
Modes : diagnostic (machine + banc de débit court), bench (banc complet), train (entraînement avec
reprise et arrêt propre avant la limite de durée de la session).
"""

import glob
import os
import shutil
import subprocess
import sys

CONFIG = __CONFIG__

SRC, OUT, INPUT = "/tmp/minimind", CONFIG["out"], CONFIG["input"]  # code et environnement hors de la sortie sauvegardée
PIPEFAIL = "set -o pipefail; "  # le code de sortie est celui de l'entraînement, pas celui du grep qui filtre son journal


def sh(cmd, check=True):
    print(f"\n$ {cmd}", flush=True)
    return subprocess.run(PIPEFAIL + cmd, shell=True, check=check, executable="/bin/bash").returncode


def start_weights(argv):
    """« --from_dir auto » : remplacé par le dossier des poids de départ, cherchés dans les entrées."""
    if "--from_dir" in argv and argv[argv.index("--from_dir") + 1] == "auto":
        weight = argv[argv.index("--from_weight") + 1]
        found = glob.glob(f"{INPUT}/**/{weight}_[0-9]*.pth", recursive=True)  # pas les points de reprise (_resume.pth)
        if not found:
            sys.exit(f"Poids de départ {weight}_*.pth introuvables dans {INPUT}")
        argv[argv.index("--from_dir") + 1] = os.path.dirname(found[0])
        print("poids de départ :", found[0], flush=True)
    return argv


def cuda_ok(python):
    return sh(f"{python} -c 'import torch, sys; print(torch.__version__, torch.cuda.is_available()); "
              f"sys.exit(0 if torch.cuda.is_available() and hasattr(torch.optim, \"Muon\") else 1)'", check=False) == 0


# 1. la machine
sh("nvidia-smi", check=False)
sh("nproc; free -g | head -2; df -h /tmp | cat", check=False)

# 2. le code
os.makedirs(OUT, exist_ok=True)
archives = glob.glob(f"{INPUT}/**/minimind-code.tar.gz", recursive=True)
# Kaggle décompresse les archives des jeux de données : on cherche aussi l'arbre du code déjà décompressé
trees = [os.path.dirname(os.path.dirname(p)) for p in glob.glob(f"{INPUT}/**/trainer/train_pretrain.py", recursive=True)]
if archives:  # code envoyé en archive privée (scripts/kaggle.sh code) : pas besoin de le publier sur GitHub
    sh(f"rm -rf {SRC}; mkdir -p {SRC} && tar xzf {archives[0]} -C {SRC}")
    os.chdir(SRC)
    print("code : archive", archives[0], flush=True)
elif trees:
    sh(f"rm -rf {SRC}; cp -r {trees[0]} {SRC}")
    os.chdir(SRC)
    print("code : arbre décompressé", trees[0], flush=True)
else:
    sh(f"rm -rf {SRC}; git clone --depth 1 -b {CONFIG['ref']} {CONFIG['repo']} {SRC}")
    os.chdir(SRC)
    sh("git log --oneline -1")

# 3. l'environnement : celui du dépôt (uv.lock). Si le pilote de la machine est trop ancien pour les
#    bibliothèques CUDA verrouillées, on réinstalle PyTorch pour une version de CUDA antérieure.
sh("pip install -q uv")
python = f"{SRC}/.venv/bin/python"
sh("uv sync --frozen --no-dev", check=False)
if not cuda_ok(python):
    for index in ("cu128", "cu126"):
        sh(f"uv pip install --python {python} --reinstall torch --index-url https://download.pytorch.org/whl/{index}", check=False)
        if cuda_ok(python):
            break
    else:
        sys.exit("Aucune version de PyTorch avec GPU et optimiseur Muon n'a pu être installée : voir le journal.")

# 4. les données (entraînement seulement) : tokens en cache (.npy), étiquettes de langue et tokenizer
if CONFIG["mode"] in ("train", "paralleles"):
    # ajustement (--task sft) : un fichier de conversations (CONFIG["sft_file"]) au lieu de tokens en cache
    sft_file = CONFIG.get("sft_file", "")
    caches = sorted(glob.glob(f"{INPUT}/**/{sft_file}" if sft_file else f"{INPUT}/**/*.train_rand2000.npy", recursive=True))
    # le code décompressé contient le tokenizer d'origine de MiniMind (6 400 tokens) dans model/ : ce n'est pas le nôtre
    tokenizers = [t for t in glob.glob(f"{INPUT}/**/tokenizer.json", recursive=True) if not any(t.startswith(tree + "/") for tree in trees)]
    if not caches or not tokenizers:
        sh(f"find {INPUT} -maxdepth 4 | head -50", check=False)
        sys.exit(f"Données introuvables dans {INPUT} : ont-elles été envoyées ?")
    data_path = caches[0] if sft_file else caches[0][: -len(".train_rand2000.npy")]
    tokenizer_path = os.path.dirname(tokenizers[0])
    print("données :", data_path, "| tokenizer :", tokenizer_path, flush=True)

# 5. reprise : point de sauvegarde d'une session précédente (Kaggle : sortie du notebook attachée en entrée)
os.makedirs(f"{OUT}/resume", exist_ok=True)
for path in glob.glob(f"{INPUT}/**/out/resume/*_resume.pth", recursive=True):
    shutil.copy(path, f"{OUT}/resume/")
    print("point de reprise récupéré :", path, flush=True)

# 6. le travail
gpus = int(CONFIG.get("gpus", 1))
env = ("" if gpus > 1 else "CUDA_VISIBLE_DEVICES=0 ") + "MINIMIND_MLFLOW_URI=" + CONFIG.get("mlflow_uri", "")
# plusieurs GPU sur la machine : entraînement distribué (un lot par carte, gradients moyennés à chaque pas)
launcher = f"{SRC}/.venv/bin/torchrun --standalone --nproc_per_node {gpus}" if gpus > 1 else f"{python} -u"
os.chdir(f"{SRC}/trainer")
if CONFIG["mode"] in ("diagnostic", "bench"):
    only = "--only base,relu2,mod-25,150M" if CONFIG["mode"] == "diagnostic" else ""
    for dtype in CONFIG.get("dtypes", ["bfloat16", "float16"]):
        sh(f"{env} {python} bench_speed.py --dtype {dtype} {only} 2>&1 | grep --line-buffered -v Warning | tee {OUT}/bench_{dtype}.log", check=False)
elif CONFIG["mode"] == "paralleles":  # plusieurs entraînements en même temps, une carte chacun
    cmds = []  # tout est résolu (corpus, poids de départ) avant le premier lancement
    for i, (name, run_args, *corpus) in enumerate(CONFIG["runs"]):
        # troisième élément facultatif : le corpus de ce run, parmi les caches de tokens des entrées (sinon le premier)
        mine = [c for c in caches if os.path.basename(c).startswith(corpus[0] + ".jsonl.")] if corpus else caches
        if not mine:
            sys.exit(f"Corpus {corpus[0]} introuvable parmi {caches}")
        run_args = " ".join(start_weights(run_args.split()))
        cmds.append(f"CUDA_VISIBLE_DEVICES={i} MINIMIND_MLFLOW_URI={CONFIG.get('mlflow_uri', '')} {python} -u train_pretrain.py "
                    f"--data_path {mine[0][: -len('.train_rand2000.npy')]} --tokenizer_path {tokenizer_path} --save_dir {OUT} --save_resume 0 "
                    f"--max_hours {CONFIG.get('max_hours', 8)} --save_weight {name} {run_args} 2>&1 | grep --line-buffered -v Warning > {OUT}/{name}.log")
    procs = []
    for cmd in cmds:
        print(f"\n$ {cmd}", flush=True)
        procs.append(subprocess.Popen(PIPEFAIL + cmd, shell=True, executable="/bin/bash"))
    print("codes de sortie :", [p.wait() for p in procs], flush=True)
elif CONFIG["mode"] == "cmd":  # commande libre dans trainer/ avec l'environnement du dépôt (diagnostics)
    sh(f"{env} {python} {' '.join(CONFIG['args'])} 2>&1 | grep --line-buffered -v Warning | tee {OUT}/{CONFIG['name']}.log", check=False)
else:
    args = " ".join(start_weights(list(CONFIG["args"])))
    try:  # suivi dans MLflow seulement si le serveur est joignable depuis cette machine
        import urllib.request

        urllib.request.urlopen(CONFIG["mlflow_uri"] + "/health", timeout=8)
        args += f" --use_mlflow --mlflow_uri {CONFIG['mlflow_uri']} --mlflow_experiment minimind-kaggle --run_name {CONFIG['name']}"
    except Exception as e:
        print("MLflow injoignable, suivi dans le journal seulement :", type(e).__name__, flush=True)
    code = sh(
        f"{env} {launcher} train_pretrain.py --data_path {data_path} --tokenizer_path {tokenizer_path} "
        f"--save_dir {OUT} --resume_dir {OUT}/resume --save_resume 1 --from_resume 1 "
        f"--max_hours {CONFIG.get('max_hours', 8)} --save_weight {CONFIG['name']} {args} 2>&1 | grep --line-buffered -v Warning | tee -a {OUT}/{CONFIG['name']}.log",
        check=False,
    )
    print("code de sortie de l'entraînement :", code, flush=True)
sh(f"ls -la {OUT} {OUT}/resume; du -sh {OUT}", check=False)
