"""Tests de fumée de la chaîne d'entraînement, sur processeur, avec un corpus synthétique."""

import os

from conftest import train


def test_entrainement_apprend(corpus, tmp_path):
    _, losses, val = train(corpus, tmp_path / "a", "--save_resume", "0")
    assert losses[max(losses)] < losses[min(losses)] - 0.1 and val is not None


def test_reprise_apres_arret_identique_au_run_ininterrompu(corpus, tmp_path):
    """Arrêt programmé au bout d'un instant, puis reprise : mêmes losses pas à pas et même val_loss finale."""
    _, ref_losses, ref_val = train(corpus, tmp_path / "ref", "--save_resume", "0")
    out, _, _ = train(corpus, tmp_path / "b", "--save_resume", "1", "--max_hours", "0.000001")
    assert "arrêt programmé" in out and os.path.exists(tmp_path / "b" / "t_64_resume.pth")
    _, losses, val = train(corpus, tmp_path / "b", "--save_resume", "1", "--from_resume", "1")
    assert losses and all(ref_losses[s] == v for s, v in losses.items()) and val == ref_val


def test_variantes_tournent(corpus, tmp_path):
    for i, extra in enumerate((["--mod_capacity", "0.5"], ["--ternary", "row"], ["--objective", "mdm"], ["--ffn_glu", "0", "--hidden_act", "relu2"])):
        _, losses, val = train(corpus, tmp_path / f"v{i}", "--save_resume", "0", *extra, steps=8)
        assert losses and val is not None, extra


def test_serveur_de_suivi_injoignable_ne_tue_pas_l_entrainement(corpus, tmp_path):
    out, losses, val = train(corpus, tmp_path / "m", "--save_resume", "0", "--use_mlflow", "--mlflow_uri", "http://127.0.0.1:9", steps=8)
    assert "MLflow indisponible" in out and losses and val is not None


def test_mode_distribue_deux_processus(corpus, tmp_path):
    """Deux processus sur processeur (gloo) : l'entraînement distribué va au bout et donne une loss finie."""
    import subprocess
    import sys

    from conftest import ROOT

    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", HF_DATASETS_CACHE=str(tmp_path / "hf"), PYTHONPATH=ROOT)
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "2", "train_pretrain.py",
           "--device", "cpu", "--dtype", "float32", "--data_path", corpus, "--tokenizer_path", "../model", "--packing", "1",
           "--max_seq_len", "64", "--max_steps", "6", "--eval_interval", "6", "--val_docs", "20", "--batch_size", "2",
           "--hidden_size", "64", "--num_hidden_layers", "2", "--use_compile", "0", "--optimizer", "muon",
           "--num_workers", "0", "--save_resume", "0", "--save_dir", str(tmp_path / "d"), "--save_weight", "d"]
    run = subprocess.run(cmd, cwd=os.path.join(ROOT, "trainer"), env=env, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0 and "step 6: val_loss" in run.stdout, run.stdout[-1500:] + run.stderr[-1500:]


def test_arret_anticipe_garde_le_calendrier_de_l_essai_complet(corpus, tmp_path):
    """--stop_fraction : arrêt au tiers du parcours, avec évaluation finale ; le taux d'apprentissage est celui de
    l'essai complet au même pas (pas encore descendu à zéro)."""
    out, losses, val = train(corpus, tmp_path / "s", "--save_resume", "0", "--stop_fraction", "0.34", "--eval_interval", "100")
    assert max(losses) == 8 and val is not None
    _, full, _ = train(corpus, tmp_path / "f", "--save_resume", "0")
    assert all(full[s] == v for s, v in losses.items())


def test_distillation_hors_ligne_identique_a_la_distillation_en_ligne(corpus, tmp_path):
    """Probabilités de l'enseignant précalculées une fois : mêmes losses, pas à pas, qu'en les recalculant à chaque pas."""
    train(corpus, tmp_path / "prof", "--save_resume", "0", steps=8)
    common = ("--save_resume", "0", "--teacher", str(tmp_path / "prof" / "t_64.pth"), "--teacher_hidden_size", "64",
              "--teacher_layers", "2", "--train_subset_tokens", "8192", "--distill_topk", "8")
    _, online, _ = train(corpus, tmp_path / "en_ligne", *common)
    out, offline, _ = train(corpus, tmp_path / "hors_ligne", *common, "--teacher_cache", str(tmp_path / "cache"))
    assert "calculées en" in out and os.path.exists(tmp_path / "cache" / "meta.json")
    assert online.keys() == offline.keys() and all(abs(online[s] - offline[s]) < 2e-3 for s in online)
    out, again, _ = train(corpus, tmp_path / "relu", *common, "--teacher_cache", str(tmp_path / "cache"))
    assert "lues dans" in out and again == offline


def test_comptage_pendant_l_entrainement(corpus, tmp_path):
    """Comptage précalculé : l'occurrence propre de chaque token est bien retirée (sinon les suites rares d'un corpus
    de mots tirés au hasard paraîtraient toutes certaines), et l'entraînement avec la loss de mélange tourne."""
    import json
    import subprocess
    import sys

    from conftest import ROOT

    train(corpus, tmp_path / "base", "--save_resume", "0", steps=8)  # prépare les tokens en cache
    cmd = [sys.executable, "comptage_cache.py", "--donnees", corpus, "--subset_tokens", "8192", "--seq", "64", "--val_docs", "20",
           "--vocab", "6400", "--ordres", "6", "--workers", "2", "--sortie", str(tmp_path / "comptage")]
    run = subprocess.run(cmd, cwd=os.path.join(ROOT, "trainer"), env=dict(os.environ, PYTHONPATH=ROOT), capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
    meta = json.load(open(tmp_path / "comptage" / "meta.json"))
    assert meta["part_quasi_certaine"] < 0.05
    out, losses, val = train(corpus, tmp_path / "mix", "--save_resume", "0", "--train_subset_tokens", "8192", "--count_cache", str(tmp_path / "comptage"))
    assert "comptage pendant l'entraînement" in out and losses and val is not None
    _, plain, _ = train(corpus, tmp_path / "seul", "--save_resume", "0", "--train_subset_tokens", "8192")
    assert losses[1] < plain[1] - 0.5  # dès le premier pas, le comptage aide la loss de mélange


def test_entrainement_par_paquets(corpus, tmp_path):
    """--patch_size 4 : 8 pas par paquets (lots de 16 séquences) puis 15 pas token par token dans le même essai ; la loss
    de validation, toujours mesurée token par token, baisse nettement une fois l'entraînement passé en mode normal."""
    import re

    out, losses, val = train(corpus, tmp_path / "p", "--save_resume", "0", "--patch_size", "4", "--max_tokens", "12288",
                             "--max_steps", "0", "--eval_interval", "8")
    assert "8 pas par paquets (8192 tokens, lots de 16 séquences), puis 15 pas token par token (3840 tokens)" in out
    vals = {int(s): float(v) for s, v in re.findall(r"step (\d+): val_loss ([\d.]+)", out)}
    assert sorted(losses) == list(range(1, 24)) and sorted(vals) == [8, 16, 23] and val < vals[8] - 0.2


def test_ajustement_distribue_deux_processus(tmp_path):
    """Ajustement sur conversations (--task sft) avec deux processus : chacun prend un lot sur deux, autant de lots
    chacun (sinon un processus attendrait l'autre à la fin) ; l'époque compte la moitié des lots et va au bout."""
    import json
    import random
    import subprocess
    import sys

    from conftest import ROOT, WORDS

    rng, data = random.Random(0), tmp_path / "conv.jsonl"
    with open(data, "w", encoding="utf-8") as f:
        for _ in range(60):
            question, answer = (" ".join(rng.choice(WORDS) for _ in range(rng.randint(5, 20))) for _ in range(2))
            f.write(json.dumps({"conversations": [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]}) + "\n")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", HF_DATASETS_CACHE=str(tmp_path / "hf"), PYTHONPATH=ROOT)
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "2", "train_pretrain.py",
           "--task", "sft", "--device", "cpu", "--dtype", "float32", "--data_path", str(data), "--tokenizer_path", "../model",
           "--packing", "0", "--max_seq_len", "64", "--epochs", "1", "--eval_interval", "100", "--val_docs", "20",
           "--batch_size", "2", "--hidden_size", "64", "--num_hidden_layers", "2", "--use_compile", "0", "--optimizer", "muon",
           "--num_workers", "0", "--log_interval", "1", "--save_resume", "0", "--save_dir", str(tmp_path / "d"), "--save_weight", "d"]
    run = subprocess.run(cmd, cwd=os.path.join(ROOT, "trainer"), env=env, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stdout[-1500:] + run.stderr[-1500:]
    assert "(10/10)" in run.stdout and "(11/" not in run.stdout, run.stdout[-1500:]  # 40 conversations, lots de 2, 2 processus
