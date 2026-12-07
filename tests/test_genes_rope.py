"""Briques de trainer/genes_rope.py, sur processeur : tables d'un génome (l'identité redonne les tables d'origine à
l'identique ; PI, NTK et YaRN suivent leurs définitions, YaRN celle de model/rope.py ; température), installation dans
le modèle, génome lu d'un fichier ou d'un nom de schéma, coordonnées de CMA-ES (aller-retour, bornes, pénalité),
CMA-ES sur des fonctions de référence (sphère, ellipsoïde tournée), mesures MLflow d'une génération, perte sur les
noms lus loin (mêmes nombres qu'un calcul direct ; la référence courte ne lit que les dernières positions) ; écriture
par lots avec un génome ; fenêtre de verifier.py ; et une série entière sur un modèle minuscule (MLflow sur un magasin
local)."""

import json
import math
import os
import random
import statistics

import pytest
import torch

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from model.rope import precompute_freqs_cis
from trainer import evolution, genes_rope
from trainer.genes_rope import (
    CMA,
    FACTORS,
    TEMPERATURES,
    decode,
    encode,
    genome,
    install,
    load_genome,
    metrics,
    penalty,
    read,
    schemes,
    tables,
)
from trainer.verifier import last_tokens

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DIM, BASE = 128, 1e6  # têtes de l'expert code 250M : 64 paires, base 10⁶


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(os.path.join(ROOT, "model"))  # tokenizer d'origine de MiniMind, suivi par git


def tiny():
    torch.manual_seed(0)
    return MiniMindForCausalLM(MiniMindConfig(vocab_size=6400, hidden_size=64, num_hidden_layers=2)).eval()  # têtes de 8 : 4 paires


def test_identite_redonne_les_tables_d_origine():
    cos, sin = tables(schemes(DIM, BASE, 4, 2048)["identite"], DIM, BASE, 32768)
    reference = precompute_freqs_cis(DIM, 32768, BASE)
    assert torch.equal(cos, reference[0]) and torch.equal(sin, reference[1])


def test_pi_ntk_yarn_selon_leurs_definitions():
    seeds = schemes(DIM, BASE, 4, 2048)
    assert list(seeds) == ["identite", "pi", "ntk", "yarn"]
    cos, sin = tables(seeds["pi"], DIM, BASE, 8192)  # PI : la position 4n tourne comme n
    reference = precompute_freqs_cis(DIM, 2048, BASE)
    assert torch.allclose(cos[::4], reference[0], atol=1e-6) and torch.allclose(sin[::4], reference[1], atol=1e-6)
    cos, sin = tables(seeds["ntk"], DIM, BASE, 8192)  # NTK : la base multipliée par 4^(d/(d−2))
    reference = precompute_freqs_cis(DIM, 8192, BASE * 4 ** (DIM / (DIM - 2)))
    assert torch.allclose(cos, reference[0], atol=2e-3) and torch.allclose(sin, reference[1], atol=2e-3)
    yarn = {"original_max_position_embeddings": 2048, "factor": 4, "beta_fast": 32, "beta_slow": 1, "attention_factor": 0.1 * math.log(4) + 1}
    reference = precompute_freqs_cis(DIM, 8192, BASE, rope_scaling=yarn)  # YaRN : le calcul de model/rope.py
    cos, sin = tables(seeds["yarn"], DIM, BASE, 8192)
    assert torch.allclose(cos, reference[0], atol=2e-3) and torch.allclose(sin, reference[1], atol=2e-3)
    factors = seeds["yarn"]["factors"]  # base 10⁶ : les paires 0 à 10 font plus de 32 tours en 2 048 positions, 27 à 63 moins d'un
    assert factors[:11] == [1.0] * 11 and factors[27:] == [4.0] * 37 and seeds["yarn"]["temperature"] == pytest.approx(1.1386, abs=1e-4)
    for g in seeds.values():
        assert g["factors"] == sorted(g["factors"]) and FACTORS[0] <= g["factors"][0] <= g["factors"][-1] <= FACTORS[1]


def test_temperature_et_facteurs():
    cos, sin = tables(genome([3.0] * 4, 1.2), 8, BASE, 64)
    slowed = tables(genome([3.0] * 4), 8, BASE, 64)
    original = tables(genome([1.0] * 4), 8, BASE, 64)
    assert torch.allclose(cos, 1.2 * slowed[0]) and torch.allclose(sin, 1.2 * slowed[1])  # cos et sin multipliés par la température
    assert torch.allclose(slowed[0][::3], original[0][:22], atol=1e-5)  # ralenties de 3 : la position 3n tourne comme n


def test_installer_dans_le_modele_et_lire_un_genome(tmp_path):
    model = tiny()
    x = torch.randint(3, 6400, (2, 40))
    seeds = schemes(8, BASE, 4, 16)
    with torch.no_grad():
        before = model(x).logits
        install(model, seeds["pi"])
        moved = model(x).logits
        install(model, seeds["identite"])
        back = model(x).logits
    assert torch.equal(before, back) and not torch.allclose(before, moved, atol=1e-4)
    scale, window = genes_rope.TARGET / genes_rope.WINDOW, genes_rope.WINDOW  # un nom de schéma : allongement ×4 de 2 048 positions
    assert load_genome("yarn", model) == schemes(8, BASE, scale, window)["yarn"] and scale == 4
    g = genome([1.0, 2.0, 3.0, 9.0], 1.1)
    (tmp_path / "g.json").write_text(json.dumps(g))
    assert load_genome(str(tmp_path / "g.json"), model) == g


def test_coordonnees_de_cma_es():
    """Aller-retour exact des schémas ; pour tout x, des facteurs ≥ 1, croissants et bornés, une température bornée ;
    pénalité nulle dans les bornes, carré de l'écart au-delà."""
    seeds = schemes(DIM, BASE, 4, 2048)
    for g in seeds.values():
        back = decode(encode(g))
        assert back["factors"] == pytest.approx(g["factors"], rel=1e-12) and back["temperature"] == pytest.approx(g["temperature"])
        assert penalty(encode(g)) == 0
    assert decode(encode(seeds["identite"])) == seeds["identite"]  # à l'identique : les tables d'origine
    rng = random.Random(0)
    for _ in range(200):
        x = [rng.gauss(0.0, 0.5) for _ in range(65)]
        g = decode(x)
        assert g["factors"] == sorted(g["factors"]) and FACTORS[0] <= g["factors"][0] and g["factors"][-1] <= FACTORS[1] + 1e-9
        assert TEMPERATURES[0] - 1e-12 <= g["temperature"] <= TEMPERATURES[1] + 1e-12
    x = [0.0] * 64 + [math.log(2.0)]  # température 2 : bornée à 1,5, pénalité (ln 2 − ln 1,5)²
    assert decode(x)["temperature"] == pytest.approx(1.5) and penalty(x) == pytest.approx(math.log(2 / 1.5) ** 2)
    x = [math.log(100.0)] + [0.0] * 63 + [0.0]  # facteurs 100 : bornés à 64
    assert decode(x)["factors"] == pytest.approx([64.0] * 64) and penalty(x) == pytest.approx(math.log(100 / 64) ** 2)


def test_cma_es_sur_des_fonctions_de_reference():
    """Réglages par défaut du tutoriel de Hansen : la sphère et une ellipsoïde tournée de conditionnement 10⁶ (n = 10)
    descendent sous 10⁻¹⁰ dans le budget habituel de CMA-ES (environ 2 000 et 6 000 évaluations) ; une graine, un
    même parcours."""
    import numpy as np

    def run(f, budget, seed=0):
        es, used = CMA([3.0] * 10, 1.0, seed=seed), 0
        while used < budget:
            xs = es.ask()
            fs = [f(x) for x in xs]
            es.tell(xs, fs)
            used += len(xs)
            if min(fs) < 1e-10:
                return used
        return None

    rotation = np.linalg.qr(np.random.default_rng(1).standard_normal((10, 10)))[0]
    weights = 10 ** (6 * np.arange(10) / 9)
    assert run(lambda x: float(np.sum(np.asarray(x) ** 2)), 3000) is not None
    assert run(lambda x: float(np.sum(weights * (rotation @ np.asarray(x)) ** 2)), 10000) is not None
    es = CMA([0.0] * 65, 0.1)
    assert es.lam == 16 and es.mu == 8  # 4 + ⌊3 ln 65⌋ génomes par génération, les 8 meilleurs font la moyenne
    first, again = CMA([0.0] * 5, 0.3, seed=4).ask(), CMA([0.0] * 5, 0.3, seed=4).ask()
    assert np.array_equal(first, again)


def test_mesures_mlflow_d_une_generation():
    row = {
        "generation": 1, "minutes": 3.0, "sigma": 0.08, "axis_ratio": 1.5, "short": {"far": 3.0, "tail": 2.0},
        "individuals": [{"genome": genome([1.0, 2.0]), "far": 2.9, "tail": 2.1}, {"genome": genome([2.0, 8.0], 1.2), "far": 2.5, "tail": 1.9}],
        "center": genome([2.0, 8.0], 1.2), "best": {"far": 2.4, "genome": genome([2.0, 8.0])},
    }  # fmt: skip
    m = metrics(row)
    assert (m["far_min"], m["far_mean"], m["far_max"], m["far_short"], m["gain_generation"]) == pytest.approx((2.5, 2.7, 2.9, 3.0, 0.5))
    assert (m["far_best_ever"], m["gain_best_ever"], m["sigma"], m["axis_ratio"], m["minutes"]) == pytest.approx((2.4, 0.6, 0.08, 1.5, 3.0))
    assert (m["temperature_center"], m["factor_center_geomean"]) == pytest.approx((1.2, 4.0))


def extracts(count, seed=0, length=48, tail=8):
    """Des extraits « lire loin » au hasard : `length` tokens, trois tokens notés parmi les `tail` derniers."""
    rng = random.Random(seed)
    return [
        {"ids": [rng.randrange(3, 6400) for _ in range(length)], "scored": sorted(rng.sample(range(length - tail, length), 3)), "repo_name": f"depot{i}", "path": "a.py", "file": "f.parquet", "row": i}
        for i in range(count)
    ]


def flat(marks):
    """Les pertes de read à plat (pytest.approx ne compare pas des listes de couples)."""
    return [v for pair in marks for v in pair]


def test_perte_sur_les_noms_lus_loin(monkeypatch):
    """Mêmes nombres qu'un calcul direct : [BOS] puis les tokens qui précèdent le dernier ; la position p prédit le token
    p + 1 ; la référence courte ne lit que les 16 dernières positions. Le découpage en lots ne change rien."""
    monkeypatch.setattr(genes_rope, "TAIL", 8)
    model, rows = tiny(), extracts(3)
    for length in (48, 16):
        got = read(model, 1, rows, length, 2, "cpu")
        assert flat(read(model, 1, rows, length, 1, "cpu")) == pytest.approx(flat(got), rel=1e-5)
        for r, (far, tail) in zip(rows, got):
            with torch.no_grad():
                logp = model(torch.tensor([[1] + r["ids"][48 - length : -1]])).logits[0].log_softmax(-1)
            nll = {j: -float(logp[j - (48 - length), r["ids"][j]]) for j in range(40, 48)}  # le token j, prédit par la position j − (48 − length)
            assert far == pytest.approx(statistics.fmean(nll[j] for j in r["scored"]), rel=1e-5)
            assert tail == pytest.approx(statistics.fmean(nll.values()), rel=1e-5)


def test_ecriture_par_lots_avec_un_genome(tok, monkeypatch):
    """Les tables d'un génome ne dépendent que de l'écart entre deux positions : l'écriture par lots, complétée à gauche
    (evolution.write), donne le texte écrit un énoncé à la fois."""
    from trainer.eval_humaneval import STOPS, complete

    model = tiny()
    install(model, genome([1.0, 2.0, 8.0, 30.0], 1.2))
    monkeypatch.setattr(evolution, "finished", lambda text: any(s in text for s in STOPS))  # même arrêt que complete()
    prompts = ["def f(x):", "def g(a, b):\n    return a", "import os\n\n\ndef h(path, mode='r'):\n    with open(path) as f:"]
    assert evolution.write(model, tok, prompts, 24, "cpu", 3) == [complete(model, tok, p, 24, "cpu") for p in prompts]


def test_fenetre_du_verifieur(tok):
    text = "def f(x):\n    return x + 1\n\n\ndef g(y):\n    return f(y) * 2\n"
    ids = tok(text, add_special_tokens=False).input_ids
    cut = last_tokens(tok, text, 5)
    assert tok(cut, add_special_tokens=False).input_ids == ids[-5:] and text.endswith(cut)
    assert last_tokens(tok, text, 0) == text and last_tokens(tok, text, len(ids)) == text


def test_une_serie_sur_processeur(tmp_path, monkeypatch):
    """Une série entière sur un modèle minuscule : extraits de 48 tokens (référence courte : 16 dernières positions, 8
    tokens de fin), 4 extraits de recherche fixes et 4 de validation pris dans 10, trois générations de 6 génomes, puis
    le choix parmi 3 candidats et la moyenne finale, puis la mesure finale sur 4 extraits tenus à part. Départ : les
    schémas notés sur la recherche, CMA-ES part du meilleur ; chaque génération note ses génomes sur les mêmes extraits ;
    le génome retenu est le meilleur des candidats sur la validation, écrit ; pertes finales égales à une lecture
    directe ; run MLflow."""
    from mlflow.tracking import MlflowClient

    monkeypatch.setattr(genes_rope, "TARGET", 48)
    monkeypatch.setattr(genes_rope, "WINDOW", 16)
    monkeypatch.setattr(genes_rope, "TAIL", 8)
    model = tiny()
    torch.save(model.state_dict(), tmp_path / "modele.pth")
    (tmp_path / "fiche.json").write_text(json.dumps({"tokenizer": os.path.join(ROOT, "model"), "config": {"hidden_size": 64, "num_hidden_layers": 2}}))
    selection, bench = extracts(10), extracts(4, seed=1)
    for name, rows in (("selection", selection), ("banc", bench)):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    uri = f"file:{tmp_path}/mlruns"
    monkeypatch.setenv("MINIMIND_MLFLOW_URI", uri)
    genes_rope.main([
        f"{tmp_path}/modele.pth@{tmp_path}/fiche.json", "--selection", str(tmp_path / "selection.jsonl"), "--bench", str(tmp_path / "banc.jsonl"),
        "--search", "4", "--validation", "4", "--candidates", "3", "--popsize", "6", "--batch", "2", "--generations", "3", "--out_dir", str(tmp_path),
        "--name", "essai", "--mlflow_experiment", "essai-rope",
    ])  # fmt: skip
    rows = [json.loads(line) for line in (tmp_path / "essai.jsonl").read_text().splitlines()]
    start, *gens, checked, end = rows
    seeds = schemes(8, BASE, 3.0, 16)  # allongement 48 / 16
    search = [selection[i] for i in start["start"]["search"]]
    assert len(search) == 4 and not set(start["start"]["search"]) & set(start["start"]["validation"])
    assert start["start"]["from"] == min(seeds, key=lambda k: start["start"]["schemes"][k]["far"])
    install(model, seeds["identite"])  # référence courte : l'expert tel quel, 16 dernières positions des extraits de recherche
    assert start["start"]["short"]["far"] == pytest.approx(statistics.fmean(m[0] for m in read(model, 1, search, 16, 2, "cpu")), rel=1e-5)
    assert [row["generation"] for row in gens] == [0, 1, 2]
    for row in gens:
        assert len(row["individuals"]) == 6 and row["short"] == start["start"]["short"]
        one = row["individuals"][0]  # chaque génome noté sur les mêmes extraits de recherche
        install(model, one["genome"])
        assert one["far"] == pytest.approx(statistics.fmean(m[0] for m in read(model, 1, search, 48, 2, "cpu")), rel=1e-5)
    every = [start["start"]["schemes"][k]["far"] for k in seeds] + [ind["far"] for row in gens for ind in row["individuals"]]
    assert gens[-1]["best"]["far"] == pytest.approx(min(every))
    candidates = checked["validation"]["candidates"]
    assert len(candidates) == 4 and candidates[-1]["center"] and candidates[-1]["genome"] == gens[-1]["center"]
    assert [c["search"] for c in candidates[:3]] == sorted(c["search"] for c in candidates[:3])
    chosen = min(range(4), key=lambda i: candidates[i]["validation"])
    best = candidates[chosen]["genome"]
    assert checked["validation"]["chosen"] == chosen and json.loads((tmp_path / "essai_meilleur.json").read_text()) == best == end["genome"]
    saved = json.loads((tmp_path / "essai_banc.json").read_text())
    assert list(saved["pertes"]) == ["court", "identite", "pi", "ntk", "yarn", "meilleur"] and end["generations"] == 3
    install(model, best)
    assert flat(read(model, 1, bench, 48, 2, "cpu")) == pytest.approx(flat(saved["pertes"]["meilleur"]), rel=1e-5)
    install(model, seeds["identite"])
    assert flat(read(model, 1, bench, 16, 2, "cpu")) == pytest.approx(flat(saved["pertes"]["court"]), rel=1e-5)
    client = MlflowClient(tracking_uri=uri)
    (run,) = client.search_runs([client.get_experiment_by_name("essai-rope").experiment_id])
    assert run.info.status == "FINISHED" and run.data.tags["methode"] == "CMA-ES" and run.data.params["popsize"] == "6"
    assert [h.step for h in client.get_metric_history(run.info.run_id, "far_best_ever")] == [0, 1, 2]
    assert run.data.metrics["validation_far_chosen"] == pytest.approx(candidates[chosen]["validation"])
    assert run.data.metrics["held_gain_meilleur"] == pytest.approx(end["final"]["court"]["far"] - end["final"]["meilleur"]["far"])
