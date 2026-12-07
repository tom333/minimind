"""Briques de trainer/genes_rope.py, sur processeur : tables d'un génome (l'identité redonne les tables d'origine à
l'identique ; PI, NTK et YaRN suivent leurs définitions, YaRN celle de model/rope.py ; température), installation dans
le modèle, génome lu d'un fichier ou d'un nom de schéma, génome réparé (bornes, ordre croissant), enfant (croisement
uniforme, mutation dans l'espace des logarithmes), population de départ, génération suivante, mesures MLflow d'une
génération, perte sur les noms lus loin (mêmes nombres qu'un calcul direct ; la référence courte ne lit que les
dernières positions) ; écriture par lots avec un génome ; fenêtre de verifier.py ; et une série entière sur un modèle
minuscule (MLflow sur un magasin local)."""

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
    FACTORS,
    child,
    first_population,
    genome,
    install,
    load_genome,
    metrics,
    next_generation,
    read,
    repaired,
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


def test_genome_repare_bornes_et_ordre():
    assert repaired([5.0, 0.5, 100.0, 2.0], 3.0) == {"factors": [1.0, 2.0, 5.0, 64.0], "temperature": 1.5}
    assert repaired([1.0], 0.1)["temperature"] == 0.7


def test_enfant_croisement_mutation():
    rng = random.Random(0)
    a, b = genome([1.0, 1.0, 2.0, 2.0], 0.8), genome([3.0, 3.0, 4.0, 4.0], 1.2)
    kids = [child(a, b, rng, 0.0) for _ in range(100)]
    for kid in kids:  # sans bruit : les gènes des parents, facteurs rangés
        assert kid["factors"] == sorted(kid["factors"]) and set(kid["factors"]) <= {1.0, 2.0, 3.0, 4.0}
        assert kid["temperature"] in (0.8, 1.2)
    assert {f for kid in kids for f in kid["factors"]} == {1.0, 2.0, 3.0, 4.0} and {kid["temperature"] for kid in kids} == {0.8, 1.2}
    flat = genome([4.0] * 64, 1.0)
    kids = [child(flat, flat, rng, 0.1) for _ in range(200)]
    noise = [math.log(f / 4.0) for kid in kids for f in kid["factors"]]  # mutation dans l'espace des logarithmes, σ = 0,1
    assert abs(statistics.pstdev(noise) - 0.1) < 0.005 and abs(statistics.fmean(noise)) < 0.005
    assert abs(statistics.pstdev(math.log(kid["temperature"]) for kid in kids) - 0.1) < 0.02


def test_population_de_depart():
    seeds = schemes(DIM, BASE, 4, 2048)
    genomes = first_population(12, seeds, random.Random(0), 0.1)
    assert len(genomes) == 12 and genomes[:4] == list(seeds.values())
    level = lambda g: statistics.fmean(math.log(f) for f in g["factors"])  # noqa: E731
    for i, g in enumerate(genomes[4:]):  # mutants de PI, NTK et YaRN tour à tour
        assert abs(level(g) - level(list(seeds.values())[1 + i % 3])) < 0.05 and g["factors"] == sorted(g["factors"])
    assert first_population(12, seeds, random.Random(0), 0.1) == genomes  # une graine, un départ


def test_generation_suivante():
    """Élitisme, parents du meilleur quart, croisement uniforme : le génome i a ses facteurs à 1 + i, sa température à
    0,7 + 0,05 i."""
    genomes = [genome([1.0 + i] * 4, 0.7 + 0.05 * i) for i in range(12)]
    fitness = [0.1, 0.9, 0.3, 0.8, 0.2, 0.7, 0.0, 0.6, 0.5, 0.4, 0.05, 0.15]  # meilleur quart : 1, 3, 5
    elites, kids = next_generation(genomes, fitness, random.Random(0), 2, 0.0)
    assert elites == [1, 3] and len(kids) == 10
    for kid in kids:
        parents = {round(f - 1) for f in kid["factors"]}
        assert parents <= {1, 3, 5} and len(parents) <= 2 and round((kid["temperature"] - 0.7) / 0.05) in {1, 3, 5}
    ties = {tuple(next_generation(genomes, [0.5] * 12, random.Random(s), 3, 0.1)[0]) for s in range(6)}
    assert len(ties) > 1  # à égalité, le sort choisit les élites


def test_mesures_mlflow_d_une_generation():
    row = {
        "generation": 1, "minutes": 3.0, "best": 1, "lot": [0, 1], "short": {"far": 3.0, "tail": 2.0},
        "individuals": [
            {"genome": genome([1.0, 2.0]), "fitness": 0.2, "judged": [0.2], "far": 2.9, "tail": 2.1},
            {"genome": genome([2.0, 8.0], 1.2), "fitness": 0.5, "judged": [0.4, 0.6], "far": 2.5, "tail": 1.9},
            {"genome": genome([4.0, 4.0], 0.9), "fitness": -0.1, "judged": [-0.1], "far": 3.1, "tail": 2.2},
        ],
    }  # fmt: skip
    m = metrics(row)
    assert (m["fitness_best"], m["judgments_best"], m["far_best"], m["tail_best"], m["gain_best_lot"]) == pytest.approx((0.5, 2, 2.5, 1.9, 0.5))
    assert (m["far_mean"], m["far_min"], m["far_max"], m["far_short"], m["gain_previous_best"]) == pytest.approx((8.5 / 3, 2.5, 3.1, 3.0, 0.1))
    assert (m["temperature_best"], m["factor_best_geomean"], m["minutes"]) == pytest.approx((1.2, 4.0, 3.0))
    genes = [[0.0, math.log(2), math.log(4)], [math.log(2), math.log(8), math.log(4)]]  # logarithme de chaque facteur, dans la population
    assert m["diversity"] == pytest.approx(statistics.fmean(statistics.pstdev(g) for g in genes))
    assert "gain_previous_best" not in metrics(row | {"generation": 0})  # première génération : pas de meilleur d'avant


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
    tokens de fin), population de 6, trois générations, puis la mesure finale sur 4 extraits tenus à part. Départ : les
    schémas ; gain d'un génome = perte de la référence courte − la sienne, sur le lot ; élites gardées avec leurs
    gains, le meilleur en tête ; meilleur génome écrit ; pertes finales de chaque condition, égales à une lecture
    directe ; run MLflow."""
    from mlflow.tracking import MlflowClient

    monkeypatch.setattr(genes_rope, "TARGET", 48)
    monkeypatch.setattr(genes_rope, "WINDOW", 16)
    monkeypatch.setattr(genes_rope, "TAIL", 8)
    model = tiny()
    torch.save(model.state_dict(), tmp_path / "modele.pth")
    (tmp_path / "fiche.json").write_text(json.dumps({"tokenizer": os.path.join(ROOT, "model"), "config": {"hidden_size": 64, "num_hidden_layers": 2}}))
    bench = extracts(4, seed=1)
    for name, rows in (("selection", extracts(10)), ("banc", bench)):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    uri = f"file:{tmp_path}/mlruns"
    monkeypatch.setenv("MINIMIND_MLFLOW_URI", uri)
    calls, real = [], genes_rope.proven_first  # le choix du meilleur passe par proven_first à chaque génération
    monkeypatch.setattr(genes_rope, "proven_first", lambda elites, judged: calls.append(len(elites)) or real(elites, judged))
    genes_rope.main([
        f"{tmp_path}/modele.pth@{tmp_path}/fiche.json", "--selection", str(tmp_path / "selection.jsonl"), "--bench", str(tmp_path / "banc.jsonl"),
        "--population", "6", "--elite", "2", "--judge", "3", "--batch", "2", "--generations", "3", "--out_dir", str(tmp_path), "--name", "essai",
        "--mlflow_experiment", "essai-rope",
    ])  # fmt: skip
    rows = [json.loads(line) for line in (tmp_path / "essai.jsonl").read_text().splitlines()]
    assert [row.get("generation") for row in rows] == [0, 1, 2, None] and calls == [2, 2, 2]
    first, second, third, end = rows
    seeds = schemes(8, BASE, 3.0, 16)  # allongement 48 / 16
    assert [ind["genome"] for ind in first["individuals"][:4]] == list(seeds.values())
    for row in (first, second, third):
        assert len(row["individuals"]) == 6 and len(set(row["lot"])) == 3
        for ind in row["individuals"]:  # gain sur ce lot : perte de la référence courte − la sienne
            assert ind["judged"][-1] == pytest.approx(row["short"]["far"] - ind["far"]) and ind["fitness"] == pytest.approx(statistics.fmean(ind["judged"]))
    for before, after in ((first, second), (second, third)):
        top = before["individuals"][before["best"]]
        assert after["individuals"][0]["genome"] == top["genome"] and after["individuals"][0]["judged"][:-1] == top["judged"]  # le meilleur en tête
        assert len(after["individuals"][1]["judged"]) >= 2 and all(len(ind["judged"]) == 1 for ind in after["individuals"][2:])  # élites, enfants
    best = third["individuals"][third["best"]]["genome"]
    assert json.loads((tmp_path / "essai_meilleur.json").read_text()) == best == end["genome"] and end["generations"] == 3
    saved = json.loads((tmp_path / "essai_banc.json").read_text())
    assert list(saved["pertes"]) == ["court", "identite", "pi", "ntk", "yarn", "meilleur"] and [e["row"] for e in saved["extraits"]] == [0, 1, 2, 3]
    install(model, best)
    assert flat(read(model, 1, bench, 48, 2, "cpu")) == pytest.approx(flat(saved["pertes"]["meilleur"]), rel=1e-5)
    install(model, seeds["identite"])
    assert flat(read(model, 1, bench, 16, 2, "cpu")) == pytest.approx(flat(saved["pertes"]["court"]), rel=1e-5)
    assert end["final"]["meilleur"]["far"] == pytest.approx(statistics.fmean(m[0] for m in saved["pertes"]["meilleur"]))
    client = MlflowClient(tracking_uri=uri)
    (run,) = client.search_runs([client.get_experiment_by_name("essai-rope").experiment_id])
    assert run.info.run_name == "essai" and run.info.status == "FINISHED" and run.data.params["population"] == "6"
    assert "essai_meilleur.json" in run.data.tags["fichiers"] and "essai_banc.json" in run.data.tags["fichiers"]
    assert [h.step for h in client.get_metric_history(run.info.run_id, "fitness_best")] == [0, 1, 2]
    assert [h.step for h in client.get_metric_history(run.info.run_id, "gain_previous_best")] == [1, 2]
    gain = end["final"]["court"]["far"] - end["final"]["meilleur"]["far"]
    assert run.data.metrics["held_gain_meilleur"] == pytest.approx(gain) and run.data.metrics["held_gain_court"] == 0
