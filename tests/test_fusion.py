"""Briques de trainer/fusion.py, sur processeur et sans conteneur : groupes de couches (un par bloc, un hors des blocs),
acquis lus dans une population d'evolution.py, enfant d'un génome écrit dans le modèle (génome nul : l'ancêtre ; une
lignée seule : cette lignée), population de départ, génération suivante (élitisme, parents du meilleur quart, croisement
uniforme, mutation gaussienne), mesures d'un jeu de poids et d'une génération, jugement des génomes par
evolution.judge_notes ; et une série entière sur un modèle minuscule (notes et banc de garde remplacés, MLflow sur un
magasin local) : partage des problèmes d'evolution.py, rien de vécu au jugement, forme des élites, garde au journal,
note finale, poids et population gardés."""

import json
import os
import random
import statistics
from itertools import chain

import pytest
import torch

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer import evolution, fusion, reecriture
from trainer.evolution import TASKS, judge_notes, load_problems, set_aside
from trainer.fusion import (
    compose,
    composed,
    first_population,
    load_deltas,
    merge_groups,
    metrics,
    next_generation,
    proven_first,
    summary,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def tiny(layers=2):
    torch.manual_seed(0)
    return MiniMindForCausalLM(
        MiniMindConfig(vocab_size=6400, hidden_size=64, num_hidden_layers=layers)
    ).eval()


def population_file(path, ancestor, moves, niches):
    """Une population au format d'evolution.py : poids des lignées (ancêtre + leur déplacement) en float32, niches."""
    individuals = [
        {"control": True, "niche": niche, "lr": 5e-6, "temperature": 0.8, "sigmas": [0.01], "alpha": 0.5, "weights": [a + d for a, d in zip(ancestor, move)],
         "score": 0.3, "tasks": {"ecrire": 0.3}, "flash": None, "cut": False, "right": 0.1, "learned": 3, "loss": None}
        for niche, move in zip(niches, moves)
    ]  # fmt: skip
    torch.save({"generation": 4, "individuals": individuals}, path)


def test_un_groupe_par_bloc_et_un_hors_des_blocs():
    model = tiny()  # deux blocs
    names, groups = [name for name, _ in model.named_parameters()], merge_groups(model)
    assert len(groups) == len(list(model.parameters()))
    assert all(
        g == int("layers.1." in name)
        for name, g in zip(names, groups)
        if "layers." in name
    )
    # plongements (partagés avec la sortie), normalisation finale
    assert {g for name, g in zip(names, groups) if "layers." not in name} == {2}
    assert len(set(merge_groups(tiny(18)))) == 19  # le 250M : 18 blocs, 19 groupes


def test_acquis_poids_de_la_lignee_moins_ancetre(tmp_path):
    ancestor = [p.detach().clone() for p in tiny().parameters()]
    moves = [[1e-3 * torch.randn_like(a) for a in ancestor] for _ in range(3)]
    population_file(
        tmp_path / "population.pt", ancestor, moves, ["ecrire", "corriger", "predire"]
    )
    deltas, names = load_deltas(str(tmp_path / "population.pt"), ancestor)
    assert names == ["0 ecrire", "1 corriger", "2 predire"] and len(deltas) == 3
    for got, want in zip(
        deltas, moves
    ):  # à l'arrondi bfloat16 près (2⁻⁸ de δ), plus celui des poids en float32
        assert all(
            d.dtype == torch.bfloat16
            and (
                (d.float() - w).abs() <= 2**-8 * w.abs() + 2**-23 * (a + w).abs()
            ).all()
            for d, w, a in zip(got, want, ancestor, strict=True)
        )
    chosen, names = load_deltas(
        str(tmp_path / "population.pt"), ancestor, [2, 0]
    )  # --acquis 2,0
    assert names == ["2 predire", "0 ecrire"] and all(
        torch.equal(a, b) for a, b in zip(chosen[0], deltas[2])
    )


def test_genome_nul_l_ancetre_lignee_seule_cette_lignee(tmp_path):
    """Génome nul : l'ancêtre à l'identique. Une lignée seule (1 pour son acquis, 0 pour les autres) : cette lignée, à
    l'arrondi de son acquis en bfloat16 près (2⁻⁸ de chaque δ au plus, plus celui de la somme en float32)."""
    model = tiny()
    params, groups = list(model.parameters()), merge_groups(model)
    ancestor = [p.detach().clone() for p in params]
    moves = [[1e-2 * torch.randn_like(a) for a in ancestor] for _ in range(2)]
    population_file(tmp_path / "population.pt", ancestor, moves, ["ecrire", "corriger"])
    deltas, _ = load_deltas(str(tmp_path / "population.pt"), ancestor)
    zero, first, second = first_population(5, 2, 3, 0.1, random.Random(0))[:3]
    compose(params, ancestor, deltas, zero, groups)
    assert all(torch.equal(p, a) for p, a in zip(params, ancestor))
    lineages = torch.load(tmp_path / "population.pt", weights_only=True)["individuals"]
    for genome, lineage in ((first, lineages[0]), (second, lineages[1])):
        compose(params, ancestor, deltas, genome, groups)
        for p, w, a in zip(params, lineage["weights"], ancestor, strict=True):
            assert ((p - w).abs() <= 2**-8 * (w - a).abs() + 2**-23 * w.abs()).all()
            assert not torch.equal(p, a)


def test_enfant_d_un_genome_par_groupe():
    model = tiny()
    params, groups = list(model.parameters()), merge_groups(model)  # trois groupes
    ancestor = [p.detach().clone() for p in params]
    deltas = [[torch.randn_like(a).bfloat16() for a in ancestor] for _ in range(2)]
    genome = [[1.0, 0.0, 0.5], [0.0, -2.0, 0.25]]
    compose(params, ancestor, deltas, genome, groups)
    for p, a, g, first, second in zip(
        params, ancestor, groups, *deltas
    ):  # chaque tableau, les coefficients de son groupe
        assert torch.allclose(
            p,
            a + genome[0][g] * first.float() + genome[1][g] * second.float(),
            atol=1e-6,
        )
    assert all(
        torch.equal(a, p) for a, p in zip(ancestor, tiny().parameters())
    )  # l'ancêtre n'a pas bougé


def test_population_de_depart():
    genomes = first_population(40, 4, 5, 0.1, random.Random(0))
    assert len(genomes) == 40 and all(
        len(genome) == 4 and all(len(row) == 5 for row in genome) for genome in genomes
    )
    assert genomes[0] == [[0.0] * 5] * 4  # l'ancêtre
    assert genomes[1:5] == [
        [[float(j == k)] * 5 for j in range(4)] for k in range(4)
    ]  # chaque lignée seule
    assert (
        genomes[5] == [[0.25] * 5] * 4 and genomes[6] == [[1.0] * 5] * 4
    )  # la moyenne, la somme
    drawn = [
        c for genome in genomes[7:] for row in genome for c in row
    ]  # 33 génomes, 660 gènes
    assert (
        abs(statistics.mean(drawn) - 0.25) < 0.01
        and abs(statistics.pstdev(drawn) - 0.1) < 0.01
    )  # autour de la moyenne
    assert (
        first_population(40, 4, 5, 0.1, random.Random(0)) == genomes
    )  # une graine, un départ


def test_generation_suivante():
    """Élitisme, parents du meilleur quart, croisement uniforme, mutation gaussienne. Chaque gène dit d'où il vient :
    génome i, acquis j, groupe g valent i + j / 100 + g / 10 000."""
    genomes = [
        [[i + j / 100 + g / 10000 for g in range(5)] for j in range(4)]
        for i in range(12)
    ]
    fitness = [
        0.1,
        0.9,
        0.3,
        0.8,
        0.2,
        0.7,
        0.0,
        0.6,
        0.5,
        0.4,
        0.05,
        0.15,
    ]  # meilleur quart : 1, 3, 5
    kept, kids = next_generation(genomes, fitness, random.Random(0), 2, 0.0)
    assert (
        kept == [1, 3] and len(kids) == 10
    )  # les deux mieux formés, dans l'ordre ; un enfant par autre place
    for kid in kids:
        assert all(
            c == genomes[int(c)][j][g]
            for j, row in enumerate(kid)
            for g, c in enumerate(row)
        )  # gène d'un parent, à sa place
        assert (
            len({int(c) for row in kid for c in row} - {1, 3, 5}) == 0
        )  # parents du meilleur quart
        assert len({int(c) for row in kid for c in row}) <= 2  # deux parents
    assert all(
        len({int(c) for row in kid for c in row}) == 2 for kid in kids
    )  # parents distincts, gène à gène les deux transmettent
    same = [
        genomes[1] if f >= 0.7 else g for g, f in zip(genomes, fitness)
    ]  # le meilleur quart : trois copies d'un génome
    _, kids = next_generation(same, fitness, random.Random(2), 1, 0.05)
    noise = [
        c - b
        for kid in kids
        for row, base in zip(kid, genomes[1])
        for c, b in zip(row, base)
    ]  # 11 × 20 gènes
    assert (
        all(noise)
        and abs(statistics.pstdev(noise) - 0.05) < 0.01
        and abs(statistics.mean(noise)) < 0.01
    )  # chaque gène muté, σ
    ties = {
        tuple(next_generation(genomes, [0.5] * 12, random.Random(s), 3, 0.1)[0])
        for s in range(6)
    }
    assert len(ties) > 1  # à égalité, le sort choisit les élites


def test_note_partielle_et_entierement_juste():
    problems = [
        {"task": "ecrire"},
        {"task": "ecrire"},
        {"task": "predire"},
        {},
    ]  # sans tâche : « ecrire »
    marks = summary(problems, [1.0, 0.5, 1.0, 0.25])
    assert (marks["score"], marks["right"]) == pytest.approx((0.6875, 0.5))
    assert marks["tasks"] == pytest.approx({"ecrire": 1.75 / 3, "predire": 1.0})
    assert marks["tasks_right"] == pytest.approx({"ecrire": 1 / 3, "predire": 1.0})


def test_jugement_des_genomes_un_a_un(monkeypatch):
    """Avec judge_notes d'evolution.py : chaque génome est composé dans le modèle juste avant d'écrire, puis vient
    l'ancêtre ; tout est noté en un passage, et le modèle garde l'ancêtre."""
    model = tiny()
    params, groups = list(model.parameters()), merge_groups(model)
    ancestor = [p.detach().clone() for p in params]
    deltas = [[torch.randn_like(a).bfloat16() for a in ancestor] for _ in range(2)]
    seen, graded = [], []

    def fake_write(
        model,
        tok,
        problems,
        max_new,
        device,
        batch,
        dtype=torch.float32,
        temperature=0.0,
    ):
        seen.append([p.detach().clone() for p in model.parameters()])
        return [str(len(seen))] * len(problems)

    monkeypatch.setattr(evolution, "write_problems", fake_write)
    monkeypatch.setattr(
        evolution,
        "grade",
        lambda problems, texts: graded.append(texts) or [int(t) / 10 for t in texts],
    )
    genomes = [[[1.0] * 3, [0.0] * 3], [[0.0, 0.5, 1.0], [1.0, 0.0, -1.0]]]
    problems = [{"prompt": "def f():"}, {"prompt": "def g():"}]
    notes = judge_notes(
        model,
        None,
        chain(composed(params, ancestor, deltas, groups, genomes), [ancestor]),
        problems,
        8,
        "cpu",
        4,
    )
    assert (
        notes == [[0.1, 0.1], [0.2, 0.2], [0.3, 0.3]] and len(graded) == 1
    )  # chaque génome puis l'ancêtre, d'un coup
    assert all(torch.equal(w, a) for w, a in zip(seen[2], ancestor)) and all(
        torch.equal(p, a) for p, a in zip(params, ancestor)
    )
    for weights, genome in zip(seen, genomes):
        compose(params, ancestor, deltas, genome, groups)
        assert all(
            torch.equal(w, p) for w, p in zip(weights, params)
        )  # chacun a écrit avec ses propres poids


def ligne_de_journal(generation=1):
    """Une ligne du journal : trois génomes (deux acquis, deux groupes), le deuxième le mieux formé ; garde."""

    def marks(score, right, genome, judged):
        return {"genome": genome, "fitness": sum(judged) / len(judged), "judged": judged, "score": score, "right": right,
                "tasks": {"ecrire": score, "predire": 0.5}, "tasks_right": {"ecrire": right, "predire": 0.5}}  # fmt: skip

    return {
        "generation": generation, "minutes": 12.5, "best": 1,
        "ancestor": {"score": 0.25, "right": 0.1, "tasks": {"ecrire": 0.2}, "tasks_right": {"ecrire": 0.05}},
        "individuals": [marks(0.3, 0.2, [[0.0, 1.0], [1.0, 1.0]], [0.1, 0.2]), marks(0.4, 0.3, [[1.0, 0.0], [0.5, 1.0]], [0.4, 0.3, 0.35]),
                        marks(0.2, 0.1, [[0.5, 0.5], [0.0, 1.0]], [0.1])],
        "guard": {"ancestor": 0.107, "best": 0.09},
    }  # fmt: skip


def test_le_meilleur_est_juge_sur_deux_lots_au_moins():
    judged = [[0.1], [0.05, 0.07], [0.2], [0.0, 0.01, 0.02]]
    # la mieux formée des élites jugées deux fois passe en tête, les autres gardent leur ordre
    assert proven_first([2, 1, 3, 0], judged) == [1, 2, 3, 0]
    assert proven_first([2, 0], judged) == [2, 0]  # aucune élite jugée deux fois : l'ordre ne change pas


def test_mesures_mlflow_d_une_generation():
    m = metrics(ligne_de_journal(), "right")
    assert (
        m["fitness_best"],
        m["judgments_best"],
        m["lot_best"],
        m["lot_mean"],
        m["lot_min"],
    ) == pytest.approx((35, 3, 30, 20, 10))
    assert (
        m["lot_ancestor"],
        m["gap_best_ancestor"],
        m["lot_previous_best"],
        m["gap_previous_best_ancestor"],
    ) == pytest.approx((10, 20, 20, 10))
    assert (
        m["best_score"],
        m["best_right"],
        m["best_score_ecrire"],
        m["best_right_predire"],
        m["ancestor_right_ecrire"],
    ) == pytest.approx((40, 30, 40, 50, 5))
    assert (
        m["coef_best_k0"],
        m["coef_best_k1"],
        m["guard_ancestor"],
        m["guard_best"],
        m["minutes"],
    ) == pytest.approx((0.5, 0.75, 10.7, 9, 12.5))
    genes = [
        [0.0, 1.0, 0.5],
        [1.0, 0.0, 0.5],
        [1.0, 0.5, 0.0],
        [1.0, 1.0, 1.0],
    ]  # gène par gène, dans la population
    assert m["diversity"] == pytest.approx(sum(statistics.pstdev(g) for g in genes) / 4)
    assert metrics(ligne_de_journal(), "score")["lot_best"] == pytest.approx(40)
    assert "lot_previous_best" not in metrics(
        ligne_de_journal(0), "right"
    )  # première génération : pas de meilleur d'avant


def test_une_serie_sur_processeur(tmp_path, monkeypatch):
    """Une série entière sur un modèle minuscule : quatre acquis, une population de 8, trois générations. Le bac à sable
    est remplacé (note selon la longueur du texte écrit), le banc de garde aussi (l'ancêtre réussit tout, le meilleur
    rien : au journal, la série continue). Partage d'evolution.py : jugement dans la réserve, rien de vécu par les
    lignées, note finale sur les problèmes tenus à part ; élites gardées, leur forme est la moyenne de leurs notes ;
    poids du meilleur en float32, ceux de son génome ; population gardée ; run MLflow."""
    from mlflow.tracking import MlflowClient

    model = tiny()
    ancestor = [p.detach().clone() for p in model.parameters()]
    torch.save(model.state_dict(), tmp_path / "ancetre.pth")
    (tmp_path / "fiche.json").write_text(
        json.dumps(
            {
                "tokenizer": os.path.join(ROOT, "model"),
                "config": {"hidden_size": 64, "num_hidden_layers": 2},
            }
        )
    )
    torch.manual_seed(1)
    population_file(
        tmp_path / "population.pt",
        ancestor,
        [[0.05 * torch.randn_like(a) for a in ancestor] for _ in range(4)],
        list(TASKS),
    )
    tasks = []
    for i in range(16):
        body = f"\n    return {i}\n"
        tasks += [{"task": task, "name": f"f{i}", "head": f"def f{i}():", "body": body, "prompt": f'def f{i}():\n    """{task}"""\n',
                   "tests": [[f"f{i}()", str(i)]], "solution": body} for task in TASKS]  # fmt: skip
    (tmp_path / "taches.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
    judged, benches = [], []

    def fake_grade(problems, texts):
        judged.append({(p["name"], p["body"]) for p in problems})
        return [len(t) % 3 / 2 for t in texts]  # 0, 0,5 ou 1 selon le texte

    monkeypatch.setattr(evolution, "grade", fake_grade)
    monkeypatch.setattr(
        evolution,
        "run_programs",
        lambda programs: (
            benches.append(len(programs)) or [len(benches) == 1] * len(programs)
        ),
    )
    monkeypatch.setattr(
        reecriture,
        "practice",
        lambda half: [
            {"prompt": f"def g{i}():\n", "head": "", "test": f"assert g{i}() == {i}"}
            for i in range(3)
        ],
    )
    monkeypatch.setattr(
        evolution, "CONTAINERS", evolution.CONTAINERS
    )  # main le règle : rendu après le test
    calls, real = [], fusion.proven_first  # le choix du meilleur passe par proven_first à chaque génération
    monkeypatch.setattr(fusion, "proven_first", lambda kept, judged: calls.append(len(kept)) or real(kept, judged))
    uri = f"file:{tmp_path}/mlruns"
    monkeypatch.setenv("MINIMIND_MLFLOW_URI", uri)
    fusion.main([
        f"{tmp_path}/ancetre.pth@{tmp_path}/fiche.json", str(tmp_path / "population.pt"), "--problems", str(tmp_path / "taches.jsonl"),
        "--held", "8", "--reserve", "16", "--judge", "6", "--population", "8", "--elite", "2", "--generations", "3",
        "--guard_every", "1", "--max_new", "8", "--batch", "4", "--out_dir", str(tmp_path), "--name", "essai", "--mlflow_experiment", "essai-fusion",
    ])  # fmt: skip
    rows = [
        json.loads(line) for line in (tmp_path / "essai.jsonl").read_text().splitlines()
    ]
    assert [row.get("generation") for row in rows] == [0, 1, 2, None] and benches == [
        3,
        3,
        3,
        3,
    ]  # garde : départ, puis chaque génération
    # le partage d'evolution.py main, mêmes arguments : les lignées ont vécu `pool`
    held, rest = set_aside(load_problems(str(tmp_path / "taches.jsonl"), None, 0), 8)
    reserve, pool = set_aside(rest, 16)
    lived = {p["name"] for p in pool} | {p["body"] for p in pool}
    assert len(judged) == 4 and all(
        lot <= {(p["name"], p["body"]) for p in reserve} for lot in judged[:3]
    )
    assert not any(
        name in lived or body in lived for lot in judged[:3] for name, body in lot
    )  # rien de vécu au jugement
    assert judged[3] == {
        (p["name"], p["body"]) for p in held
    }  # les problèmes tenus à part : note finale seulement
    first, second, third, end = rows
    assert calls == [2, 2, 2]
    assert [ind["genome"] for ind in first["individuals"][:7]] == first_population(
        7, 4, 3, 0.1, random.Random(0)
    )  # ancêtre, lignées seules, moyenne, somme
    assert all(
        len(row["individuals"]) == 8 and row["guard"] == {"ancestor": 1.0, "best": 0.0}
        for row in (first, second, third)
    )
    for before, after in ((first, second), (second, third)):
        top = before["individuals"][before["best"]]
        assert (
            after["individuals"][0]["genome"] == top["genome"]
        )  # le meilleur passe en tête, avec les élites
        olds = [
            next(o for o in before["individuals"] if o["genome"] == ind["genome"])
            for ind in after["individuals"][:2]
        ]
        assert sorted((o["fitness"] for o in olds), reverse=True) == sorted(
            (o["fitness"] for o in before["individuals"]), reverse=True
        )[:2]  # élites
        proven = [o for o in olds if len(o["judged"]) >= 2]
        if proven:  # le meilleur : la mieux formée des élites jugées sur deux lots au moins
            assert top in proven and top["fitness"] == max(o["fitness"] for o in proven)
        else:
            assert top["fitness"] == max(o["fitness"] for o in olds)
        for k, ind in enumerate(after["individuals"]):
            # élites : leurs écarts à l'ancêtre d'avant, plus celui de ce lot ; enfants : celui-ci
            gap = ind["right"] - after["ancestor"]["right"]
            assert ind["judged"] == (olds[k]["judged"] if k < 2 else []) + [gap]
            assert ind["fitness"] == pytest.approx(statistics.mean(ind["judged"]))
    assert (
        len(third["individuals"][0]["judged"]) >= 2
    )  # une élite : rejugée, sa forme est la moyenne de ses notes
    assert list(end["final"]) == [
        "best",
        "lineage0",
        "lineage1",
        "lineage2",
        "lineage3",
        "mean",
        "ancestor",
    ]
    assert (
        end["genome"] == third["individuals"][third["best"]]["genome"]
        and end["generations"] == 3
    )
    assert end["acquis"] == ["0 ecrire", "1 completer", "2 corriger", "3 predire"]
    saved, params = (
        torch.load(tmp_path / "essai_meilleur_64.pth"),
        list(model.parameters()),
    )
    compose(
        params,
        ancestor,
        load_deltas(str(tmp_path / "population.pt"), ancestor)[0],
        end["genome"],
        merge_groups(model),
    )
    assert all(
        saved[name].dtype == torch.float32 and torch.equal(saved[name], p)
        for (name, _), p in zip(model.named_parameters(), params)
    )
    kept = torch.load(tmp_path / "essai_population.pt", weights_only=True)
    assert (
        kept["individuals"] == third["individuals"]
        and kept["best"] == third["best"]
        and kept["acquis"] == end["acquis"]
    )
    client = MlflowClient(tracking_uri=uri)
    (run,) = client.search_runs(
        [client.get_experiment_by_name("essai-fusion").experiment_id]
    )
    assert (
        run.info.run_name == "essai"
        and run.info.status == "FINISHED"
        and run.data.params["fitness"] == "full"
    )
    assert (
        run.data.tags["niches"] == "0 ecrire ; 1 completer ; 2 corriger ; 3 predire"
        and "essai_population.pt" in run.data.tags["fichiers"]
    )
    assert [
        h.step for h in client.get_metric_history(run.info.run_id, "fitness_best")
    ] == [0, 1, 2]
    assert [
        h.step for h in client.get_metric_history(run.info.run_id, "lot_previous_best")
    ] == [1, 2] and run.data.metrics["guard_best"] == 0
    assert (
        run.data.metrics["held_best_right"]
        == pytest.approx(100 * end["final"]["best"]["right"])
        and "held_lineage3_score_predire" in run.data.metrics
    )
