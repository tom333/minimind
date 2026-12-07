"""Briques de trainer/fusion_bogues.py, sur processeur : bogue retrouvé dans le fichier de l'énoncé (tâches bâties comme
corpus/bogues.py, marches 1 et 2), jetons de décision, lecture forcée (mêmes nombres qu'un calcul direct, tables RoPE
d'un génome pour les seuls énoncés longs, tables d'origine rendues), résumé, face-à-face et fidélité ; toutes les tâches
de la niche si elle est là ; et un diagnostic entier sur un modèle minuscule (MLflow sur un magasin local)."""

import json
import os
import random
import statistics

import pytest
import torch

from corpus.modules import pick
from corpus.taches import changes, inject
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from tests.test_fusion import population_file
from tests.test_modules import MODULE
from trainer import fusion_bogues
from trainer.fusion import compose, first_population, load_deltas, merge_groups
from trainer.fusion_bogues import (
    complementarity,
    seen_by_niches,
    buggy_answer,
    decisions,
    halves,
    read,
    sign_test,
    summary,
    versus,
)
from trainer.genes_rope import genome, install

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NICHE = os.path.join(ROOT, "dataset", "code", "voir", "taches_bogues.jsonl")


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        os.path.join(ROOT, "model")
    )  # tokenizer d'origine de MiniMind, suivi par git


def tiny():
    torch.manual_seed(0)
    return MiniMindForCausalLM(
        MiniMindConfig(vocab_size=6400, hidden_size=64, num_hidden_layers=2)
    ).eval()


def task(rung, site):
    """Une tâche « bogues » bâtie comme corpus/bogues.py : le bogue `site` (rang dans corpus.taches.changes) injecté dans
    shout, le fichier entier, un rapport d'échec, « # Fixed version », puis la tête (marche 1) ou « def » (marche 2).
    Rend la tâche, la fonction choisie par corpus.modules.pick et le fichier bogué."""
    f = pick(
        MODULE.replace("return word.upper()", "return word.upper() * (len(word) > 0)")
    )
    body = f["solution"].rstrip("\n").split("\n")
    text = f["text"].replace(
        f["original"],
        f["head"] + "\n" + "\n".join(inject(body, changes(body)[site])),
        1,
    )
    prompt = (
        f"# File: m.py\n{text}\n\n# shout('') returns '' instead of ''\n\n# Fixed version\n"
        + (f["head"] if rung == 1 else "def")
    )
    solution = "\n" + f["solution"] if rung == 1 else f["original"][len("def") :] + "\n"
    return (
        {
            "task": f"bogue{rung}",
            "name": f["name"],
            "prompt": prompt,
            "solution": solution,
            "rung": rung,
        },
        f,
        text,
    )


def test_le_bogue_est_retrouve_dans_le_fichier(tok):
    """La réponse avec le bogue, écrite à la suite de l'énoncé, redonne la fonction telle qu'elle est dans le fichier ;
    seuls les caractères du bogue changent. Format du banc (canonical_solution) compris."""
    for rung in (1, 2):
        for site in range(3):  # > → >=, 0 → 1, 0 → -1
            t, f, text = task(rung, site)
            bug = buggy_answer(t["prompt"], t["solution"])
            tail = f["head"] if rung == 1 else "def"
            assert bug != t["solution"] and (tail + bug).rstrip("\n") in text
            assert (tail + t["solution"]).rstrip("\n") == f["original"]
    t, _, _ = task(2, 0)
    bench = {"prompt": t["prompt"], "canonical_solution": t["solution"], "rung": 2}
    assert decisions(bench, tok) == decisions(t, tok)


def test_bogue_introuvable():
    t, f, _ = task(1, 0)
    assert (
        buggy_answer(
            "# File: m.py\nx = 1\n\n# Fixed version\n" + f["head"], t["solution"]
        )
        is None
    )  # fonction absente du fichier
    twice = t["prompt"].replace(
        "word = text.strip()", "word = text.lstrip()", 1
    )  # une deuxième ligne diffère
    assert buggy_answer(twice, t["solution"]) is None
    same = t["prompt"].replace(
        "len(word) >= 0", "len(word) > 0", 1
    )  # le fichier n'a plus de bogue
    assert buggy_answer(same, t["solution"]) is None


def test_jetons_de_decision(tok):
    """« > 0 » écrit au lieu du « >= 0 » du fichier : la réponse et la réponse boguée se suivent jeton à jeton jusqu'à
    « > », puis la juste écrit « 0 » et la boguée « = » ; la correction tient en ce jeton. En marche 2, le nom de la
    fonction ouvre la réponse."""
    t, _, _ = task(1, 0)
    it = decisions(t, tok)
    assert (
        it["prompt"]
        == [tok.bos_token_id] + tok(t["prompt"], add_special_tokens=False).input_ids
    )
    assert it["answer"] == tok(t["solution"], add_special_tokens=False).input_ids
    assert tok.decode(it["answer"][: it["first"]]).endswith("(len(word) >")
    assert (
        tok.decode(it["answer"][it["first"] : it["stop"]]) == " 0"
        and tok.decode([it["bug"]]) == "="
    )
    assert it["name"] == 0 and it["rung"] == 1 and not it["long"]
    t, _, _ = task(2, 1)  # 0 → 1
    it = decisions(t, tok)
    assert (
        tok.decode(it["answer"][: it["name"]]) == " shout"
        and tok.decode(it["answer"][it["first"] : it["stop"]]) == " 0"
    )
    assert tok.decode([it["bug"]]) == " 1" and it["first"] > it["name"]


def direct(model, it):
    """La lecture d'une tâche calculée directement : tout le texte en une passe, la position p prédit le jeton p + 1."""
    with torch.no_grad():
        logp = (
            model(torch.tensor([it["prompt"] + it["answer"]]))
            .logits[0, :-1]
            .log_softmax(-1)[len(it["prompt"]) - 1 :]
        )
    y, f, s, n = it["answer"], it["first"], it["stop"], it["name"]
    nll = [-float(logp[j, y[j]]) for j in range(len(y))]
    best = [int(logp[j].argmax()) == y[j] for j in range(len(y))]
    return {
        "margin": float(logp[f, y[f]] - logp[f, it["bug"]]),
        "fix": sum(nll[f:s]),
        "fix_right": all(best[f:s]),
        "name": sum(nll[:n]) if n else None,
        "name_right": all(best[:n]) if n else None,
        "answer": statistics.fmean(nll),
    }


def same(got, want):
    for key, value in want.items():
        assert got[key] == (
            pytest.approx(value, rel=1e-5, abs=1e-6)
            if isinstance(value, float)
            else value
        ), key


def test_lecture_forcee(tok):
    """Mêmes nombres qu'un calcul direct ; avec un génome de RoPE, les énoncés longs sont lus avec ses tables, les
    autres avec celles d'origine, et le modèle garde ensuite les tables d'origine."""
    model = tiny()
    items = [decisions(task(1, 0)[0], tok), decisions(task(2, 2)[0], tok)]
    original = model.model.freqs_cos.clone()
    for got, it in zip(read(model, items, "cpu"), items):
        same(got, direct(model, it))
    items[1] = items[1] | {"long": True}
    rope = genome([1.0, 2.0, 8.0, 30.0], 1.2)
    got = read(model, items, "cpu", rope=rope)
    assert torch.equal(model.model.freqs_cos, original)
    same(got[0], direct(model, items[0]))
    install(model, rope)
    same(got[1], direct(model, items[1]))
    assert got[1]["margin"] != pytest.approx(
        read(model, items, "cpu")[1]["margin"]
    )  # les tables ont compté


def reading(margin, fix_right, name_right=None):
    return {
        "margin": margin,
        "fix": 1.0,
        "fix_right": fix_right,
        "name": None if name_right is None else 0.5,
        "name_right": name_right,
        "answer": 0.2,
    }


def test_resume_face_a_face_et_fidelite():
    base = [
        reading(-1.0, False),
        reading(0.5, True),
        reading(2.0, True, False),
        reading(1.0, True, True),
    ]
    other = [
        reading(1.0, True),
        reading(0.5, True),
        reading(3.0, True, True),
        reading(-1.0, False, True),
    ]
    marks = summary(base)  # marche 2 : un nom faux, la tâche n'est pas juste
    assert (
        marks["tasks"],
        marks["margin"],
        marks["prefers_fix"],
        marks["right"],
        marks["name_right"],
    ) == (4, 0.625, 0.75, 0.5, 0.5)
    assert "name_right" not in summary(base[:2])
    duel = versus(other, base)
    assert (duel["won"], duel["lost"], duel["p"], duel["margin_gap"]) == (
        2,
        1,
        1.0,
        0.25,
    )
    assert duel["margin_gap_se"] == pytest.approx(
        statistics.stdev([2.0, 0.0, 1.0, -2.0]) / 2
    )
    assert sign_test(0, 6) == pytest.approx(2 / 64) and sign_test(0, 0) == 1.0
    models = {f"m{k}": [reading(float(k), k > 0) for _ in range(10)] for k in range(3)}
    assert halves(models, 0) == {
        "margin": pytest.approx(1.0),
        "right": pytest.approx(1.0),
    }  # même classement sur les deux moitiés
    assert halves({k: [reading(0.0, True)] * 10 for k in "ab"}, 0) == {
        "margin": 0.0,
        "right": 0.0,
    }  # rien ne les départage



def test_lecture_par_fenetre(tok):
    """--window : des énoncés longs, [BOS] puis leurs derniers tokens seulement ; les courts, et tout énoncé avec un
    génome de RoPE, restent entiers."""
    model = tiny()
    it = decisions(task(1, 0)[0], tok)
    cut = it | {"prompt": it["prompt"][:1] + it["prompt"][1:][-40:]}
    assert len(it["prompt"]) > 41
    same(read(model, [it | {"long": True}], "cpu", window=40)[0], direct(model, cut))
    same(read(model, [it], "cpu", window=40)[0], direct(model, it))  # court : entier
    rope = genome([1.0] * 4, 1.0)  # identité : mêmes tables que l'origine, mais l'énoncé reste entier
    same(read(model, [it | {"long": True}], "cpu", rope=rope, window=40)[0], direct(model, it))


def test_taches_vues_par_les_niches(tmp_path):
    """Écartées : même corps (3 lignes au moins, blancs de fin de ligne non comptés) qu'une fonction des niches."""
    path = tmp_path / "fonctions.jsonl"
    rows = [{"body": ["    a = 1", "    b = 2", "    return a + b"]}, {"body": ["    return 0", "    x"]}]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    tasks = [
        {"body": "\n    a = 1  \n    b = 2\n    return a + b\n"},
        {"body": "\n    a = 1\n    b = 3\n    return a + b\n"},
        {"body": "\n    return 0\n    x\n"},  # moins de 3 lignes dans les niches : pas compté
        {"canonical_solution": "\n    a = 1\n    b = 2\n    return a + b\n"},  # banc : pas de champ body
    ]
    assert seen_by_niches(tasks, path) == {0}


def test_complementarite():
    """Part des tâches où le départ se trompe et qu'un autre modèle réussit ; la somme des acquis n'est pas comptée."""
    T, F = reading(1.0, True), reading(-1.0, False)
    readings = {
        "fusion": [T, F, F, F, T, F, F, F, F, F],
        "ancetre": [F, T, F, F, F, F, F, F, F, F],
        "lignee2": [T, F, T, F, F, F, F, F, F, F],
        "somme": [F, F, F, T, F, F, F, F, F, F],
    }
    c = complementarity(readings, "fusion")
    assert (c["start_right"], c["others_only"], c["share"], c["go"]) == (2, 2, 0.2, True)
    assert c["by_model"] == {"ancetre": 1, "lignee2": 1}
    c = complementarity(readings, "ancetre")
    assert (c["others_only"], c["by_model"]) == (3, {"fusion": 2, "lignee2": 2})
    readings = {k: [r] * 1 + [F] * 99 for k, r in (("fusion", F), ("lignee2", T))}
    c = complementarity(readings, "fusion")
    assert (c["share"], c["go"]) == (0.01, False)

@pytest.mark.skipif(
    not os.path.exists(NICHE),
    reason="tâches de la niche absentes (dataset/ n'est pas suivi par git)",
)
def test_toutes_les_taches_de_la_niche():
    """Chaque tâche de la niche a son bogue retrouvé, une correction d'au moins un jeton, et en marche 2 le nom de la
    fonction pour premiers jetons de décision."""
    from transformers import AutoTokenizer

    code = AutoTokenizer.from_pretrained(
        os.path.join(ROOT, "dataset", "code", "tokenizer_fr65_16k_code")
    )
    with open(NICHE, encoding="utf-8") as f:
        tasks = [json.loads(line) for line in f]
    for t in tasks:
        it = decisions(t, code)
        assert it is not None and it["stop"] > it["first"] >= it["name"]
        assert it["long"] == (t["tokens"] > fusion_bogues.SHORT)
        if t["rung"] == 2:
            assert code.decode(it["answer"][: it["name"]]).strip() == t["name"]


def test_un_diagnostic_sur_processeur(tmp_path, tok, monkeypatch):
    """Un diagnostic entier sur un modèle minuscule : deux acquis, le génome d'une fusion, trois tâches dont une sans
    bogue retrouvable (écartée), un énoncé long lu avec les tables d'un génome de RoPE. Chaque modèle (génomes de départ
    de fusion.py, puis la fusion) est lu comme read le fait sur ses poids composés ; résumé, face-à-face, run MLflow."""
    from mlflow.tracking import MlflowClient

    model = tiny()
    torch.save(model.state_dict(), tmp_path / "modele.pth")
    (tmp_path / "fiche.json").write_text(
        json.dumps(
            {
                "tokenizer": os.path.join(ROOT, "model"),
                "config": {"hidden_size": 64, "num_hidden_layers": 2},
            }
        )
    )
    params, groups = list(model.parameters()), merge_groups(model)
    ancestor = [p.detach().clone() for p in params]
    population_file(
        tmp_path / "population.pt",
        ancestor,
        [[2e-2 * torch.randn_like(a) for a in ancestor] for _ in range(2)],
        ["corriger", "predire"],
    )
    names, fused = ["0 corriger", "1 predire"], [[0.5, -0.25, 1.0], [0.1, 0.2, 0.3]]
    (tmp_path / "fusion.jsonl").write_text(
        json.dumps({"generation": 0})
        + "\n"
        + json.dumps({"final": {}, "genome": fused, "generations": 1, "acquis": names})
        + "\n"
    )
    lost = {
        "prompt": "# File: m.py\nx = 1\n\n# Fixed version\ndef",
        "solution": " f():\n    return 1\n",
        "rung": 2,
    }
    tasks = [task(1, 0)[0], lost, task(2, 1)[0]]
    (tmp_path / "taches.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
    rope = genome([1.0, 2.0, 8.0, 30.0], 1.2)
    (tmp_path / "rope.json").write_text(json.dumps(rope))
    lengths = [
        len(tok(t["prompt"], add_special_tokens=False).input_ids)
        for t in (tasks[0], tasks[2])
    ]
    monkeypatch.setattr(
        fusion_bogues, "SHORT", min(lengths)
    )  # l'énoncé le plus long des deux passe aux tables du génome
    uri = f"file:{tmp_path}/mlruns"
    monkeypatch.setenv("MINIMIND_MLFLOW_URI", uri)
    fusion_bogues.main([
        f"{tmp_path}/modele.pth@{tmp_path}/fiche.json", str(tmp_path / "population.pt"), "--fusion", str(tmp_path / "fusion.jsonl"),
        "--tasks", str(tmp_path / "taches.jsonl"), "--rope", str(tmp_path / "rope.json"), "--out_dir", str(tmp_path), "--name", "essai",
        "--mlflow_experiment", "essai-bogues",
    ])  # fmt: skip
    out = json.loads((tmp_path / "essai.json").read_text())
    assert (
        out["skipped"] == [1]
        and [it["row"] for it in out["items"]] == [0, 2]
        and out["acquis"] == names
    )
    assert (
        list(out["genomes"])
        == ["ancetre", "lignee0", "lignee1", "moyenne", "somme", "fusion"]
        and out["genomes"]["fusion"] == fused
    )
    assert (
        out["genomes"]["moyenne"] == first_population(5, 2, 3, 0.0, random.Random(0))[3]
    )
    items = [decisions(tasks[0], tok), decisions(tasks[2], tok)]
    assert [it["long"] for it in items] == [True, False] and [
        it["long"] for it in out["items"]
    ] == [True, False]  # marche 1 : l'énoncé finit par la tête, il est le plus long
    deltas, _ = load_deltas(str(tmp_path / "population.pt"), ancestor)
    for label, g in out["genomes"].items():
        compose(params, ancestor, deltas, g, groups)
        for got, want in zip(
            out["readings"][label], read(model, items, "cpu", rope=rope)
        ):
            same(got, want)
    assert out["summary"]["fusion"]["all"] == pytest.approx(
        summary(out["readings"]["fusion"])
    )
    assert (
        set(out["summary"]["fusion"]) == {"all", "rung1", "rung2", "short", "long"}
        and "ancetre" not in out["versus"]
    )
    client = MlflowClient(tracking_uri=uri)
    (run,) = client.search_runs(
        [client.get_experiment_by_name("essai-bogues").experiment_id]
    )
    assert run.info.status == "FINISHED" and run.data.params["rope"] == str(
        tmp_path / "rope.json"
    )
    assert run.data.metrics["fusion_all_margin"] == pytest.approx(
        out["summary"]["fusion"]["all"]["margin"]
    )
    assert (
        run.data.metrics["tasks_read"] == 2
        and "lignee0_vs_ancetre_won" in run.data.metrics
        and "fidelity_margin" in run.data.metrics
    )
