"""Briques de trainer/ciblage.py, sur processeur et sans conteneur : activité de l'entrée de chaque couche linéaire aux
positions qui écrivent la suite (ce qui est lu ne compte pas, crochets retirés, plongements notés par l'entrée de la
sortie), masques à compte exact (taille, ciblé, hasard), variantes écrites dans le modèle (taux 0 : l'ancêtre ; taux 1 :
la lignée ; masques emboîtés), lecture forcée (loss de la suite seule) ; et une série entière sur un modèle minuscule
(notes remplacées, MLflow sur un magasin local) : activité de l'ancêtre sur des problèmes vécus de la niche, notes sur
les problèmes tenus à part, lecture forcée du code tenu à part et des solutions de référence, variantes gardées au
format d'evolution.py."""

import json
import os

import pytest
import torch
import torch.nn.functional as F

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer import ciblage, evolution
from trainer.ciblage import KINDS, activity, mask, reading, tokens, variants
from trainer.evolution import TASKS, load_problems, set_aside, write_problems
from trainer.fusion import load_deltas

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# (lu, suite)
PAIRS = [
    ("def f(x):\n", "    return x + 1\n"),
    ("", "def g(a, b):\n    return a * b\n"),
]


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    # tokenizer d'origine de MiniMind, suivi par git
    return AutoTokenizer.from_pretrained(os.path.join(ROOT, "model"))


def tiny():
    torch.manual_seed(0)
    config = MiniMindConfig(vocab_size=6400, hidden_size=64, num_hidden_layers=2)
    return MiniMindForCausalLM(config).eval()


def acquis(ancestor, seed):
    """Un acquis en bfloat16 dont aucun élément n'est nul ni négligeable : tout élément gardé quitte l'ancêtre."""
    torch.manual_seed(seed)
    return [(0.05 * (torch.rand_like(a) + 0.5)).bfloat16() for a in ancestor]


@torch.no_grad()
def put(model, weights):
    for p, w in zip(model.parameters(), weights, strict=True):
        p.copy_(w)


def test_activite_aux_positions_qui_ecrivent_la_suite(tok):
    model = tiny()
    names = [name for name, _ in model.named_parameters()]
    got = activity(model, tok, PAIRS, "cpu")
    # une activité par matrice de couche linéaire, aucune pour les normalisations ; les plongements (rang 0), partagés
    # avec la sortie, reçoivent celle de l'entrée de la sortie
    linear = {name for name in names if "proj" in name}
    assert {names[i] for i in got} == linear | {"model.embed_tokens.weight"}
    for i, p in enumerate(model.parameters()):
        assert i not in got or got[i].shape == (p.shape[1],)
    # l'entrée de la sortie : l'état final, du dernier token lu à l'avant-dernier de la suite
    squares = count = 0
    for prompt, body in PAIRS:
        head, body = tokens(tok, prompt, body)
        hidden = model(torch.tensor([head + body])).hidden_states[0]
        squares += hidden[len(head) - 1 : -1].pow(2).sum(0)
        count += len(body)
    assert torch.allclose(got[0], (squares / count).sqrt(), atol=1e-6)
    # une même entrée, lue par trois couches
    q, k, v = (names.index(f"model.layers.0.self_attn.{m}_proj.weight") for m in "qkv")
    assert torch.equal(got[q], got[k]) and torch.equal(got[q], got[v])
    # ce qui est lu ne compte pas : le même texte, tout entier en suite, donne une autre activité
    whole = activity(model, tok, [("", "".join(PAIRS[0]))], "cpu")
    answer = activity(model, tok, PAIRS[:1], "cpu")
    assert not torch.allclose(whole[0], answer[0], atol=1e-3)
    # crochets retirés
    assert not any(m._forward_pre_hooks for m in model.modules())


def test_masques_a_compte_exact():
    torch.manual_seed(0)
    d, ratio = torch.randn(40, 50).bfloat16(), torch.rand(50) + 0.5
    g = torch.Generator().manual_seed(0)
    for kind in KINDS:
        for rate in (0.0, 0.1, 0.3, 1.0):
            assert int(mask(d, ratio, kind, rate, g).sum()) == round(rate * 2000)
    # un petit tableau à une dimension : le compte est arrondi
    assert int(mask(d[0, :8], None, "targeted", 0.3, g).sum()) == 2
    # taille : les plus grands |δ|
    size = mask(d, None, "size", 0.1, g)
    assert d.float().abs()[size].min() >= d.float().abs()[~size].max()
    # ciblé : |δ| × rapport de la composante d'entrée (la colonne) ; à |δ| constant, les colonnes au plus grand rapport
    even = -torch.ones(40, 50).bfloat16()
    columns = mask(even, torch.arange(50.0), "targeted", 0.1, g)
    assert columns[:, 45:].all() and not columns[:, :45].any()
    # le rapport change le choix ; sans activité (pas une couche linéaire), c'est la taille
    assert not torch.equal(mask(d, ratio, "targeted", 0.1, g), size)
    assert torch.equal(mask(d, None, "targeted", 0.1, g), size)
    # hasard : une graine, un masque, qui n'est pas celui de la taille
    first, again, other = (
        mask(d, ratio, "random", 0.3, torch.Generator().manual_seed(seed))
        for seed in (1, 1, 2)
    )
    assert torch.equal(first, again) and not torch.equal(first, other)
    assert not torch.equal(first, mask(d, ratio, "size", 0.3, g))


def test_variantes_ancetre_lignee_et_masques_emboites():
    model = tiny()
    params = list(model.parameters())
    ancestor = [p.detach().clone() for p in params]
    delta = acquis(ancestor, 1)
    torch.manual_seed(2)
    # une activité pour les matrices seulement, comme dans le modèle
    ratios = {
        i: torch.rand(a.shape[1]) + 0.5 for i, a in enumerate(ancestor) if a.dim() == 2
    }
    plan = [("size", 0.0), ("size", 1.0)]
    plan += [(kind, rate) for rate in (0.1, 0.3) for kind in KINDS]
    seen = []
    for weights in variants(params, ancestor, delta, ratios, plan, 0):
        assert weights is params  # écrite dans le modèle, pour judge_notes
        seen.append([p.detach().clone() for p in params])
    # taux 0 : l'ancêtre à l'identique ; taux 1 : la lignée
    assert all(torch.equal(p, a) for p, a in zip(seen[0], ancestor))
    assert all(torch.equal(p, a + d) for p, a, d in zip(seen[1], ancestor, delta))
    moved = {}
    for (kind, rate), weights in zip(plan[2:], seen[2:]):
        moved[kind, rate] = [p != a for p, a in zip(weights, ancestor)]
        # la part gardée, tableau par tableau : son compte, et les valeurs de la lignée
        for p, m, lineage in zip(weights, moved[kind, rate], seen[1]):
            assert int(m.sum()) == round(rate * m.numel())
            assert torch.equal(p[m], lineage[m])
    # d'un taux à l'autre, les masques s'emboîtent : les 10 % sont dans les 30 %
    for kind in KINDS:
        for small, large in zip(moved[kind, 0.1], moved[kind, 0.3]):
            assert not (small & ~large).any()
    for i, a in enumerate(ancestor):
        targeted, size = moved["targeted", 0.3][i], moved["size", 0.3][i]
        # le ciblé ne quitte la taille que là où une activité est connue
        assert torch.equal(targeted, size) == (i not in ratios)
        assert a.numel() <= 8 or not torch.equal(moved["random", 0.3][i], size)
    # hasard : une graine, une variante
    (again,) = variants(params, ancestor, delta, ratios, plan[-1:], 0)
    assert all(torch.equal(p, q) for p, q in zip(again, seen[-1]))
    # l'ancêtre n'a pas bougé
    assert all(torch.equal(a, p) for a, p in zip(ancestor, tiny().parameters()))


def test_lecture_forcee_loss_de_la_suite_seule(tok):
    model = tiny()

    def ids(text):
        return tok(text, add_special_tokens=False).input_ids

    # lu depuis le début du document
    read, written = PAIRS[0]
    assert tokens(tok, read, written) == ([tok.bos_token_id] + ids(read), ids(written))
    total = count = 0
    for prompt, body in PAIRS:
        head, body = tokens(tok, prompt, body)
        # les positions qui écrivent la suite
        logits = model(torch.tensor([head + body])).logits[0, len(head) - 1 : -1]
        total += F.cross_entropy(logits, torch.tensor(body), reduction="sum").item()
        count += len(body)
    # moyenne par token de suite, sur tous les textes
    assert reading(model, tok, PAIRS, "cpu") == pytest.approx(total / count, rel=1e-5)


def test_une_serie_sur_processeur(tmp_path, monkeypatch, tok):
    """Une série entière sur un modèle minuscule : la lignée 2 (corriger) d'une population de quatre, taux 10 et 30 %.
    Le bac à sable est remplacé (note selon la longueur du texte écrit), HumanEval+ aussi (trois solutions). Partage
    d'evolution.py : activité de l'ancêtre sur des problèmes vécus de la niche, notes et code lu sur les problèmes tenus
    à part ; mesures de chaque variante au fichier et dans MLflow ; variantes gardées en float32, au format lu par
    banc_code.py et fusion.py."""
    from mlflow.tracking import MlflowClient

    model = tiny()
    ancestor = [p.detach().clone() for p in model.parameters()]
    torch.save(model.state_dict(), tmp_path / "ancetre.pth")
    fiche = {
        "tokenizer": os.path.join(ROOT, "model"),
        "config": {"hidden_size": 64, "num_hidden_layers": 2},
    }
    (tmp_path / "fiche.json").write_text(json.dumps(fiche))
    # une population au format d'evolution.py : une lignée par niche, ancêtre + son acquis
    lineages = [
        {
            "niche": task,
            "weights": [a + d.float() for a, d in zip(ancestor, acquis(ancestor, k))],
        }
        for k, task in enumerate(TASKS)
    ]
    torch.save({"generation": 4, "individuals": lineages}, tmp_path / "population.pt")
    tasks = []
    for i in range(16):
        body = f"\n    return {i}\n"
        tasks += [{"task": task, "name": f"f{i}", "head": f"def f{i}():", "body": body, "prompt": f'def f{i}():\n    """{task}"""',
                   "tests": [[f"f{i}()", str(i)]], "solution": body} for task in TASKS]  # fmt: skip
    (tmp_path / "taches.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
    bench = [
        {
            "prompt": f'def h{i}():\n    """Return {i}."""\n',
            "canonical_solution": f"\n\n    return {i}\n\n",
        }
        for i in range(3)
    ]
    (tmp_path / "humaneval.jsonl").write_text(
        "".join(json.dumps(p) + "\n" for p in bench)
    )
    monkeypatch.setattr(ciblage, "HUMANEVAL", str(tmp_path / "humaneval.jsonl"))
    judged, measured, texts = [], [], []
    real_activity, real_reading = ciblage.activity, ciblage.reading

    def fake_grade(problems, texts):
        judged.append([(p["name"], p["task"]) for p in problems])
        return [len(t) % 3 / 2 for t in texts]  # 0, 0,5 ou 1 selon le texte

    def spy_activity(model, tok, pairs, device):
        """Ce que lit le modèle pour l'activité, et s'il porte bien l'ancêtre."""
        same = all(torch.equal(p, a) for p, a in zip(model.parameters(), ancestor))
        measured.append((pairs, same))
        return real_activity(model, tok, pairs, device)

    def spy_reading(model, tok, pairs, device):
        texts.append(pairs)
        return real_reading(model, tok, pairs, device)

    monkeypatch.setattr(evolution, "grade", fake_grade)
    monkeypatch.setattr(ciblage, "activity", spy_activity)
    monkeypatch.setattr(ciblage, "reading", spy_reading)
    uri = f"file:{tmp_path}/mlruns"
    monkeypatch.setenv("MINIMIND_MLFLOW_URI", uri)
    ciblage.main([
        f"{tmp_path}/ancetre.pth@{tmp_path}/fiche.json", str(tmp_path / "population.pt"), "2", "--problems", str(tmp_path / "taches.jsonl"),
        "--held", "8", "--reserve", "16", "--split_seed", "1", "--sample", "6", "--max_new", "8", "--batch", "4", "--out_dir", str(tmp_path),
        "--name", "essai", "--mlflow_experiment", "essai-ciblage",
    ])  # fmt: skip
    labels = ["ancestor", "lineage", "targeted10", "size10", "random10"]
    labels += ["targeted30", "size30", "random30"]
    # le partage d'evolution.py main, mêmes arguments (sa graine en --split_seed) : la lignée a vécu `pool`
    problems = load_problems(str(tmp_path / "taches.jsonl"), None, 1)
    held, rest = set_aside(problems, 8)
    _, pool = set_aside(rest, 16)
    # activité : l'ancêtre lit six problèmes vécus de la niche (réponse de référence), puis leurs fonctions d'auteur
    (answers, first), (ordinary, second) = measured
    lived = {
        (p["prompt"], p["solution"]): ("", p["head"] + p["body"])
        for p in pool
        if p["task"] == "corriger"
    }
    assert first and second and len(answers) == 6 and set(answers) <= set(lived)
    assert ordinary == [lived[pair] for pair in answers]
    # chaque variante écrit les problèmes tenus à part, tout est noté d'un coup
    assert judged == [[(p["name"], p["task"]) for p in held] * 8]
    saved = json.loads((tmp_path / "essai.json").read_text())
    results = saved["results"]
    assert saved["acquis"] == "2 corriger" and list(results) == labels
    plan = [(r["kind"], r["rate"]) for r in results.values()]
    assert plan[2:] == [(kind, rate) for rate in (0.1, 0.3) for kind in KINDS]
    for r in results.values():
        assert set(r["tasks"]) == set(TASKS) and 0 <= r["right"] <= r["score"] <= 1
    # lecture forcée par chaque variante : les deux fonctions d'auteur tenues à part, une fois chacune, puis les
    # solutions de référence après l'énoncé sans ses blancs de fin
    code = [("", text) for text in dict.fromkeys(p["head"] + p["body"] for p in held)]
    solutions = [
        (f'def h{i}():\n    """Return {i}."""', f"\n    return {i}\n") for i in range(3)
    ]
    assert len(code) == 2 and texts == [code, solutions] * 8
    # repères : l'ancêtre, et la lignée entière (acquis en bfloat16), chacun avec ses propres mesures
    (delta,), _ = load_deltas(str(tmp_path / "population.pt"), ancestor, [2])
    whole = [a + d for a, d in zip(ancestor, delta)]
    for label, weights in (("ancestor", ancestor), ("lineage", whole)):
        put(model, weights)
        r = results[label]
        assert r["read_code"] == pytest.approx(real_reading(model, tok, code, "cpu"))
        on_bench = real_reading(model, tok, solutions, "cpu")
        assert r["read_humaneval"] == pytest.approx(on_bench)
        written = write_problems(model, tok, held, 8, "cpu", 4)
        assert r["score"] == pytest.approx(sum(len(t) % 3 / 2 for t in written) / 8)
    gap = results["lineage"]["read_code"] - results["ancestor"]["read_code"]
    assert abs(gap) > 1e-3
    # variantes gardées : les six masquées, en float32, chacune l'ancêtre plus la part de l'acquis à son taux
    kept = torch.load(tmp_path / "essai_population.pt", weights_only=True)
    kept = kept["individuals"]
    assert [ind["variant"] for ind in kept] == labels[2:]
    assert all(ind["niche"] == "corriger" for ind in kept)
    for ind in kept:
        rate = results[ind["variant"]]["rate"]
        for w, a, lineage in zip(ind["weights"], ancestor, whole, strict=True):
            moved = w != a
            assert w.dtype == torch.float32 and torch.equal(w[moved], lineage[moved])
            assert int(moved.sum()) == round(rate * w.numel())
    # le ciblé garde les mieux notés par |δ| × activité sur les réponses ÷ activité sur les fonctions d'auteur
    put(model, ancestor)
    on_task = real_activity(model, tok, answers, "cpu")
    on_code = real_activity(model, tok, ordinary, "cpu")
    differs = False
    for i, (w, a, d) in enumerate(zip(kept[0]["weights"], ancestor, delta)):
        score, moved = d.float().abs(), w != a
        if i in on_task:
            score = score * on_task[i] / on_code[i]
        assert score[moved].min() >= score[~moved].max()
        differs |= not torch.equal(w, kept[1]["weights"][i])
    assert differs  # et ce n'est pas le masque de la taille
    # les variantes sont des acquis pour fusion.py
    _, names = load_deltas(str(tmp_path / "essai_population.pt"), ancestor)
    assert names == [f"{k} corriger" for k in range(6)]
    client = MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name("essai-ciblage")
    (run,) = client.search_runs([experiment.experiment_id])
    assert run.info.run_name == "essai" and run.info.status == "FINISHED"
    assert run.data.params["lineage"] == "2" and run.data.params["rates"] == "0.1,0.3"
    tags, metrics = run.data.tags, run.data.metrics
    assert tags["lignee"] == "2 corriger"
    assert tags["variantes"].startswith("0 targeted10 ; 1 size10 ; 2 random10 ; 3 ")
    assert (
        "essai.json" in tags["fichiers"] and "essai_population.pt" in tags["fichiers"]
    )
    for label, r in results.items():
        assert metrics[f"held_{label}_score"] == pytest.approx(100 * r["score"])
        right = 100 * r["tasks_right"]["corriger"]
        assert metrics[f"held_{label}_right_corriger"] == pytest.approx(right)
        assert metrics[f"read_code_{label}"] == pytest.approx(r["read_code"])
        assert metrics[f"read_humaneval_{label}"] == pytest.approx(r["read_humaneval"])
