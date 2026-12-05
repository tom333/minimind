"""Briques de trainer/evolution.py qui ne demandent ni carte ni conteneur : rangs, corrélation, arrêt de l'écriture,
mutations par graine, notation (le lanceur du bac à sable exécuté sur place) ; pour la population : essais tirés au
hasard, apprentissage sur le corps seul, enfant de deux parents, sélection, et une génération entière sur un modèle
minuscule (notes fixées à la main)."""

import json
import os
import random
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

from model.attention import StaticKV
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer import evolution
from trainer.bac_a_sable import OUTPUTS
from trainer.evolution import (
    Mutants,
    child,
    correlation,
    finished,
    generation,
    grade,
    learn,
    ranks,
    reproduce,
    set_aside,
    write,
)


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(os.path.join(os.path.dirname(__file__), "..", "model"))  # tokenizer d'origine de MiniMind, suivi par git


def tiny():
    torch.manual_seed(0)
    return MiniMindForCausalLM(MiniMindConfig(vocab_size=6400, hidden_size=64, num_hidden_layers=2)).eval()


def test_cache_reserve_meme_calcul_que_le_cache_ordinaire():
    """Le cache réservé d'avance (écrit sur place, têtes Q groupées) donne les mêmes scores que le cache ordinaire
    (recopié à chaque token), avec remplissage à gauche, puis après le départ d'une ligne du lot."""
    model = tiny()
    x = torch.tensor([[0, 0, 5, 6, 7], [1, 2, 3, 4, 5], [0, 9, 8, 7, 6]])
    mask = (torch.arange(5) >= torch.tensor([[2], [0], [1]])).long()
    static = [StaticKV(5 + 3) for _ in model.model.layers]
    with torch.no_grad():
        a = model(x, attention_mask=mask, use_cache=True)
        b = model(x, attention_mask=mask, past_key_values=static, use_cache=True)
        assert torch.allclose(a.logits, b.logits, atol=1e-5)
        past, nxt = a.past_key_values, torch.tensor([[11], [12], [13]])
        for step in range(3):
            mask = torch.cat([mask, mask.new_ones(len(nxt), 1)], -1)
            a = model(nxt, attention_mask=mask, past_key_values=past, use_cache=True)
            b = model(nxt, attention_mask=mask, past_key_values=static, use_cache=True)
            assert torch.allclose(a.logits, b.logits, atol=1e-5)
            past = a.past_key_values
            if step == 0:  # la deuxième ligne quitte le lot
                at = torch.tensor([0, 2])
                past = [tuple(t[at] for t in layer) for layer in past]
                for cache in static:
                    cache.keep(at)
                mask, nxt = mask[at], nxt[at]
            nxt = nxt + 1


def test_ecriture_par_lots_comme_une_a_une(tok, monkeypatch):
    """Écrire par lots (remplissage à gauche, cache réservé) donne exactement le texte de la génération ordinaire, un
    énoncé à la fois (float32)."""
    from trainer.eval_humaneval import STOPS, complete

    monkeypatch.setattr(evolution, "finished", lambda text: any(s in text for s in STOPS))  # même arrêt que complete()
    model = tiny()
    prompts = ["def f(x):", "def g(a, b):\n    return a", "import os\n\n\ndef h(path, mode='r'):\n    with open(path) as f:"]
    assert write(model, tok, prompts, 24, "cpu", 2) == [complete(model, tok, p, 24, "cpu") for p in prompts]


def test_rangs_centres_et_ex_aequo():
    assert ranks([3, 1, 2, 2]) == [0.5, -0.5, 0.0, 0.0]
    assert sum(ranks([5, 5, 5, 1, 9])) == 0


def test_correlation_des_rangs():
    assert correlation([1, 2, 3, 4], [10, 20, 30, 40]) == 1
    assert correlation([1, 2, 3, 4], [4, 3, 2, 1]) == -1
    assert correlation([1, 2, 3], [5, 5, 5]) == 0  # série constante
    assert correlation([1, 2], [1, 2]) == 0  # trop peu de points pour conclure


def test_arret_de_l_ecriture():
    assert not finished("\n    x = 1\n    return x")
    assert finished("\n    return x\n\ndef autre():")  # marque d'arrêt
    assert finished("\n    # Your code here" * 4)  # la même ligne quatre fois : le modèle tourne en rond
    assert not finished("\n    a += 1" * 3)


def test_mutation_par_graine_et_retour_au_parent():
    model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 4))
    mutants, before = Mutants(model), [p.detach().clone() for p in model.parameters()]
    mutants.mutate(7, 0.1, 1)
    plus = [p.detach().clone() for p in model.parameters()]
    mutants.mutate(7, 0.1, -1)
    minus = [p.detach().clone() for p in model.parameters()]
    # +bruit et −bruit sont symétriques autour du parent, et la même graine redonne le même mutant
    assert all(torch.allclose(a - b, b - c, atol=1e-6) for a, b, c in zip(plus, before, minus))
    mutants.mutate(7, 0.1, 1)
    assert all(torch.equal(a, p) for a, p in zip(plus, model.parameters()))
    mutants.restore()
    assert all(torch.equal(b, p) for b, p in zip(before, model.parameters()))


def local_outputs(programs, timeout=5, limit=2000, folder=None):
    """Le lanceur du bac à sable (trainer/bac_a_sable.py:OUTPUTS) exécuté ici, sans conteneur : les programmes de ces
    tests sont écrits à la main."""
    listing = os.path.join(folder, "programs.json")
    with open(listing, "w") as f:
        json.dump(programs, f)
    runner = OUTPUTS.replace("TIMEOUT", str(timeout)).replace("MAXCHARS", str(limit)).replace("/w/programs.json", listing)
    out = subprocess.run([sys.executable, "-I", "-c", runner], capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_notation_et_essai_illisible(tmp_path, monkeypatch):
    """Le corps juste obtient 1, un corps faux la part des appels qu'il reproduit ; un essai que Python ne peut pas
    lancer (octet nul : le modèle peut le tirer) vaut 0 sans faire tomber la notation des autres."""
    monkeypatch.setattr(evolution, "run_outputs", lambda programs, timeout: local_outputs(programs, timeout, folder=str(tmp_path)))
    problem = {"prompt": 'def double(x):\n    """Double."""', "tests": [("double(1)", "2"), ("double(0)", "0"), ("double(-3)", "-6"), ("double(2.5)", "5.0")]}
    assert grade([problem] * 3, ["\n    return x * 2", "\n    return x + x\x00", "\n    return x * x"]) == [1.0, 0.0, 0.25]


def test_rien_de_ce_qui_juge_n_est_vecu():
    """Le corpus reprend des fonctions d'un dépôt à l'autre : ni homonyme ni copie d'un problème réservé au jugement."""

    def problem(name, body):
        return {"name": name, "prompt": f"def {name}(x):", "solution": body}

    judged = [problem("tolist", "\n    return [x]\n"), problem("gcd", "\n    return a\n")]
    lived = [problem("tolist", "\n    return [obj]\n"), problem("pgcd", "\n    return a\n"), problem("neuf", "\n    return 9\n")]
    assert set_aside(judged + lived, 2) == (judged, lived[2:])  # écartés : l'homonyme, puis le même corps sous un autre nom


def test_essais_tires_au_hasard(tok):
    model, prompts = tiny(), ["def f(x):"] * 4
    greedy = write(model, tok, prompts, 12, "cpu", 4)
    assert len(set(greedy)) == 1  # glouton : un énoncé, une seule suite
    torch.manual_seed(1)
    tries = write(model, tok, prompts, 12, "cpu", 4, temperature=1.0)
    assert len(set(tries)) > 1  # tirage : des essais différents pour le même énoncé
    torch.manual_seed(1)
    assert write(model, tok, prompts, 12, "cpu", 4, temperature=1.0) == tries  # même graine, mêmes essais
    assert write(model, tok, prompts, 12, "cpu", 4, temperature=1.0, top_p=1e-9) == greedy  # top-p : il ne reste que le token le plus probable


def test_apprendre_ne_porte_que_sur_le_corps(tok):
    model, pairs = tiny(), [('def add(a, b):\n    """Sum."""', "\n    return a + b"), ("def one():", "\n    return 1")]

    def body_loss(prompt, body):
        """Somme des entropies croisées des tokens du corps, l'énoncé lu avant ; leur nombre ; longueur de la suite."""
        head, tail = [tok.bos_token_id] + tok(prompt, add_special_tokens=False).input_ids, tok(body, add_special_tokens=False).input_ids
        with torch.no_grad():
            logits = model(torch.tensor([head + tail])).logits[0]
        return F.cross_entropy(logits[len(head) - 1 : -1], torch.tensor(tail), reduction="sum").item(), len(tail), len(head + tail)

    (a, na, width), (b, nb, _) = (body_loss(*pair) for pair in pairs)  # la première suite est la plus longue
    # loss rendue : celle des tokens des corps, mesurée avant le pas ; ni l'énoncé ni le remplissage du lot ne comptent
    assert abs(learn(model, tok, pairs, 0.0, "cpu", 2 * width) - (a + b) / (na + nb)) < 1e-4
    # deux lignes complétées à la plus longue dépassent `tokens` d'une position : un lot, donc un pas, par fonction
    assert abs(learn(model, tok, pairs, 0.0, "cpu", 2 * width - 1) - (a / na + b / nb) / 2) < 1e-4
    assert abs(learn(model, tok, pairs[:1], 1e-3, "cpu", 1) - a / na) < 1e-4  # une suite plus longue que `tokens` est apprise seule
    assert body_loss(*pairs[0])[0] < a  # le corps appris devient plus probable
    weights = [p.detach().clone() for p in model.parameters()]
    assert learn(model, tok, [], 1e-3, "cpu", 64) is None and learn(model, tok, [(pairs[0][0], "")], 1e-3, "cpu", 64) is None
    assert all(torch.equal(w, p) for w, p in zip(weights, model.parameters()))  # rien de juste, ou un corps vide : poids intacts


def test_enfant_tableau_par_tableau_et_bruit():
    a, b = [torch.full((40, 50), 1.0 + i) for i in range(24)], [torch.full((40, 50), -1.0 - i) for i in range(24)]
    kid = child(a, b, 0.0, 5)
    assert all(torch.equal(w, x) or torch.equal(w, y) for w, x, y in zip(kid, a, b))  # chaque tableau en entier de l'un ou de l'autre
    assert 0 < sum(torch.equal(w, x) for w, x in zip(kid, a)) < 24  # les deux parents transmettent
    kid[0].zero_()
    assert a[0].abs().min() > 0 and b[0].abs().min() > 0  # l'enfant a ses propres tableaux
    noisy = child(a, b, 0.01, 5)
    for w, x, y in zip(noisy, a, b):
        source = x if (w * x).sum() > 0 else y  # les parents sont de signes opposés
        assert abs((w - source).pow(2).mean().sqrt() / source.pow(2).mean().sqrt() - 0.01) < 0.002  # bruit : 1 % de la valeur efficace du tableau
    assert all(torch.equal(w, v) for w, v in zip(noisy, child(a, b, 0.01, 5)))  # une graine, un enfant
    assert not all(torch.equal(w, v) for w, v in zip(noisy, child(a, b, 0.01, 6)))


def test_selection_les_moins_bien_juges_meurent_pas_les_temoins():
    def individual(i, control, score):
        return {"control": control, "lr": 1e-5 * (i + 1), "score": score, "weights": [torch.full((3,), float(i)) for _ in range(16)]}

    individuals = [individual(i, False, score) for i, score in enumerate([0.30, 0.10, 0.25, 0.05, 0.20, 0.35])]
    individuals += [individual(6, True, 0.0), individual(7, True, 0.01)]  # les témoins sont ici les moins bien jugés de tous
    before = list(individuals)
    births = reproduce(individuals, 2, 0.0, random.Random(0))
    assert sorted(place for place, _, _ in births) == [1, 3]  # les deux moins bien jugés de ceux qui évoluent
    assert all(individuals[i] is before[i] for i in (0, 2, 4, 5, 6, 7))  # survivants et témoins intacts
    for place, a, b in births:
        kid = individuals[place]
        assert a != b and {a, b} <= {0, 2, 4, 5} and not kid["control"]  # deux survivants distincts, jamais un témoin
        assert all(float(w[0]) in (a, b) for w in kid["weights"])
        assert any(abs(kid["lr"] / before[p]["lr"] - factor) < 1e-9 for p in (a, b) for factor in (0.8, 1.25))  # gène d'un parent, un peu modifié
    dead = {tuple(sorted(place for place, _, _ in reproduce([individual(i, False, 0.5) for i in range(6)], 2, 0.0, random.Random(seed)))) for seed in range(8)}
    assert len(dead) > 1  # à égalité, le sort décide : ce ne sont pas toujours les mêmes places


def test_une_generation(tok, monkeypatch):
    """Vivre, apprendre, être jugé sur un modèle minuscule. Le bac à sable est remplacé : les essais du premier et du
    troisième individu sont tous déclarés justes, ceux du deuxième tous faux, puis les notes du jugement vont croissant."""
    model = tiny()
    ancestor = [p.detach().clone() for p in model.parameters()]
    pristine = [w.clone() for w in ancestor]
    first, second, third = individuals = [{"control": False, "lr": 1e-3, "weights": [w.clone() for w in ancestor]} for _ in range(3)]
    lots = [[{"prompt": "def f(x):"}, {"prompt": "def g(a, b):"}], [{"prompt": "def m(n):"}], [{"prompt": "def r(t):"}]]
    judge = [{"prompt": "def h(s):"}, {"prompt": "def k():"}]
    calls = []

    def fake(problems, texts):
        calls.append((problems, texts))
        return [[1.0] * len(texts), [0.0] * len(texts), [1.0] * len(texts), [i / len(texts) for i in range(len(texts))]][len(calls) - 1]

    monkeypatch.setattr(evolution, "grade", fake)
    torch.manual_seed(0)
    reference = generation(model, tok, individuals, ancestor, lots, judge, 3, 1.0, 8, "cpu", 4, 64)
    assert calls[0][0] == [lots[0][0]] * 3 + [lots[0][1]] * 3 and len(calls[0][1]) == 6  # trois essais par problème, dans l'ordre des problèmes
    assert calls[1][0] == [lots[1][0]] * 3 and calls[2][0] == [lots[2][0]] * 3  # chacun vit ses propres problèmes
    assert first["right"] == 1 and first["loss"] > 0 and second["right"] == 0 and second["loss"] is None
    for learner in (first, third):
        assert any(not torch.equal(w, a) for w, a in zip(learner["weights"], ancestor))  # ce qu'il a appris reste dans ses poids
    assert all(torch.equal(w, a) for w, a in zip(second["weights"], ancestor))  # rien de juste : rien d'appris, rien reçu du premier
    assert all(torch.equal(a, p) for a, p in zip(ancestor, pristine))
    assert all(torch.equal(a, p) for a, p in zip(ancestor, model.parameters()))  # le repère est écrit par l'ancêtre, pas par le dernier individu
    assert calls[3][0] == judge * 4 and calls[3][1][2:4] == calls[3][1][6:8]  # individus puis ancêtre ; mêmes poids, même écriture
    assert [first["score"], second["score"], third["score"], reference] == pytest.approx([1 / 16, 5 / 16, 9 / 16, 13 / 16])
