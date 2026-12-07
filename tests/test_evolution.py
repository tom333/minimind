"""Briques de trainer/evolution.py qui ne demandent ni carte ni conteneur : rangs, corrélation, arrêt de l'écriture,
mutations par graine, notation (le lanceur du bac à sable exécuté sur place, nombre de conteneurs) ; pour la
population : essais tirés au hasard, apprentissage sur le corps seul, enfant de deux parents (mutation guidée, σ par
groupe de couches), sélection (coupés, embryons, gènes auto-adaptés), lots au curriculum, et des générations entières
sur un modèle minuscule (notes fixées à la main) : apprentissage à la frontière, jugement en deux temps ; pour le
terrain : tirage par fonction entière, notation d'une valeur prédite, longueur d'écriture par tâche, fin du document
apprise, essais nettoyés, rejeu de code d'auteur, banc de garde ; pour les niches : attribution tour à tour, lots
restreints à la niche, une génération sans individu qui évolue, note par tâche ; pour le suivi : mesures MLflow d'une
génération, run sur un magasin local (file:, sans réseau), suivi qui n'interrompt jamais le calcul."""

import json
import os
import random
import subprocess
import sys
import threading

import pytest
import torch
import torch.nn.functional as F

from model.attention import StaticKV
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer import evolution
from trainer.bac_a_sable import OUTPUTS
from trainer.evolution import (
    TASKS,
    Mutants,
    bench,
    by_task,
    child,
    correlation,
    draw_lot,
    finished,
    generation,
    grade,
    layer_groups,
    learn,
    load_problems,
    niche,
    ranks,
    reproduce,
    row_metrics,
    set_aside,
    track,
    tracker,
    write,
    write_problems,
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



def test_cache_reserve_sortie_non_contigue(monkeypatch):
    """Sur la carte, scaled_dot_product_attention peut rendre sa sortie rangée autrement en mémoire (noyau « efficace » :
    [lot, tokens, têtes, dim] derrière la forme [lot, têtes, tokens, dim]) : le cache réservé doit donner le même calcul
    (panne de la nuit du 7 au 8 décembre : `.view` refusé sur la carte, jamais vu sur le processeur)."""
    import model.attention as attention

    sdpa = attention.F.scaled_dot_product_attention

    def strided(*args, **kwargs):
        return sdpa(*args, **kwargs).transpose(1, 2).contiguous().transpose(1, 2)  # mêmes valeurs, autre rangement

    model = tiny()
    assert model.config.num_attention_heads > model.config.num_key_value_heads  # têtes Q groupées : le cas fautif
    x = torch.tensor([[0, 0, 5, 6, 7], [1, 2, 3, 4, 5]])
    mask = (torch.arange(5) >= torch.tensor([[2], [0]])).long()
    static = [StaticKV(5 + 1) for _ in model.model.layers]
    with torch.no_grad():
        a = model(x, attention_mask=mask, use_cache=True)
        monkeypatch.setattr(attention.F, "scaled_dot_product_attention", strided)
        b = model(x, attention_mask=mask, past_key_values=static, use_cache=True)
        assert torch.allclose(a.logits, b.logits, atol=1e-5)
        mask = torch.cat([mask, mask.new_ones(2, 1)], -1)
        a = model(torch.tensor([[11], [12]]), attention_mask=mask, past_key_values=a.past_key_values, use_cache=True)
        b = model(torch.tensor([[11], [12]]), attention_mask=mask, past_key_values=static, use_cache=True)
        assert torch.allclose(a.logits, b.logits, atol=1e-5)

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
        return {"name": name, "prompt": f"def {name}(x):", "body": body}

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
        return {"control": control, "lr": 1e-5 * (i + 1), "temperature": 0.8, "sigmas": [0.0], "alpha": 1.0, "score": score, "weights": [torch.full((3,), float(i)) for _ in range(16)]}

    individuals = [individual(i, False, score) for i, score in enumerate([0.30, 0.10, 0.25, 0.05, 0.20, 0.35])]
    individuals += [individual(6, True, 0.0), individual(7, True, 0.01)]  # les témoins sont ici les moins bien jugés de tous
    before = list(individuals)
    births = reproduce(individuals, 2, random.Random(0))
    assert sorted(place for place, _, _ in births) == [1, 3]  # les deux moins bien jugés de ceux qui évoluent
    assert all(individuals[i] is before[i] for i in (0, 2, 4, 5, 6, 7))  # survivants et témoins intacts
    for place, a, b in births:
        kid = individuals[place]
        assert a != b and {a, b} <= {0, 2, 4, 5} and not kid["control"]  # deux survivants distincts, jamais un témoin
        assert all(float(w[0]) in (a, b) for w in kid["weights"])
        assert any(abs(kid["lr"] / before[p]["lr"] - factor) < 1e-9 for p in (a, b) for factor in (0.8, 1.25))  # gène d'un parent, un peu modifié
        assert (kid["temperature"], kid["sigmas"], kid["alpha"]) == (0.8, [0.0], 1.0)  # les gènes qui ne s'adaptent pas ne bougent pas
    dead = {tuple(sorted(place for place, _, _ in reproduce([individual(i, False, 0.5) for i in range(6)], 2, random.Random(seed)))) for seed in range(8)}
    assert len(dead) > 1  # à égalité, le sort décide : ce ne sont pas toujours les mêmes places


def test_une_generation(tok, monkeypatch):
    """Vivre, apprendre, être jugé sur un modèle minuscule. Le bac à sable est remplacé : les essais du premier et du
    troisième individu sont tous déclarés justes, ceux du deuxième tous faux, puis les notes du jugement vont croissant."""
    model = tiny()
    ancestor = [p.detach().clone() for p in model.parameters()]
    pristine = [w.clone() for w in ancestor]
    first, second, third = individuals = [{"control": False, "lr": 1e-3, "temperature": 1.0, "weights": [w.clone() for w in ancestor]} for _ in range(3)]
    lots = [[{"prompt": "def f(x):"}, {"prompt": "def g(a, b):"}], [{"prompt": "def m(n):"}], [{"prompt": "def r(t):"}]]
    judge = [{"prompt": "def h(s):"}, {"prompt": "def k():"}]
    calls = []

    def fake(problems, texts):
        calls.append((problems, texts))
        return [[1.0] * len(texts), [0.0] * len(texts), [1.0] * len(texts), [i / len(texts) for i in range(len(texts))]][len(calls) - 1]

    monkeypatch.setattr(evolution, "grade", fake)
    torch.manual_seed(0)
    reference, reference_tasks = generation(model, tok, individuals, ancestor, lots, judge, 3, 8, "cpu", 4, 64)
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
    assert [ind["tasks"] for ind in individuals] + [reference_tasks] == [{"ecrire": ind["score"]} for ind in individuals] + [{"ecrire": reference}]  # sans tâche : « ecrire »


def test_apprendre_a_la_frontiere(tok, monkeypatch):
    """Essais écrits à la main, trois par problème : réussi trois fois, un problème n'est plus appris ; deux fois sur
    trois, il l'est, chaque corps juste distinct une fois ; jamais, rien. Le curriculum suit la frontière ; chacun tire
    ses essais à sa température ; ce qu'a changé l'apprentissage est gardé pour guider les mutations (pas d'un témoin)."""
    tries = {"def f(x):": ["\n    return 1"] * 3, "def g(a, b):": ["\n    return a", "\n    return a", "\n    return b"], "def m(n):": ["\n    pass"] * 3}
    marks = {"\n    return 1": 1.0, "\n    return a": 1.0, "\n    return b": 0.5, "\n    pass": 0.0, "\n    return 0": 0.25}
    heats, learned, real = [], [], evolution.learn

    def fake_write(model, tok, prompts, max_new, device, batch, dtype=torch.float32, temperature=0.0):
        if not temperature:
            return ["\n    return 0"] * len(prompts)  # jugement
        heats.append(temperature)
        return [tries[p][i % 3] for i, p in enumerate(prompts)]  # les trois essais d'un problème se suivent

    monkeypatch.setattr(evolution, "write", fake_write)
    monkeypatch.setattr(evolution, "grade", lambda problems, texts: [marks[t] for t in texts])
    monkeypatch.setattr(evolution, "learn", lambda model, tok, pairs, *rest: learned.append(pairs) or real(model, tok, pairs, *rest))
    lot = [{"prompt": p} for p in tries]
    for frontier in (False, True):
        model = tiny()
        ancestor = [p.detach().clone() for p in model.parameters()]
        individuals = [{"control": control, "lr": 1e-3, "temperature": heat, "weights": [w.clone() for w in ancestor]} for control, heat in ((False, 0.7), (True, 0.9))]
        curriculum = {"def f(x):": lot[0], "def m(n):": lot[2]}
        generation(model, tok, individuals, ancestor, [lot, lot], [{"prompt": "def h(s):"}], 3, 8, "cpu", 4, 64, frontier=frontier, curriculum=curriculum, guided=True)
        assert list(curriculum) == ["def g(a, b):"]  # réussi parfois : il entre ; toujours ou jamais : il sort
        evolved, control = individuals
        assert evolved["right"] == control["right"] == 5 / 9 and control["moved"] is None
        assert any(m.any() for m in evolved["moved"])
        assert all(torch.allclose(m.float(), w - a, rtol=1e-2, atol=1e-6) for m, w, a in zip(evolved["moved"], evolved["weights"], ancestor))
    assert heats == [0.7, 0.9] * 2
    every, hesitant = [("def f(x):", "\n    return 1")] * 3 + [("def g(a, b):", "\n    return a")] * 2, [("def g(a, b):", "\n    return a")]
    assert learned == [every, every, hesitant, hesitant]
    assert [ind["learned"] for ind in individuals] == [1, 1]


def test_jugement_en_deux_temps(tok, monkeypatch):
    """Les deux premiers problèmes du jugement (le lot éclair) pour tous, puis le reste pour ceux qui ne sont pas
    coupés : l'individu qui évolue et fait plus de 5 points de moins que l'ancêtre au lot éclair meurt sans second
    temps, pas le témoin ; les notes couvrent tout le lot."""
    model = tiny()
    ancestor = [p.detach().clone() for p in model.parameters()]
    individuals = [{"control": control, "lr": 1e-3, "temperature": 1.0, "weights": [w.clone() for w in ancestor]} for control in (False, False, True)]
    judge, calls = [{"prompt": f"def h{i}(s):"} for i in range(4)], []
    # vies (rien de juste), lot éclair (trois individus puis l'ancêtre), second temps (les deux restants puis l'ancêtre)
    answers = [[0.0, 0.0]] * 3 + [[0.0, 0.0, 1.0, 1.0, 0.0, 0.2, 0.5, 0.5], [1.0, 1.0, 0.5, 0.5, 0.0, 0.0]]

    def fake(problems, texts):
        calls.append(problems)
        return answers[len(calls) - 1]

    monkeypatch.setattr(evolution, "grade", fake)
    reference, _ = generation(model, tok, individuals, ancestor, [[{"prompt": "def f(x):"}]] * 3, judge, 2, 8, "cpu", 4, 64, flash=2, cut=5)
    assert calls[3] == judge[:2] * 4 and calls[4] == judge[2:] * 3
    assert [ind["cut"] for ind in individuals] == [True, False, False] and [ind["flash"] for ind in individuals] == pytest.approx([0.0, 1.0, 0.1])
    assert [ind["score"] for ind in individuals] + [reference] == pytest.approx([0.0, 1.0, 0.3, 0.25])  # le coupé garde sa note éclair


def test_lots_au_curriculum():
    pool = [{"prompt": f"def f{i}():"} for i in range(40)]
    for curriculum, share in (({}, 0.5), ({p["prompt"]: p for p in pool[:3]}, 0.0)):  # rien de connu, ou part nulle : le tirage d'avant
        assert draw_lot(pool, 8, curriculum, share, random.Random(3)) == random.Random(3).sample(pool, 8)
    lot = draw_lot(pool, 8, {p["prompt"]: p for p in pool[:3]}, 0.5, random.Random(3))
    assert len({p["prompt"] for p in lot}) == 8 and all(p in lot[:3] for p in pool[:3])  # toute la frontière connue (3 places sur 4), sans doublon
    edge = {p["prompt"]: p for p in pool[:20]}
    assert all(p in pool[:20] for p in draw_lot(pool, 8, edge, 0.5, random.Random(3))[:4])  # la moitié du lot vient de la frontière


def test_enfant_guide_et_sigma_par_tableau():
    a, b = [torch.full((40, 50), 1.0 + i) for i in range(24)], [torch.full((40, 50), -1.0 - i) for i in range(24)]
    guide = [torch.randn(40, 50).bfloat16() for _ in range(24)]
    assert all(torch.equal(w, v) for w, v in zip(child(a, b, 0.01, 5), child(a, b, 0.01, 5, 1.0, (guide, guide))))  # α = 1 : bruit pur, comme avant
    kid = child(a, b, 0.01, 5, 0.0, (guide, None))  # α = 0 : tout le bruit le long de ce qu'a appris le parent a ; b n'a rien appris
    for w, x, y, d in zip(kid, a, b, guide):
        if (w * x).sum() > 0:  # tableau venu de a
            assert abs(F.cosine_similarity((w - x).flatten(), d.float().flatten(), dim=0)) > 0.999
        else:  # venu de b : bruit pur, 1 % de la valeur efficace
            assert abs((w - y).pow(2).mean().sqrt() / y.pow(2).mean().sqrt() - 0.01) < 0.002
    sigmas = [0.0, 0.01] * 12
    for w, x, y, s in zip(child(a, b, sigmas, 5), a, b, sigmas):  # un σ par tableau
        assert (torch.equal(w, x) or torch.equal(w, y)) == (s == 0)


def test_groupes_de_couches():
    model = tiny()  # deux blocs
    names, groups = [name for name, _ in model.named_parameters()], layer_groups(model, 2)
    assert len(groups) == len(list(model.parameters())) == 24
    assert all(g == int("layers.1." in name) for name, g in zip(names, groups) if "layers." in name)
    assert (groups[0], groups[-1]) == (0, 1)  # les plongements rejoignent le premier groupe, la normalisation finale le dernier
    assert set(layer_groups(model, 1)) == {0}


def test_coupes_embryons_et_genes_auto_adaptes():
    """Le coupé meurt d'abord, malgré sa note ; chaque place reçoit trois embryons, faits un à un et notés d'un coup, et
    seul le meilleur vit ; ses gènes viennent d'un parent, chacun un peu modifié, α plafonné à 1. Il reste toujours deux
    survivants."""

    def individual(i, score, cut=False):
        return {"control": False, "lr": 1e-5, "temperature": 0.8, "sigmas": [0.01, 0.02], "alpha": 0.9, "score": score, "cut": cut, "weights": [torch.full((3, 4), float(i)) for _ in range(4)]}

    individuals, made = [individual(0, 0.9, cut=True)] + [individual(i, i / 10) for i in range(1, 6)], []

    def trial(weights):
        assert not isinstance(weights, list)  # un générateur : un embryon en mémoire à la fois
        made.extend([w.clone() for w in kid] for kid in weights)
        return [float(sum(w.sum() for w in kid)) for kid in made]

    births = reproduce(individuals, 2, random.Random(0), ("lr", "temperature", "sigmas", "alpha"), [0, 0, 1, 1], 3, trial)
    assert [place for place, _, _ in births] == [0, 1] and len(made) == 6  # le coupé, puis le moins bien jugé des autres
    notes = [float(sum(w.sum() for w in kid)) for kid in made]
    for j, (place, a, b) in enumerate(births):
        kid, best = individuals[place], max(range(3 * j, 3 * j + 3), key=notes.__getitem__)
        assert a != b and {a, b} <= {2, 3, 4, 5} and all(torch.equal(w, v) for w, v in zip(kid["weights"], made[best]))
        assert round(kid["lr"] / 1e-5, 9) in (0.8, 1.25) and round(kid["temperature"] / 0.8, 9) in (0.8, 1.25)
        assert round(kid["sigmas"][0] / 0.01, 9) in (0.8, 1.25) and round(kid["sigmas"][1] / 0.02, 9) in (0.8, 1.25)
        assert kid["alpha"] in (pytest.approx(0.72), 1.0)  # 0,9 × 1,25 plafonné à 1
    assert len(reproduce([individual(i, 0.5, cut=True) for i in range(6)], 2, random.Random(1))) == 4  # tous coupés : deux survivent


def test_nombre_de_conteneurs(monkeypatch):
    """Un paquet de programmes par conteneur, tous lancés à la fois."""
    sizes, problems = [], [{"prompt": "def f():", "tests": [("f()", "1")]}] * 400
    for count, expected in ((6, [67] * 5 + [65]), (12, [34] * 11 + [26])):
        together = threading.Barrier(count, timeout=5)  # chaque conteneur attend tous les autres

        def fake(programs, timeout):
            together.wait()
            sizes.append(len(programs))
            return [None] * len(programs)

        monkeypatch.setattr(evolution, "run_outputs", fake)
        monkeypatch.setattr(evolution, "CONTAINERS", count)
        sizes.clear()
        assert grade(problems, ["\n    return 1"] * 400) == [0.0] * 400
        assert sorted(sizes, reverse=True) == expected  # un paquet par conteneur


def test_notation_d_une_valeur_predite(tmp_path, monkeypatch):
    """Prédire : la valeur écrite, évaluée, face à la valeur rendue (même égalité que les autres tâches) ; la fonction
    n'est pas dans le programme, recopier l'appel ne rapporte rien."""
    monkeypatch.setattr(evolution, "run_outputs", lambda programs, timeout: local_outputs(programs, timeout, folder=str(tmp_path)))
    problem = {"task": "predire", "prompt": "def double(x):\n    return x * 2\n\n>>> double(2)\n", "tests": [("double(2)", "4")]}
    assert grade([problem] * 5, ["4", "4.0", "5", "double(2)", "'4'"]) == [1.0, 1.0, 0.0, 0.0, 0.0]


def test_longueur_d_ecriture_par_tache(monkeypatch):
    """Une valeur à prédire s'écrit en 48 tokens et se coupe à sa première ligne ; les autres tâches, en `max_new`
    tokens ; un appel à write par longueur, et les textes reviennent dans l'ordre des problèmes."""
    calls = []

    def fake_write(model, tok, prompts, max_new, device, batch, dtype=torch.float32, temperature=0.0):
        calls.append((prompts, max_new, temperature))
        return [f"{p} ({max_new})\n>>> suite" for p in prompts]

    monkeypatch.setattr(evolution, "write", fake_write)
    problems = [{"task": "predire", "prompt": "a"}, {"task": "ecrire", "prompt": "b"}, {"prompt": "c"}, {"task": "predire", "prompt": "d"}]
    assert write_problems(None, None, problems, 128, "cpu", 4, temperature=0.7) == ["a (48)", "b (128)\n>>> suite", "c (128)\n>>> suite", "d (48)"]
    assert calls == [(["a", "d"], 48, 0.7), (["b", "c"], 128, 0.7)]


def test_problemes_tires_par_fonction_entiere(tmp_path):
    """Tâches de corpus/taches.py : celles d'une fonction restent ensemble au tirage, et la mise à part emporte toute
    sa fonction ; fonctions de corpus/voir.py : le tirage d'avant (une fonction, un problème), corps d'auteur = solution."""
    tasks = []
    for name in ("alpha", "beta", "gamma", "delta"):
        body = f"\n    return {name!r}\n"
        tasks += [{"task": task, "name": name, "head": f"def {name}():", "body": body, "prompt": f"{task} {name}", "tests": [[f"{name}()", repr(name)]], "solution": body} for task in ("ecrire", "predire")]
    path = tmp_path / "taches.jsonl"
    path.write_text("".join(json.dumps(t) + "\n" for t in tasks))
    problems = load_problems(str(path), None, 3)
    assert sorted(p["prompt"] for p in problems) == sorted(t["prompt"] for t in tasks) and problems != tasks
    assert all(problems[i]["body"] == problems[i + 1]["body"] for i in range(0, 8, 2))  # les tâches d'une fonction se suivent
    held, rest = set_aside(problems, 1)  # un seul problème mis à part : toute sa fonction quitte les problèmes vécus
    assert len(rest) == 6 and held[0]["name"] not in {p["name"] for p in rest}
    assert len(load_problems(str(path), 3, 3)) == 3  # `count` problèmes
    old = [{"name": f"f{i}", "head": f"def f{i}(x):", "body": ["    y = x", f"    return y + {i}"], "samples": [{"call": f"f{i}({j})", "value": str(i + j)} for j in range(4)]} for i in range(6)]
    old.append(dict(old[0], name="court", body=["    return x"]))  # une seule ligne : pas un problème
    path = tmp_path / "fonctions.jsonl"
    path.write_text("".join(json.dumps(f) + "\n" for f in old))
    problems = load_problems(str(path), None, 3)
    assert [p["name"] for p in problems] == [f["name"] for f in random.Random(3).sample(old[:6], 6)]
    assert all(p["body"] == p["solution"] == "\n    y = x\n    return y + " + p["name"][1:] + "\n" and p["head"] == f"def {p['name']}(x):" for p in problems)


def test_fin_du_document_apprise(tok):
    """Avec `eos`, la loss porte aussi sur la fin du document (EOS) après le corps : le modèle apprend à s'arrêter."""
    model, (prompt, body) = tiny(), ("def one():", "\n    return 1")
    head = [tok.bos_token_id] + tok(prompt, add_special_tokens=False).input_ids
    tail = tok(body, add_special_tokens=False).input_ids + [tok.eos_token_id]
    with torch.no_grad():
        logits = model(torch.tensor([head + tail])).logits[0, len(head) - 1 : -1]
    assert abs(learn(model, tok, [(prompt, body)], 0.0, "cpu", 64, eos=True) - F.cross_entropy(logits, torch.tensor(tail)).item()) < 1e-4
    assert abs(learn(model, tok, [(prompt, body)], 0.0, "cpu", 64) - F.cross_entropy(logits[:-1], torch.tensor(tail[:-1])).item()) < 1e-4


def test_essais_nettoyes_et_rejeu(tok, monkeypatch):
    """Nettoyés, les essais appris perdent leurs blancs de fin (deux essais justes qui ne diffèrent que par eux n'en
    font plus qu'un à la frontière) et la fin du document est apprise après eux ; au rejeu, des fonctions d'auteur
    entières (tête et corps) de son lot, `replay` par essai appris, chacune une fois, lues depuis le début du document."""
    tries = {"def f(x):": ["\n    return 1\n\n", "\n    return 1  ", "\n    pass"]}
    marks = {"\n    return 1\n\n": 1.0, "\n    return 1  ": 1.0, "\n    pass": 0.0, "\n    return 0": 0.25}
    learned = []

    def fake_write(model, tok, prompts, max_new, device, batch, dtype=torch.float32, temperature=0.0):
        return [tries.get(p, ["\n    pass"] * 3)[i % 3] if temperature else "\n    return 0" for i, p in enumerate(prompts)]

    monkeypatch.setattr(evolution, "write", fake_write)
    monkeypatch.setattr(evolution, "grade", lambda problems, texts: [marks[t] for t in texts])
    monkeypatch.setattr(evolution, "learn", lambda model, tok, pairs, lr, device, tokens, dtype, eos: learned.append((pairs, eos)))
    lot = [
        {"task": "ecrire", "prompt": "def f(x):", "head": "def f(x):", "body": "\n    return 1\n"},
        {"task": "ecrire", "prompt": "def g(x):", "head": "def g(x):", "body": "\n    return 2\n"},
        {"task": "completer", "prompt": "def g(x):\n    y = 2", "head": "def g(x):", "body": "\n    return 2\n"},
    ]
    for clean, replay in ((False, 0), (True, 2), (True, 1)):
        model = tiny()
        ancestor = [p.detach().clone() for p in model.parameters()]
        individuals = [{"control": False, "lr": 1e-3, "temperature": 1.0, "weights": [w.clone() for w in ancestor]}]
        generation(model, tok, individuals, ancestor, [lot], lot[:1], 3, 8, "cpu", 4, 64, frontier=True, clean=clean, replay=replay, rng=random.Random(0))
    assert learned[0] == ([("def f(x):", "\n    return 1\n\n"), ("def f(x):", "\n    return 1  ")], False)  # tels qu'écrits
    pairs, eos = learned[1]
    assert eos and pairs[0] == ("def f(x):", "\n    return 1") and individuals[0]["learned"] == 1  # un seul essai, nettoyé
    assert sorted(pairs[1:]) == [("", "def f(x):\n    return 1\n"), ("", "def g(x):\n    return 2\n")]  # 2 × 1, chacune une fois
    assert len(learned[2][0]) == 1 + 1  # 1 × 1 : une seule des deux fonctions du lot


def test_banc_de_garde(monkeypatch):
    """Garde : chaque jeu de poids écrit les problèmes MBPP+ (énoncé sans ses blancs de fin, glouton, 384 tokens) ;
    programmes de trainer/banc_code.py, notés en un passage ; une note par jeu de poids."""
    written, ran = [], []

    def fake_write(model, tok, prompts, max_new, device, batch, dtype=torch.float32):
        written.append((prompts, max_new))
        return ["\n    return 1"] * len(prompts)

    monkeypatch.setattr(evolution, "write", fake_write)
    monkeypatch.setattr(evolution, "run_programs", lambda programs: ran.append(programs) or [True, False, True, True])
    model = tiny()
    items = [{"prompt": 'def f(x):\n    """Un."""\n', "head": "import math\n", "test": "assert f(0) == 1"}, {"prompt": "def g():\n", "head": "", "test": "assert g() == 2"}]
    weights = [p.detach().clone() for p in model.parameters()]
    assert bench(model, None, [weights, weights], items, "cpu", 4) == [0.5, 1.0]
    assert written == [(['def f(x):\n    """Un."""', "def g():"], 384)] * 2 and len(ran) == 1
    assert ran[0][:2] == ['import math\ndef f(x):\n    """Un."""\n    return 1\n\nassert f(0) == 1', "def g():\n    return 1\n\nassert g() == 2"]


def test_niches_tour_a_tour():
    """Mode niches : les tâches tour à tour selon la place (deux lignées par tâche pour huit places) ; sans niches,
    aucune. Un enfant prend la niche de la place qu'il occupe, quels que soient ses parents."""
    assert [niche(i, True) for i in range(8)] == list(TASKS) * 2 == ["ecrire", "completer", "corriger", "predire"] * 2
    assert niche(3, False) is None
    individuals = [{"control": False, "niche": niche(i, True), "lr": 1e-5, "temperature": 0.8, "sigmas": [0.0], "alpha": 1.0, "score": score, "weights": [torch.full((3,), float(i))]} for i, score in enumerate([0.3, 0.1, 0.25, 0.05, 0.2, 0.35])]
    births = reproduce(individuals, 2, random.Random(0))
    assert sorted(place for place, _, _ in births) == [1, 3]
    assert [ind["niche"] for ind in individuals] == ["ecrire", "completer", "corriger", "predire", "ecrire", "completer"]


def test_lots_restreints_a_la_niche():
    """Le lot d'une niche, frontière comprise, ne vient que des problèmes de sa tâche ; sans tâche, le tirage d'avant."""
    pool = [{"prompt": f"def f{i}():", "task": TASKS[i % 4]} for i in range(80)]
    curriculum = {p["prompt"]: p for p in pool[:12]}  # frontière connue : trois problèmes par tâche
    assert draw_lot(pool, 8, curriculum, 0.5, random.Random(3), None) == draw_lot(pool, 8, curriculum, 0.5, random.Random(3))
    for task in TASKS:
        lot = draw_lot(pool, 8, curriculum, 0.5, random.Random(3), task)
        assert len({p["prompt"] for p in lot}) == 8 and all(p["task"] == task for p in lot)
        assert all(p in lot[:3] for p in pool[:12] if p["task"] == task)  # toute la frontière de sa tâche, rien de celle des autres


def test_une_generation_sans_evolue_note_par_tache(tok, monkeypatch):
    """Huit lignées témoins en niches, aucun individu qui évolue : chacune vit les problèmes de sa niche, et le
    jugement, mêlé, donne sa note par tâche (progrès dans sa niche, transfert aux autres) et celle de l'ancêtre."""
    model = tiny()
    ancestor = [p.detach().clone() for p in model.parameters()]
    individuals = [{"control": True, "niche": niche(i, True), "lr": 1e-3, "temperature": 1.0, "weights": [w.clone() for w in ancestor]} for i in range(8)]
    pool = [{"prompt": f"def f{i}(x):", "task": TASKS[i % 4]} for i in range(40)]
    lots = [draw_lot(pool, 2, {}, 0.0, random.Random(i), ind["niche"]) for i, ind in enumerate(individuals)]
    judge = [{"prompt": f"def h{i}(s):", "task": TASKS[i % 4]} for i in range(8)]  # deux problèmes par tâche
    lived = []

    def fake(problems, texts):
        if problems[0]["prompt"].startswith("def f"):  # une vie : rien de juste
            lived.append({p["task"] for p in problems})
            return [0.0] * len(texts)
        return [(i % len(judge)) / 8 + (i // len(judge)) / 100 for i in range(len(texts))]  # jugement : 8 lignées puis l'ancêtre

    monkeypatch.setattr(evolution, "grade", fake)
    reference, reference_tasks = generation(model, tok, individuals, ancestor, lots, judge, 2, 8, "cpu", 4, 64)
    assert lived == [{ind["niche"]} for ind in individuals]  # chacune vit sa niche seule
    for j, ind in enumerate(individuals):
        assert ind["score"] == pytest.approx(sum(i / 8 for i in range(8)) / 8 + j / 100)
        assert ind["tasks"] == pytest.approx({t: (k + k + 4) / 16 + j / 100 for k, t in enumerate(TASKS)})  # problèmes k et k + 4
        assert all(torch.equal(w, a) for w, a in zip(ind["weights"], ancestor))  # rien de juste : rien appris
    assert reference == pytest.approx(sum(i / 8 for i in range(8)) / 8 + 0.08) and reference_tasks == pytest.approx({t: (2 * k + 4) / 16 + 0.08 for k, t in enumerate(TASKS)})
    assert by_task([{"task": "predire"}, {}, {"task": "predire"}], [1.0, 0.5, 0.0]) == {"predire": 0.5, "ecrire": 0.5}


def ligne_de_journal():
    """Une ligne du journal (.jsonl) : deux individus qui évoluent (l'un n'a rien appris), un témoin, la garde."""
    def individual(control, score, loss, tasks):
        return {"control": control, "niche": None, "lr": 5e-6, "temperature": 0.8, "sigmas": [0.01, 0.02], "alpha": 0.5, "score": score, "tasks": tasks, "flash": None, "cut": False, "right": 0.25, "learned": 3, "loss": loss}

    return {
        "generation": 2, "minutes": 30.5, "ancestor": 0.2, "ancestor_tasks": {"ecrire": 0.1, "predire": 0.3},
        "individuals": [individual(False, 0.4, 0.3, {"ecrire": 0.5, "predire": 0.3}), individual(False, 0.3, None, {"ecrire": 0.2}), individual(True, 0.25, 0.1, {})],
        "guard": {"ancestor": 0.11, "best": 0.09, "niches": {"ecrire": 0.08}}, "births": [[1, 0, 2]],
    }


def test_mesures_mlflow_d_une_generation():
    """Noms de population_s1, notes en %, note par tâche, gènes, garde ; pas de loss pour qui n'a rien appris."""
    m = row_metrics(ligne_de_journal())
    assert m["evolved_mean"] == pytest.approx(35) and m["controls_mean"] == pytest.approx(25) and m["gap_evolved_controls"] == pytest.approx(10)
    assert (m["evolved_min"], m["evolved_max"], m["ancestor"], m["minutes"], m["births"]) == pytest.approx((30, 40, 20, 30.5, 1))
    assert m["right_share_evolved"] == m["right_share_controls"] == pytest.approx(25) and m["learn_loss_evolved_mean"] == pytest.approx(0.3)
    assert (m["score_slot0"], m["score_slot0_ecrire"], m["score_slot0_predire"], m["score_slot1_ecrire"], m["ancestor_predire"]) == pytest.approx((40, 50, 30, 20, 30))
    assert (m["lr_slot2"], m["temperature_slot0"], m["alpha_slot1"], m["sigma_slot0_g1"], m["learned_slot2"], m["right_slot1"]) == pytest.approx((5e-6, 0.8, 0.5, 0.02, 3, 25))
    assert "learn_loss_slot1" not in m and m["learn_loss_slot2"] == pytest.approx(0.1)
    assert (m["guard_ancestor"], m["guard_best"], m["guard_ecrire"]) == pytest.approx((11, 9, 8)) and "guard_niches" not in m
    seul = row_metrics({**ligne_de_journal(), "individuals": ligne_de_journal()["individuals"][2:]})  # témoins seuls : ni moyenne des évolués ni écart
    assert "evolved_mean" not in seul and "gap_evolved_controls" not in seul and seul["controls_mean"] == pytest.approx(25)


def test_suivi_mlflow_local_sans_reseau(tmp_path, monkeypatch):
    """Un run par série sur un magasin local (file:) : nom, paramètres, étiquettes, mesures par génération."""
    from mlflow.tracking import MlflowClient

    uri = f"file:{tmp_path}/mlruns"
    monkeypatch.setenv("MINIMIND_MLFLOW_URI", uri)
    assert tracker("", "rien", {}, {}) is None  # sans expérience : pas de suivi
    mlflow = tracker("essai-evolution", "serie", {"lot": 6, "niches": 1}, {"git_commit": "abc", "fichiers": "out/evolution/serie.jsonl"})
    for step in (0, 1):
        track(mlflow, "log_metrics", row_metrics(ligne_de_journal()), step=step)
    track(mlflow, "end_run")
    client = MlflowClient(tracking_uri=uri)
    (run,) = client.search_runs([client.get_experiment_by_name("essai-evolution").experiment_id])
    assert run.info.run_name == "serie" and run.info.status == "FINISHED" and run.data.params == {"lot": "6", "niches": "1"}
    assert run.data.tags["git_commit"] == "abc" and run.data.tags["fichiers"] == "out/evolution/serie.jsonl"
    history = client.get_metric_history(run.info.run_id, "evolved_mean")
    assert [h.step for h in history] == [0, 1] and [h.value for h in history] == pytest.approx([35, 35])


def test_le_suivi_n_interrompt_jamais_le_calcul(capsys, monkeypatch):
    """Serveur muet au démarrage : pas de suivi, l'erreur est dite ; en cours de série : la mesure est perdue et dite."""
    import mlflow

    def down(*args, **kwargs):
        raise ConnectionError("serveur muet")

    monkeypatch.setattr(mlflow, "set_experiment", down)
    assert tracker("essai", "serie", {}, {}) is None
    assert "MLflow indisponible au démarrage (ConnectionError : serveur muet)" in capsys.readouterr().out

    class Muet:
        log_metrics = staticmethod(down)

    track(Muet(), "log_metrics", {"a": 1.0}, step=0)  # ne lève rien
    assert "MLflow indisponible (log_metrics : ConnectionError : serveur muet)" in capsys.readouterr().out
    track(None, "log_metrics", {"a": 1.0})  # sans suivi : rien
