"""Le creux (model/creux.py, étude 65) sur un modèle minuscule : départ identique au dense, gradients exacts,
apprentissage, mise à jour en retard d'un pas (ces trois-là demandent une carte : copies et flux CUDA) ; recalcul des
activations et loss par tranches exacts (processeur)."""

import pytest
import torch

from model.creux import Creux, _Experts, _requant
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

carte = pytest.mark.skipif(not torch.cuda.is_available(), reason="le creux demande une carte")


def tiny(device="cuda"):
    torch.manual_seed(0)
    config = MiniMindConfig(hidden_size=64, num_hidden_layers=2, vocab_size=128, int8="")
    return MiniMindForCausalLM(config).to(device)


@carte
def test_depart_identique_au_dense():
    model = tiny()
    x = torch.randint(0, 128, (2, 32), device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        before = model(x).logits.float()
        Creux(model, 4, threads=1)
        after = model(x).logits.float()
    assert torch.equal(before, after)  # down nul : les experts n'ajoutent rien au départ


@carte
def test_gradients_des_experts():
    model = tiny()
    creux = Creux(model, 4, threads=1)
    layer = creux.layers[0]
    torch.manual_seed(1)
    for k, p in enumerate(layer.master):  # poids quelconques, requantifiés puis envoyés sur la carte
        p.copy_(torch.randn_like(p) * 0.1)
        _requant(p, *layer.staged[k])
    creux._upload()
    creux.stream.synchronize()
    xb = torch.randn(4, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn(4, 8, 64, device="cuda", dtype=torch.bfloat16)
    _Experts.apply(xb, layer).backward(dy)
    creux.stream.synchronize()
    wgu, wd = (w.float().requires_grad_() for w in layer.weights())
    x = xb.detach().float().requires_grad_()
    g, u = torch.bmm(x, wgu.transpose(1, 2)).chunk(2, dim=-1)
    torch.bmm(torch.nn.functional.silu(g) * u, wd.transpose(1, 2)).backward(dy.float())
    sent = [buf.cuda().float().view_as(w) for buf, w in zip(layer.grads[creux.buf], (wgu, wd))]
    for got, want in [(xb.grad.float(), x.grad), (sent[0], wgu.grad), (sent[1], wd.grad)]:
        assert (got - want).norm() / want.norm() < 0.02  # écart de l'arrondi bfloat16


@carte
def test_apprend_et_finit_la_mise_a_jour_en_fond():
    model = tiny()
    model.model.recompute, model.loss_chunk = 2, 16
    creux = Creux(model, 4, threads=1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(0, 128, (4, 32), device="cuda")
    start = [p.clone() for p in creux.layers[0].master]
    losses = []
    for _ in range(30):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            res = model(x, labels=x)
        (res.loss + res.aux_loss).backward()
        opt.step()
        opt.zero_grad()
        creux.update(1e-2)
        losses.append(res.loss.item())
    assert creux.t == 30 and creux.job is not None  # le dernier pas tourne encore sur le processeur
    creux.flush()
    assert creux.job is None
    assert losses[-1] < losses[0] - 0.5
    assert not torch.equal(start[1], creux.layers[0].master[1])  # down a quitté zéro
    stats = creux.stats()
    assert 0 <= stats["creux_surnombre"] <= 1 and stats["creux_charge_max"] >= 1


def test_recalcul_et_tranches_exacts():
    """Recalcul des activations et loss par tranches : mêmes loss et gradients que le calcul d'un bloc."""
    results = []
    for recompute, chunk in [(0, 0), (2, 24)]:
        model = tiny("cpu")
        model.model.recompute, model.loss_chunk = recompute, chunk
        x = torch.randint(0, 128, (2, 40), generator=torch.Generator().manual_seed(0))
        loss = model(x, labels=x).loss
        loss.backward()
        results.append((loss.detach(), [p.grad.clone() for p in model.parameters()]))
    (l0, g0), (l1, g1) = results
    assert torch.allclose(l0, l1, atol=1e-5)
    assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(g0, g1))


@carte
def test_routeur_meme_gradient_avec_recalcul():
    """La loss d'équilibre et la porte donnent au routeur le même gradient, blocs recalculés ou non."""
    grads = []
    for recompute in (0, 2):
        model = tiny()
        model.model.recompute = recompute
        creux = Creux(model, 4, threads=1)
        for layer in creux.layers:  # down non nul : la porte reçoit un gradient
            layer.q[1].copy_(torch.randint(-127, 128, layer.q[1].shape, dtype=torch.int8))
            layer.s[1].fill_(1e-3)
        x = torch.randint(0, 128, (2, 32), device="cuda", generator=torch.Generator("cuda").manual_seed(0))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            res = model(x, labels=x)
        (res.loss + res.aux_loss).backward()
        creux.stream.synchronize()
        grads.append(torch.cat([layer.mem_router.grad.flatten() for layer in creux.layers]))
    assert grads[0].abs().sum() > 0
    assert torch.allclose(grads[0], grads[1], rtol=1e-3, atol=1e-6)
