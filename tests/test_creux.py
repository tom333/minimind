"""Le creux (model/creux.py, études 65 et 66) : noyau C d'AdamW exact (processeur) ; sur la carte (copies et flux CUDA),
départ identique au dense, gradients exacts, produits int8 aussi précis que ceux du cœur, apprentissage avec la mise à
jour en fond, blocs compilés identiques, routeur insensible au recalcul ; recalcul et loss par tranches exacts
(processeur)."""

import numpy as np
import pytest
import torch

from model.creux import Creux, _Experts, _ExpertsInt8, adamw_requant, compile_blocks
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

carte = pytest.mark.skipif(not torch.cuda.is_available(), reason="le creux demande une carte")


def test_adamw_c_exact():
    """Noyau C des experts (verrou de Python rendu) : AdamW et copie int8 identiques au bit près au calcul float32
    IEEE opération par opération (numpy ; la racine carrée de PyTorch 2.14 sur processeur s'en écarte d'un ulp sur
    ~17 % des éléments), sur trois pas, avec une ligne nulle (échelle plancher) et des lignes en nombre quelconque."""
    f = np.float32
    torch.manual_seed(0)
    for rows, cols in [(37, 1024), (29, 1632)]:
        p = torch.randn(rows, cols) * 0.02
        p[3] = 0
        m, v = torch.zeros(rows, cols, dtype=torch.bfloat16), torch.zeros(rows, cols, dtype=torch.bfloat16)
        q, s = torch.empty(rows, cols, dtype=torch.int8), torch.empty(rows, 1)
        rp = p.numpy().copy()
        for t in range(1, 4):
            g = (torch.randn(rows, cols) * 10.0**-t).bfloat16()
            g[3] = 0
            gf, m_before, v_before = g.float().numpy(), m.float().numpy(), v.float().numpy()
            decay, step, bc2 = 1 - 6e-4 * 0.1, 6e-4 / (1 - 0.9**t), (1 - 0.95**t) ** 0.5
            adamw_requant(p, g, m, v, q, s, decay, step, bc2, 3)
            m32, v32 = m_before * f(0.9) + gf * f(1 - 0.9), v_before * f(0.95) + gf * gf * f(1 - 0.95)
            rp = rp * f(decay) + (-f(step) * m32) / (np.sqrt(v32) / f(bc2) + f(1e-8))
            scale = np.maximum(np.abs(rp).max(1, keepdims=True), f(1e-12)) / f(127)
            assert np.array_equal(p.numpy(), rp)
            assert torch.equal(m, torch.from_numpy(m32).bfloat16()) and torch.equal(v, torch.from_numpy(v32).bfloat16())
            assert np.array_equal(s.numpy(), scale)
            assert np.array_equal(q.numpy(), np.clip(np.rint(rp / scale), -127, 127).astype(np.int8))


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
    for p in layer.master:  # poids quelconques, requantifiés (pas à lr nul) puis envoyés sur la carte
        p.copy_(torch.randn_like(p) * 0.1)
    creux._cpu_update(0, 0.0)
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


def ecarts_int8():
    """Écarts relatifs au bfloat16 de la sortie, du gradient d'entrée et des gradients gate/up et down, aux formes
    réelles (d 1 024, demi-FFN 1 632) : produits int8 des experts (étude 66), puis FFN int8 du cœur (model/int8.py,
    mode all, fiche 31) sur les mêmes poids et les mêmes entrées. Lu aussi par docs/etudes/scripts/66/precision_int8.py."""
    from model.int8 import _Linear

    torch.manual_seed(0)
    model = MiniMindForCausalLM(MiniMindConfig(hidden_size=1024, num_hidden_layers=1, vocab_size=128, int8="")).cuda()
    creux = Creux(model, 4, threads=1)
    layer = creux.layers[0]
    for p in layer.master:
        p.copy_(torch.randn_like(p) * 0.02)
    creux._cpu_update(0, 0.0)
    creux._upload()
    creux.stream.synchronize()
    xb = torch.randn(4, 256, 1024, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(4, 256, 1024, device="cuda", dtype=torch.bfloat16)

    def experts(fn):
        x = xb.clone().requires_grad_()
        y = fn.apply(x, layer)
        y.backward(dy)
        creux.stream.synchronize()
        return [y.float(), x.grad.float(), *(b.float().clone() for b in layer.grads[creux.buf])]

    def ffn(linear):  # le FFN du cœur sur les poids de l'expert 0
        wgu, wd = (w[0].float().requires_grad_() for w in layer.weights())
        x = xb[0].clone().requires_grad_()
        gu = linear(x, wgu)
        g, u = gu.chunk(2, dim=-1)
        y = linear(torch.nn.functional.silu(g) * u, wd)
        y.backward(dy[0])
        return [y.float(), x.grad.float(), wgu.grad.float(), wd.grad.float()]

    def rel(a, b):
        return ((a - b).norm() / b.norm()).item()

    got = [rel(a, b) for a, b in zip(experts(_ExpertsInt8), experts(_Experts))]
    core = [rel(a, b) for a, b in zip(ffn(lambda x, w: _Linear.apply(x, w, "all", 127, False, None)),
                                      ffn(lambda x, w: x.bfloat16() @ w.bfloat16().t()))]
    return got, core


@carte
def test_experts_int8_aussi_precis_que_le_coeur():
    """Levier 2 de l'étude 66 : chaque écart des experts int8 au plus 1,25 fois celui du cœur int8 (choix.txt, 17:06)."""
    got, core = ecarts_int8()
    assert all(g <= 1.25 * c for g, c in zip(got, core)), (got, core)


@carte
@pytest.mark.parametrize("int8", [False, True])
def test_apprend_et_finit_la_mise_a_jour_en_fond(int8):
    model = tiny()
    model.model.recompute, model.loss_chunk = 2, 16
    creux = Creux(model, 4, threads=1, int8=int8)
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


@carte
def test_blocs_compiles_identiques():
    """Levier 3 (étude 66) : blocs entiers compilés (couche d'experts hors des graphes) contre attention et FFN compilés
    seuls, le montage de P2a ; mêmes loss et gradients (cœur, expert) à 2 % près, blocs recalculés. Un seul expert :
    avec plusieurs, un token presque à égalité entre deux experts change de choix au moindre écart numérique (top-1),
    quelle que soit la compilation (9 décembre : 1 token sur 64)."""
    results = []
    for mode in ("modules", "blocs"):
        torch._dynamo.reset()
        model = tiny()
        model.model.recompute, model.loss_chunk = 2, 16
        creux = Creux(model, 1, threads=1)
        torch.manual_seed(5)
        for layer in creux.layers:  # down non nul : l'expert compte dans la sortie
            layer.q[1].copy_(torch.randint(-127, 128, layer.q[1].shape, dtype=torch.int8))
            layer.s[1].fill_(1e-3)
        if mode == "blocs":
            compile_blocks(model)
        else:
            for block in model.model.layers:
                block.self_attn.compile()
                block.mlp.compile()
        x = torch.randint(0, 128, (2, 32), device="cuda", generator=torch.Generator("cuda").manual_seed(0))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            res = model(x, labels=x)
        (res.loss + res.aux_loss).backward()
        creux.stream.synchronize()
        grads = {n: p.grad.float().clone() for n, p in model.named_parameters() if p.grad is not None}
        for i, layer in enumerate(creux.layers):
            grads |= {f"experts{i}.{k}": b.float().clone() for k, b in enumerate(layer.grads[creux.buf])}
        results.append((res.loss.item(), grads))
    (l0, g0), (l1, g1) = results
    assert abs(l1 - l0) < 0.02 * abs(l0)
    assert g0.keys() == g1.keys()
    assert all((g1[k] - g0[k]).norm() <= 0.02 * g0[k].norm() + 1e-6 for k in g0)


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
