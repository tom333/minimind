"""Propriétés du modèle qui doivent rester vraies quand on le modifie."""

import pytest
import torch

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from model.ternary import TernaryLinear

SMALL = dict(vocab_size=6400, hidden_size=64, num_hidden_layers=4)


def test_un_pas_donne_une_loss_finie():
    model = MiniMindForCausalLM(MiniMindConfig(**SMALL))
    x = torch.randint(0, 6400, (2, 32))
    out = model(x, labels=x)
    out.loss.backward()
    assert torch.isfinite(out.loss) and abs(out.loss.item() - 8.76) < 0.5  # hasard : ln(6400) = 8,76


def test_mod_les_deux_chemins_donnent_le_meme_resultat():
    """Mixture-of-Depths : le chemin rapide (entraînement) et le chemin causal (évaluation) coïncident
    quand ils retiennent les mêmes tokens."""
    torch.manual_seed(0)
    model = MiniMindForCausalLM(MiniMindConfig(mod_capacity=0.5, **SMALL)).float()
    block, length = model.model.layers[1], 40
    h = torch.randn(1, length, 64)
    pos = (model.model.freqs_cos[:length], model.model.freqs_sin[:length])
    with torch.no_grad():
        block.router.weight.normal_()
        kept = int((block.router(h).squeeze(-1) > 0).sum())
        block.mod_capacity = kept / length + 1e-6
        block.train()
        fast, _ = block(h, pos)
        block.eval()
        causal, _ = block(h, pos)
    assert 0 < kept < length and (fast - causal).abs().max() < 1e-4


def test_mod_ordre_sans_tri_identique_au_tri():
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        for length in (340, 768, 2048):
            score, k = torch.randn(4, length).to(dtype), length // 4
            top = score.topk(k, dim=1).indices
            target = torch.zeros_like(score).scatter(1, top, 1.0)
            rank = torch.arange(length, 0, -1, dtype=torch.float32)
            order = (target.float() * rank).topk(k, dim=1).indices
            assert (order == top.sort(dim=1).values).all()


def test_ternaire_lambda_zero_reproduit_le_modele_precis():
    torch.manual_seed(0)
    precise = MiniMindForCausalLM(MiniMindConfig(**SMALL))
    ternary = MiniMindForCausalLM(MiniMindConfig(ternary="row", **SMALL))
    ternary.load_state_dict(precise.state_dict())
    layers = [m for m in ternary.modules() if isinstance(m, TernaryLinear)]
    x = torch.randint(0, 6400, (1, 16))
    for m in layers:
        m.lam.fill_(0.0)
    assert (ternary(x).logits - precise(x).logits).abs().max() < 1e-5
    for m in layers:
        m.lam.fill_(1.0)
    assert (ternary(x).logits - precise(x).logits).abs().max() > 1e-3
    assert all(set(m.trits()[0].unique().tolist()) <= {-1.0, 0.0, 1.0} for m in layers)


def test_diffusion_masquee_loss_finie_et_reproductible():
    from trainer.diffusion import mdm_loss, set_causal

    model = MiniMindForCausalLM(MiniMindConfig(**SMALL))
    set_causal(model, False)
    x = torch.randint(30, 6400, (4, 32))
    a = mdm_loss(model, x, generator=torch.Generator().manual_seed(0))
    b = mdm_loss(model, x, generator=torch.Generator().manual_seed(0))
    assert torch.isfinite(a) and a.item() == b.item()


def test_ngrammes_ne_regardent_pas_le_futur():
    """Tables de n-grammes : changer un token ne modifie aucune sortie des positions précédentes."""
    torch.manual_seed(0)
    model = MiniMindForCausalLM(MiniMindConfig(ngram_orders=(2, 3, 4), ngram_rows=1024, ngram_dim=16, **SMALL)).eval()
    x = torch.randint(0, 6400, (2, 32))
    y = x.clone()
    y[:, 20] = (y[:, 20] + 1) % 6400
    with torch.no_grad():
        a, b = model(x).logits, model(y).logits
    assert (a[:, :20] - b[:, :20]).abs().max() < 1e-5 and (a[:, 20:] - b[:, 20:]).abs().max() > 1e-4


def test_heritage_par_regression_retrouve_le_parent():
    """Moindres carrés bloc par bloc : avec une tranche par bloc, on doit retrouver la matrice effacée du parent."""
    import copy

    from trainer.heritage_regression import fill_by_least_squares

    torch.manual_seed(0)
    parent = MiniMindForCausalLM(MiniMindConfig(**SMALL)).float().eval()
    layers = list(parent.model.layers)
    child = [copy.deepcopy(layer) for layer in layers]
    for layer in child:  # on efface ce que la régression doit retrouver
        layer.mlp.down_proj.weight.data.zero_()
    fill_by_least_squares(parent, child, list(range(len(layers) + 1)), torch.randint(0, 6400, (64, 48)), ridge=1e-9)
    for mine, ref in zip(child, layers):
        for a, b in ((mine.self_attn.o_proj, ref.self_attn.o_proj), (mine.mlp.down_proj, ref.mlp.down_proj)):
            assert (a.weight - b.weight).norm() / b.weight.norm() < 0.05


def test_grilles_3d_a_la_place_du_ffn():
    """Grilles 3D : le modèle tourne, et les grilles comme les projections qui choisissent où lire reçoivent un gradient."""
    torch.manual_seed(0)
    model = MiniMindForCausalLM(MiniMindConfig(grid_layers=(0, 1, 2, 3), grid_count=4, grid_features=4, grid_sizes=(4, 8), **SMALL))
    x = torch.randint(0, 6400, (2, 32))
    model(x, labels=x).loss.backward()
    grid_ffn = model.model.layers[0].mlp
    assert grid_ffn.mem_grids[0].grad.abs().sum() > 0 and grid_ffn.coords.weight.grad.abs().sum() > 0


def test_reduction_de_largeur_exacte_sans_perte():
    """Rotation du flux résiduel + poids des normalisations fondus dans les matrices : sans rien couper (même
    largeur, tous les neurones, tous les blocs), l'enfant calcule exactement la même chose que le parent."""
    from trainer.heritage_largeur import carve_width

    torch.manual_seed(0)
    config = MiniMindConfig(**SMALL)
    parent = MiniMindForCausalLM(config).float().eval()
    for layer in parent.model.layers:  # des normalisations non triviales, à fondre dans les matrices
        layer.input_layernorm.weight.data.uniform_(0.5, 1.5)
        layer.post_attention_layernorm.weight.data.uniform_(0.5, 1.5)
    x = torch.randint(0, 6400, (4, 40))
    keep = list(range(config.num_hidden_layers))
    state, _ = carve_width(parent, keep, config.hidden_size, config.intermediate_size, x, "cpu")
    child = MiniMindForCausalLM(config).float().eval()
    child.load_state_dict(state)
    with torch.no_grad():
        assert (child(x).logits - parent(x).logits).abs().max() < 1e-3


def test_boucle_portes_fermees_egale_au_modele_sans_boucle():
    """Boucle : premier passage grand ouvert, passages suivants fermés → même calcul que sans boucle ;
    avec la porte du second passage ouverte, le calcul change et les portes reçoivent un gradient."""
    torch.manual_seed(0)
    plain = MiniMindForCausalLM(MiniMindConfig(**SMALL)).float().eval()
    looped = MiniMindForCausalLM(MiniMindConfig(loop_layers=(1, 2), loop_count=2, **SMALL)).float().eval()
    missing, _ = looped.load_state_dict(plain.state_dict(), strict=False)
    assert all("loop_gates" in k for k in missing)
    x = torch.randint(0, 6400, (2, 32))
    with torch.no_grad():
        looped.model.loop_gates[0].bias.fill_(40.0)
        looped.model.loop_gates[1].bias.fill_(-40.0)
        assert (looped(x).logits - plain(x).logits).abs().max() < 1e-4
        looped.model.loop_gates[1].bias.fill_(0.0)
        assert (looped(x).logits - plain(x).logits).abs().max() > 1e-3
    looped.train()
    looped(x, labels=x).loss.backward()
    assert looped.model.loop_gates[1].bias.grad.abs().sum() > 0


def test_croissance_meme_fonction_et_gradient_dans_les_parties_ajoutees():
    """Agrandir un modèle en largeur et en profondeur (trainer/croissance.py) ne change pas ses scores, et le
    gradient atteint ce qui a été ajouté (sinon le modèle agrandi resterait le petit modèle)."""
    from trainer.croissance import grow

    torch.manual_seed(0)
    src = MiniMindConfig(vocab_size=500, hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    dst = MiniMindConfig(vocab_size=500, hidden_size=96, num_hidden_layers=3, num_attention_heads=6, num_key_value_heads=3)
    small, big = MiniMindForCausalLM(src).float().eval(), MiniMindForCausalLM(dst).float().eval()
    small.model.embed_tokens.weight.data.mul_(50)  # échelle d'un modèle entraîné : l'epsilon des normes ne pèse plus
    for layer in small.model.layers:  # des gains de norme non triviaux
        layer.input_layernorm.weight.data.uniform_(0.5, 1.5)
    big.load_state_dict(grow(small.state_dict(), src, dst))
    x = torch.randint(0, 500, (2, 24))
    with torch.no_grad():
        ref = small(x).logits
    out = big(x, labels=x)
    assert (out.logits - ref).abs().max() < 1e-4 * ref.abs().max()
    out.loss.backward()
    first = big.model.layers[0]
    assert first.self_attn.o_proj.weight.grad[:64, 64:].abs().sum() > 0  # têtes ajoutées → anciennes dimensions
    assert first.mlp.down_proj.weight.grad[64:].abs().sum() > 0  # anciens neurones → dimensions ajoutées
    assert big.model.layers[2].mlp.down_proj.weight.grad.abs().sum() > 0  # bloc ajouté


def test_int8_proche_du_calcul_precis_et_meme_gradient_en_moyenne():
    """Couche linéaire en entiers 8 bits (model/int8.py) : sortie et gradients proches du calcul en fp32 ; la
    génération token par token (moins de 17 lignes) passe par le chemin de secours."""
    from model.int8 import Int8Linear

    torch.manual_seed(0)
    cases = [(mode, 127, False, 0.999, 0.99) for mode in ("fwd", "fwd_dx", "all")]
    cases += [("all", 7, False, 0.98, 0.95), ("all", 7, True, 0.98, 0.95)]  # 4 bits, sans et avec rotation
    for mode, qmax, rotate, min_y, min_grad in cases:
        ref = torch.nn.Linear(64, 48, bias=False)
        q = torch.nn.Linear(64, 48, bias=False)
        q.load_state_dict(ref.state_dict())
        q.__class__, q.int_mode, q.int_qmax, q.int_rotate = Int8Linear, mode, qmax, rotate
        for rows in (40, 3):
            x = torch.randn(2, rows, 64, requires_grad=True)
            xq = x.detach().clone().requires_grad_()
            g = torch.randn(2, rows, 48)
            (ref(x) * g).sum().backward()
            yq = q(xq)
            yq += 0  # le bloc d'attention ajoute le résiduel sur place : la sortie ne doit pas être une vue
            (yq.float() * g).sum().backward()
            cos = lambda a, b: torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0)
            assert cos(yq.float(), ref(x)) > min_y, (mode, qmax, rotate)
            assert cos(xq.grad, x.grad) > min_grad and cos(q.weight.grad, ref.weight.grad) > min_grad, (mode, qmax, rotate)
            ref.weight.grad = q.weight.grad = None


def test_rotation_de_hadamard_ne_change_pas_les_produits():
    """(a·H)(b·H)ᵀ = a·bᵀ : la rotation appliquée avant l'arrondi en 4 bits est orthogonale."""
    from model.int8 import hadamard_rows

    torch.manual_seed(0)
    a, b = torch.randn(40, 384), torch.randn(24, 384)
    rotated = hadamard_rows(a).float() @ hadamard_rows(b).float().t()
    assert (rotated - a @ b.t()).abs().max() < 0.05 * (a @ b.t()).abs().max()  # bf16 : ~3 chiffres


def test_ternaire_en_entiers_proche_du_ternaire_precis():
    """Poids ternaires dont les produits passent par les entiers (model/int8.py, TernaryIntLinear) : sortie et gradients
    proches du ternaire calculé en fp32, sur 8 et sur 4 bits (le facteur ternaire reste exact, les activations non)."""
    from model.int8 import TernaryIntLinear, convert_to_int8
    from model.ternary import convert_to_ternary

    torch.manual_seed(0)
    cos = lambda a, b: torch.nn.functional.cosine_similarity(a.flatten().float(), b.flatten().float(), dim=0)
    for bits, min_y, min_grad in ((8, 0.999, 0.99), (4, 0.98, 0.95)):
        ref = convert_to_ternary(torch.nn.Sequential(torch.nn.Linear(64, 48, bias=False)), scale_mode="row")
        q = convert_to_ternary(torch.nn.Sequential(torch.nn.Linear(64, 48, bias=False)), scale_mode="row")
        q.load_state_dict(ref.state_dict())
        convert_to_int8(q, "all", bits=bits)
        assert type(q[0]) is TernaryIntLinear
        x = torch.randn(2, 40, 64, requires_grad=True)
        xq = x.detach().clone().requires_grad_()
        g = torch.randn(2, 40, 48)
        (ref(x) * g).sum().backward()
        yq = q(xq)
        (yq.float() * g).sum().backward()
        assert cos(yq, ref(x)) > min_y, bits
        assert cos(xq.grad, x.grad) > min_grad and cos(q[0].weight.grad, ref[0].weight.grad) > min_grad, bits


@pytest.mark.skipif(not torch.cuda.is_available(), reason="noyaux Triton : carte graphique nécessaire")
def test_noyaux_triton_int8_identiques_au_calcul_pytorch():
    """Arrondis par ligne et par colonne (transposée écrite directement) et produit avec remise à l'échelle intégrée
    (model/int8_triton.py) : mêmes échelles et même produit que le calcul composé d'opérations PyTorch."""
    from model.int8 import quantize
    from model.int8_triton import quant_cols_t, quant_rows, scaled_mm

    torch.manual_seed(0)
    x = torch.randn(300, 256, device="cuda", dtype=torch.bfloat16) * torch.rand(300, 1, device="cuda", dtype=torch.bfloat16)
    for qmax in (127, 7):
        q, s = quant_rows(x, qmax, False)
        q0, s0 = quantize(x, False, qmax)
        assert torch.equal(s, s0.view(-1)) and (q.int() - q0.int()).abs().max() <= 1 and (q != q0).float().mean() < 0.01
        qt, st = quant_cols_t(x, qmax, False)
        q1, s1 = quantize(x.t(), False, qmax)
        assert torch.equal(st, s1.view(-1)) and (qt.int() - q1.int()).abs().max() <= 1 and (qt != q1).float().mean() < 0.01
    a = torch.randint(-127, 128, (300, 256), device="cuda", dtype=torch.int8)
    b = torch.randint(-127, 128, (200, 256), device="cuda", dtype=torch.int8)
    sa, sb = torch.rand(300, device="cuda"), torch.rand(200, device="cuda")
    ref = (a.double() @ b.double().t()) * sa.double()[:, None] * sb.double()[None, :]
    assert ((scaled_mm(a, b, sa, sb, torch.float32).double() - ref).abs().max() / ref.abs().max()) < 1e-6



def test_combinaisons_d_experts():
    """Façons de combiner des experts (trainer/eval_experts.py) : des experts identiques donnent partout le même score ;
    avec un bon et un mauvais expert, les routages suivent le bon, et le mélange bayésien ne perd presque rien."""
    from trainer.eval_experts import combine

    torch.manual_seed(0)
    one = -torch.rand(1, 6, 50) * 3
    for name, value in combine(one.expand(3, -1, -1)).items():
        assert torch.allclose(value, one[0], atol=1e-5), name
    good, bad = -torch.rand(1, 6, 50), -torch.rand(1, 6, 50) - 2
    mixed = combine(torch.cat([bad, good]))
    assert torch.allclose(mixed["routage idéal"], good[0])
    assert torch.equal(mixed["routage causal"][:, 1:], good[0][:, 1:])  # au premier token, rien n'a encore été lu
    assert mixed["mélange bayésien"].sum() > good.sum() - 6 * 1.0  # au plus ~log(2) de perte par bloc
    assert mixed["moyenne"].mean() < good.mean()  # la moyenne simple paie le mauvais expert


def test_combineur_appris():
    """Combineur appris (trainer/eval_experts.py) : deux experts qui ne savent prédire que sur une moitié du
    vocabulaire chacun ; le petit FFN, qui lit leur état final, apprend à suivre celui qui sait et bat la moyenne."""
    from types import SimpleNamespace

    import torch.nn.functional as F

    from trainer.eval_experts import combine, gated, read, train_gate

    vocab = 16

    class Expert:  # sait que le token suivant est le token courant + 1, mais seulement sur sa moitié du vocabulaire
        def __init__(self, low):
            self.low, self.config = low, SimpleNamespace(hidden_size=vocab)

        def __call__(self, b):
            knows = ((b < vocab // 2) == self.low).unsqueeze(-1)
            logits = torch.where(knows, F.one_hot((b + 1) % vocab, vocab) * 8.0, torch.zeros(()))
            return SimpleNamespace(logits=logits, hidden_states=F.one_hot(b, vocab).float())

    torch.manual_seed(0)
    experts = [Expert(True), Expert(False)]
    blocks = (torch.randint(0, vocab, (1100, 1)) + torch.arange(12)) % vocab
    gate = train_gate(experts, blocks[:1000], "cpu", batch_size=4)
    test = blocks[1000:]
    true, states, _ = read(experts, test, "cpu")
    with torch.no_grad():
        learned = gated(gate, states, true)
    assert learned.mean() > combine(true)["moyenne"].mean() + 0.3


def test_fusion_des_poids(tmp_path):
    """Fusion (trainer/eval_experts.py) : « a.pth+b.pth » charge la moyenne des poids, en float32."""
    from trainer.eval_experts import load_weights

    torch.save({"w": torch.tensor([1.0, 3.0])}, tmp_path / "a.pth")
    torch.save({"w": torch.tensor([3.0, 5.0], dtype=torch.float16)}, tmp_path / "b.pth")
    assert torch.equal(load_weights(f"{tmp_path}/a.pth+{tmp_path}/b.pth")["w"], torch.tensor([2.0, 4.0]))
    assert torch.equal(load_weights(f"{tmp_path}/a.pth")["w"], torch.tensor([1.0, 3.0]))


def test_boucle_passages_variables():
    """Boucle à passages variables : au-delà des portes apprises, la dernière porte sert ; sans consigne, loop_count
    passages ; sous torch.compile, changer le nombre de passages recompile au lieu de garder l'ancien."""
    torch.manual_seed(0)
    config = MiniMindConfig(vocab_size=64, hidden_size=32, num_hidden_layers=4, num_attention_heads=4,
                            num_key_value_heads=2, loop_layers=(1, 2), loop_count=2)
    model = MiniMindForCausalLM(config).eval()
    ids = torch.randint(0, 64, (2, 10))
    logits = {}
    for passes in (1, 2, 5):
        model.model.loop_passes = passes
        logits[passes] = model(ids).logits
    assert not torch.allclose(logits[1], logits[2]) and not torch.allclose(logits[2], logits[5])
    model.model.loop_passes = None
    assert torch.allclose(model(ids).logits, logits[2])
    compiled = torch.compile(model, backend="eager")
    for passes in (1, 5, 1, 2):
        model.model.loop_passes = passes
        assert torch.allclose(compiled(ids).logits, logits[passes], atol=1e-5), passes


def test_banc_raisonnement():
    """Problèmes générés (corpus/raisonnement.py) : la réponse suit la solution ; prénoms de test hors entraînement."""
    import random

    from corpus.raisonnement import LANGS, make_problem, test_problems

    for lang in ("fr", "en"):
        for steps in (1, 5):
            problem, solution, answer = make_problem(random.Random(steps), steps, lang)
            lines = solution.splitlines()
            assert len(lines) == steps + 2 and lines[-1].endswith(str(answer))
            assert lines[-2].endswith(f"= {answer}.")
        test_text = " ".join(p for p, _, _ in test_problems(lang, 4, 20))
        assert not any(name in test_text.split() for name in LANGS[lang]["train_names"])


def test_filtres_expert_code():
    """Corpus de l'expert développement : licences permissives et vrai code seulement ; HTML de Stack Exchange → texte."""
    from corpus.code import held_out, keep
    from corpus.principes import best_answer, to_text

    code = "def f(x):\n    return x + 1\n" * 20
    assert keep(code, "mit") and not keep(code, "gpl-3.0")
    assert not keep("x = 1\n" * 100, "mit")  # ni fonction ni classe
    assert not keep("# auto-generated\n" + code, "apache-2.0")
    assert held_out("a/b") == held_out("a/b")
    html = "<p>Use <code>map</code>:</p><pre><code>xs = list(map(f, ys))\n</code></pre><ul><li>a &amp; b</li></ul>"
    assert to_text(html) == "Use `map`:\n\n```\nxs = list(map(f, ys))\n```\n- a & b"
    answers = [{"selected": False, "pm_score": 5, "text": "a"}, {"selected": True, "pm_score": 2, "text": "b"}]
    assert best_answer(answers)["text"] == "b" and best_answer([{"selected": False, "pm_score": 2, "text": "c"}]) is None


def test_boucle_sans_porte():
    """Boucle sans porte : chaque passage en plus change la prédiction (le modèle ne peut pas l'éteindre)."""
    torch.manual_seed(0)
    config = MiniMindConfig(vocab_size=64, hidden_size=32, num_hidden_layers=4, num_attention_heads=4,
                            num_key_value_heads=2, loop_layers=(1, 2), loop_count=2, loop_gated=False)
    model = MiniMindForCausalLM(config).eval()
    ids = torch.randint(0, 64, (2, 10))
    logits = []
    for passes in (1, 2, 3):
        model.model.loop_passes = passes
        logits.append(model(ids).logits)
    assert not torch.allclose(logits[0], logits[1]) and not torch.allclose(logits[1], logits[2])
    assert not any("loop_gates" in k for k in model.state_dict())  # aucune porte créée


def test_deep_cross_attention():
    """DeepCrossAttention : au départ, exactement le réseau résiduel d'origine (mêmes poids, mêmes sorties) ; ses poids
    reçoivent un gradient, changent la sortie quand ils bougent, et le modèle passe sous torch.compile."""
    torch.manual_seed(0)
    shape = dict(vocab_size=64, hidden_size=32, num_hidden_layers=5, num_attention_heads=4, num_key_value_heads=2)
    base = MiniMindForCausalLM(MiniMindConfig(**shape)).eval()
    dca = MiniMindForCausalLM(MiniMindConfig(**shape, dca_k=2)).eval()
    missing, unexpected = dca.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all("dca" in k for k in missing)
    ids = torch.randint(0, 64, (2, 12))
    assert torch.allclose(dca(ids).logits, base(ids).logits, atol=1e-5)
    dca.train()
    dca(ids, labels=ids).loss.backward()
    grads = [p.grad for n, p in dca.named_parameters() if "dca_" in n]
    assert grads and all(g is not None for g in grads) and any(g.abs().sum() > 0 for g in grads)
    with torch.no_grad():
        dca.model.dca[3][1].dca_b[0].zero_()  # les clés du bloc 3 ne lisent plus l'entrée (une échelle globale s'effacerait à la norme)
    dca.eval()
    out = dca(ids).logits
    assert not torch.allclose(out, base(ids).logits, atol=1e-4)
    assert torch.allclose(torch.compile(dca, backend="eager")(ids).logits, out, atol=1e-5)


def test_couture_cablage():
    """Couture (trainer/couture.py) : des experts identiques à la base redonnent exactement la base, quelles que soient
    les portes ; les deux sortes de couture alternent et la dernière ramène les experts dans la base ; seules les
    coutures reçoivent un gradient."""
    import copy

    import torch.nn.functional as F

    from trainer.couture import Stitched

    torch.manual_seed(0)
    shape = dict(vocab_size=64, hidden_size=32, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2)
    hub = MiniMindForCausalLM(MiniMindConfig(**shape)).eval()
    ids = torch.randint(0, 64, (2, 12))
    same = Stitched([hub, copy.deepcopy(hub), copy.deepcopy(hub)])
    assert [(j, s.into_hub) for j, s in same.stitches.items()] == [("4", True), ("2", False)]
    with torch.no_grad():
        for stitch in same.stitches.values():
            stitch.gate.weight.normal_()
        assert torch.allclose(same(ids).logits, hub(ids).logits, atol=1e-5)
    model = Stitched([hub] + [MiniMindForCausalLM(MiniMindConfig(**shape)) for _ in range(2)])
    out = model(ids)
    assert not torch.allclose(out.logits, hub(ids).logits, atol=1e-3)
    assert out.gates[2].shape == (2, 12, 32, 2) and out.gates[4].shape == (2, 12, 32, 3)
    F.cross_entropy(out.logits[:, :-1].reshape(-1, 64), ids[:, 1:].reshape(-1)).backward()
    assert all(p.grad is None for p in model.models.parameters())
    assert all(p.grad.abs().sum() > 0 for p in model.stitches.parameters())


def test_couture_apprend_a_suivre_le_bon_expert():
    """Couture : la base connaît une règle périmée (token suivant = token + 1) ; chaque expert, copie de la base, a
    appris la nouvelle règle de sa moitié du vocabulaire. Les coutures, seules entraînées, font retrouver à l'ensemble
    le niveau des experts routés, et les portes finales penchent vers l'expert de chaque moitié sans qu'on la leur dise."""
    import copy

    import torch.nn.functional as F

    from trainer.couture import Stitched, gate_shares, train

    torch.manual_seed(0)
    half, length = 16, 16

    def text(lang, n, step):  # moitié `lang` du vocabulaire ; token suivant = token + step
        return lang * half + (torch.randint(0, half, (n, 1)) + step * torch.arange(length)) % half

    def fit(model, batch):
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
        for _ in range(80):
            b = batch()
            loss = model(b, labels=b).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model.eval()

    def loss_of(model, b):
        with torch.no_grad():
            logits = model(b).logits[:, :-1]
        return F.cross_entropy(logits.reshape(-1, 2 * half), b[:, 1:].reshape(-1)).item()

    config = MiniMindConfig(vocab_size=2 * half, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    hub = fit(MiniMindForCausalLM(config), lambda: torch.cat([text(0, 16, 1), text(1, 16, 1)]))
    experts = []
    for lang, step in ((0, 3), (1, 5)):
        expert = copy.deepcopy(hub).train()
        expert.lm_head.weight.requires_grad_(False)  # même vocabulaire que la base : sa tête sait lire l'état de l'expert
        experts.append(fit(expert, lambda lang=lang, step=step: text(lang, 32, step)))
    model = Stitched([hub, *experts], every=1)
    test = torch.cat([text(0, 64, 3), text(1, 64, 5)])
    before = loss_of(model, test)
    train(model, torch.cat([text(0, 800, 3), text(1, 800, 5)])[torch.randperm(1600)], "cpu", lr=1e-2)
    after = loss_of(model, test)
    assert loss_of(hub, test) > 5 and after < 0.05 and after < before / 5
    groups = torch.arange(2).repeat_interleave(64).unsqueeze(1).expand(-1, length)
    last = gate_shares(model, test, groups, "cpu")[2]  # [moitié, (base, expert 0, expert 1)]
    assert last[0, 1] > last[0, 2] + 0.05 and last[1, 2] > last[1, 1] + 0.05


def test_pratiques_etiquettes():
    """Corpus « bonnes pratiques » (corpus/pratiques.py) : étiquettes d'un fichier par analyse statique, dans un ordre
    fixe ; pas d'étiquettes (None) pour un fichier que Python 3 ne sait pas lire."""
    from corpus.pratiques import header, practices

    short = 'def add(a: int, b: int) -> int:\n    """Somme de deux entiers."""\n    return a + b\n'
    assert practices(short) == ["fonctions courtes", "documenté", "typé"]
    lines = lambda n: "def f(x):\n" + "    x += 1\n" * (n - 1)  # une fonction de n lignes
    assert practices(lines(30)) == ["fonctions courtes"] and practices(lines(40)) == []
    ifs = lambda n: "def f(x):\n" + "    if x:\n        x -= 1\n" * n  # une fonction de n branchements
    assert practices(ifs(10)) == ["fonctions courtes"] and practices(ifs(11)) == []
    assert practices('print "x"\n') is None  # Python 2
    assert practices("def test_x():\n    assert True\n") == ["fonctions courtes", "tests"]
    assert practices("class T(unittest.TestCase):\n    pass\n") == ["tests"]
    assert header(["documenté", "typé"]) == "# pratiques : documenté ; typé\n" and header([]) == "# pratiques : aucune\n"


def test_pratiques_test_d_abord():
    """Paires « test d'abord » d'un dépôt (corpus/pratiques.py) : le test, une ligne de séparation, puis le module de
    même nom, peu importe le dossier ; entre deux modules de ce nom, celui dont le dossier ressemble le plus à celui
    du test. Sans test, pas de paire."""
    from corpus.pratiques import tdd_pairs

    test, module = "assert get() == 1\n\n", "def get():\n    return 1\n"
    pair = "# pratiques : test d'abord\nassert get() == 1\n# --- code testé : client.py ---\n" + module
    files = {"lib/aaa/client.py": "x = 0\n", "src/api/client.py": module, "tests/api/test_client.py": test}
    assert tdd_pairs(files) == [pair]
    assert tdd_pairs({"client_test.py": test, "client.py": module, "other.py": "x = 0\n"}) == [pair]
    assert tdd_pairs({"lib/aaa/client.py": "x = 0\n", "src/api/client.py": module}) == []


def test_paquets_loss_et_causalite():
    """Entraînement par paquets (patch_size=K) : chaque position lit la moyenne des embeddings de K tokens et sa sortie
    prédit les K tokens du paquet suivant. La loss rendue est celle calculée à la main à partir des logits ; avec
    patch_size=1, rien ne change, au bit près ; changer un token ne modifie aucune sortie des paquets précédents."""
    import torch.nn.functional as F

    torch.manual_seed(0)
    model = MiniMindForCausalLM(MiniMindConfig(**SMALL)).eval()
    x, size = torch.randint(0, 6400, (2, 32)), 4
    labels = x.clone()
    labels[0, 9] = -100  # une cible non comptée
    with torch.no_grad():
        out = model(x, labels=labels, patch_size=size)
        by_hand = [F.cross_entropy(out.logits[b, i], labels[b, (i + 1) * size + k])  # paquet i → tokens du paquet i+1
                   for b in range(2) for i in range(7) for k in range(size) if labels[b, (i + 1) * size + k] != -100]
        assert out.logits.shape == (2, 8, 6400) and len(by_hand) == 55
        assert abs(out.loss - torch.stack(by_hand).mean()) < 1e-5
        plain, same = model(x, labels=x), model(x, labels=x, patch_size=1)
        usual = F.cross_entropy(plain.logits[:, :-1].reshape(-1, 6400), x[:, 1:].reshape(-1))
        assert torch.equal(same.logits, plain.logits) and torch.equal(same.loss, plain.loss) and torch.equal(same.loss, usual)
        y = x.clone()
        y[:, 20] = (y[:, 20] + 1) % 6400  # un token du paquet 5 : les sorties des paquets 0 à 4 ne bougent pas
        other = model(y, patch_size=size).logits
    assert (out.logits[:, :5] - other[:, :5]).abs().max() < 1e-5 and (out.logits[:, 5:] - other[:, 5:]).abs().max() > 1e-4
    for refused in (dict(input_ids=x[:, :30]), dict(input_ids=x, use_cache=True)):  # longueur non multiple ; cache de génération
        with pytest.raises(AssertionError):
            model(patch_size=size, **refused)


def test_etendre_vocab():
    """trainer/etendre_vocab.py : les anciens tokens gardent leur ligne d'embedding ; un token ajouté (suite d'espaces)
    part de la moyenne des embeddings des tokens qui l'écrivaient avant ; la tête de sortie suit l'embedding."""
    import os

    from tokenizers import AddedToken
    from transformers import AutoTokenizer

    from trainer.etendre_vocab import extend

    folder = os.path.join(os.path.dirname(__file__), "..", "model")  # tokenizer d'origine de MiniMind, suivi par git
    base, extended = AutoTokenizer.from_pretrained(folder), AutoTokenizer.from_pretrained(folder)
    extended.add_tokens([AddedToken(" " * n, normalized=False) for n in (16, 13)])  # deux tokens chacune avant
    emb = torch.randn(len(base), 8)
    out = extend({"model.embed_tokens.weight": emb, "lm_head.weight": emb.clone(), "autre": torch.ones(1)}, base, extended)
    new = out["model.embed_tokens.weight"]
    assert new.shape == (len(base) + 2, 8) and torch.equal(new[: len(base)], emb) and torch.equal(out["lm_head.weight"], new)
    old_ids = base(" " * 13, add_special_tokens=False).input_ids
    assert len(old_ids) > 1 and torch.allclose(new[extended.convert_tokens_to_ids(" " * 13)], emb[old_ids].mean(0))
    assert torch.equal(out["autre"], torch.ones(1))


def test_grpo_tirage_et_perte():
    """Renforcement (trainer/grpo.py) : le tirage glouton avec cache redonne le décodage glouton sans cache ; un groupe
    où toutes les traces ont la même récompense n'apprend rien ; un pas de descente sur la perte rend plus probable la
    trace récompensée et moins probable l'autre."""
    import torch.nn.functional as F

    from trainer.eval_raisonnement import solve
    from trainer.grpo import advantages, policy_loss, sample

    torch.manual_seed(0)
    model = MiniMindForCausalLM(MiniMindConfig(**SMALL)).eval()
    prompt = torch.randint(0, 6400, (10,)).tolist()
    assert sample(model, prompt, 2, 6, 0.0, "cpu") == [solve(model, [prompt], 6, "cpu")[0]] * 2
    assert advantages([1.0, 1.0, 1.0]) is None
    adv = advantages([1.0, 0.0])
    assert adv[0] > 0 > adv[1]
    good, bad = prompt + [5, 6, 7], prompt + [8, 9, 10]

    def logp(seq):
        with torch.no_grad():
            logits = model(torch.tensor([seq])).logits[0, :-1]
        return -F.cross_entropy(logits[len(prompt) - 1 :], torch.tensor(seq[len(prompt) :]), reduction="sum").item()

    before = logp(good), logp(bad)
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    model.train()
    (policy_loss(model, [good, bad], [len(prompt)] * 2, adv, "cpu") / 6).backward()
    opt.step()
    model.eval()
    after = logp(good), logp(bad)
    assert after[0] > before[0] and after[1] < before[1]


def test_couture_melange_des_tetes():
    """Couture avec mélange des têtes (trainer/couture.py, mix_heads) : la sortie est une distribution normalisée ; au
    départ (porte à zéro), c'est la moyenne des distributions de la base et de l'expert, chacun lisant son propre état
    (sans coutures entre eux, les deux modèles lisent le texte comme s'ils étaient seuls) ; la porte reçoit un gradient."""
    import torch.nn.functional as F

    from trainer.couture import Stitched

    torch.manual_seed(0)
    shape = dict(vocab_size=64, hidden_size=32, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2)
    hub, expert = MiniMindForCausalLM(MiniMindConfig(**shape)).eval(), MiniMindForCausalLM(MiniMindConfig(**shape)).eval()
    model = Stitched([hub, expert], every=2, mix_heads=True)
    model.stitches.clear()  # sans coutures : chaque modèle lit seul
    ids = torch.randint(0, 64, (2, 12))
    out = model(ids)
    with torch.no_grad():
        mean = (hub(ids).logits.softmax(-1) + expert(ids).logits.softmax(-1)) / 2
    assert torch.allclose(out.logits.exp(), mean, atol=1e-5) and torch.allclose(out.logits.exp().sum(-1), torch.ones(2, 12), atol=1e-5)
    F.cross_entropy(out.logits[:, :-1].reshape(-1, 64), ids[:, 1:].reshape(-1)).backward()
    assert model.mix.weight.grad.abs().sum() > 0
