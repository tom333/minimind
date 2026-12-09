"""Le 2 Md creux (étude 65) : des experts par bloc, tenus en mémoire centrale, à côté du FFN partagé.

Creux(model, ...) donne à chaque bloc un `memory` : un routeur top-1 envoie chaque token vers un expert SwiGLU
(1 024 × 1 632, un demi-FFN), dans la limite d'une capacité ; la sortie de l'expert, multipliée par sa probabilité,
s'ajoute à celle du FFN du bloc. Les poids des experts vivent sur le processeur (maîtres float32, m et v en bfloat16) ;
la carte n'en garde qu'une copie int8 par ligne. Les gradients partent vers la mémoire centrale pendant la passe
arrière ; AdamW tourne sur le processeur pendant la mise à jour suivante (un pas de retard) ; les poids int8 neufs
reviennent sur la carte entre deux mises à jour, si bien qu'un recalcul voit les mêmes poids que l'aller.
Un seul micro-lot par mise à jour : les gradients des experts ne se cumulent pas. Règles : docs/etudes/scripts/65.
"""

import ctypes
import functools
import hashlib
import os
import subprocess
import weakref
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn as nn
import torch.nn.functional as F

from .int8 import _operand, _qmm

B1, B2 = 0.9, 0.95
BF16 = torch.bfloat16


@functools.cache
def _kernel():
    """adamw_requant de creux_adamw.c, compilé au premier usage dans ~/.cache/minimind (dossier privé ; nom tiré du
    source et des options de compilation)."""
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "creux_adamw.c")
    flags = ["-O3", "-march=native", "-ffp-contract=off", "-fno-math-errno", "-fopenmp", "-shared", "-fPIC"]
    with open(src, "rb") as f:
        digest = hashlib.sha1(f.read() + " ".join(flags).encode()).hexdigest()[:12]
    cache = os.path.join(os.path.expanduser("~"), ".cache", "minimind")
    os.makedirs(cache, mode=0o700, exist_ok=True)
    lib = os.path.join(cache, f"creux_adamw_{digest}.so")
    if not os.path.exists(lib):
        tmp = f"{lib}.{os.getpid()}"
        subprocess.run(["gcc", *flags, src, "-o", tmp], check=True)
        os.replace(tmp, lib)
    fn = ctypes.CDLL(lib).adamw_requant  # CDLL : le verrou de Python est rendu pendant l'appel
    fn.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int64] * 2 + [ctypes.c_float] * 3 + [ctypes.c_double] * 2 + [ctypes.c_int]
    fn.restype = None
    return fn


def adamw_requant(p, g, m, v, q, s, decay, step, bc2_sqrt, threads):
    """AdamW en place (maître p float32 ; gradient g, m et v en bfloat16), puis copie int8 de p par ligne dans q et s.
    Formes et types vérifiés avant l'appel : le noyau C écrit à l'aveugle."""
    tensors = (p, g, m, v, q, s)
    if not all(t.device.type == "cpu" and t.is_contiguous() for t in tensors):
        raise ValueError("adamw_requant : tenseurs contigus en mémoire centrale attendus")
    if [t.dtype for t in tensors] != [torch.float32, BF16, BF16, BF16, torch.int8, torch.float32]:
        raise ValueError(f"adamw_requant : types {[t.dtype for t in tensors]}")
    if p.dim() != 2 or not g.shape == m.shape == v.shape == q.shape == p.shape or s.numel() != p.size(0):
        raise ValueError(f"adamw_requant : formes {[tuple(t.shape) for t in tensors]}")
    if threads < 1:
        raise ValueError(f"adamw_requant : {threads} fils")
    _kernel()(*(t.data_ptr() for t in tensors), p.size(0), p.size(1), decay, step, bc2_sqrt, B1, B2, threads)


def _pinned(shape, dtype):
    """Mémoire centrale épinglée à la taille exacte : les copies avec la carte se font sans bloquer le processeur.
    Désenregistrée quand le tenseur disparaît : sinon le creux suivant du même processus, alloué à la même adresse, ne
    peut plus l'enregistrer."""
    t = torch.zeros(shape, dtype=dtype)
    cudart = torch.cuda.cudart()
    err = cudart.cudaHostRegister(t.data_ptr(), t.numel() * t.element_size(), 0)
    assert err == cudart.cudaError.success, f"cudaHostRegister : {err}"
    weakref.finalize(t, cudart.cudaHostUnregister, t.data_ptr()).atexit = False  # à la sortie, tout est rendu
    return t


class _Experts(torch.autograd.Function):
    """Tous les experts d'un bloc en produits groupés ; au retour, les gradients des poids partent vers la mémoire centrale."""

    @staticmethod
    def forward(ctx, xb, layer):  # xb [E, capacité, d] en bfloat16
        wgu, wd = layer.weights()
        gu = torch.bmm(xb, wgu.transpose(1, 2))
        g, u = gu.chunk(2, dim=-1)
        ctx.save_for_backward(xb, gu)
        ctx.layer = layer
        return torch.bmm(F.silu(g) * u, wd.transpose(1, 2))

    @staticmethod
    def backward(ctx, dy):
        xb, gu = ctx.saved_tensors
        wgu, wd = ctx.layer.weights()
        g, u = gu.chunk(2, dim=-1)
        sg = torch.sigmoid(g)
        act = g * sg
        dh = torch.bmm(dy, wd)
        dgu = torch.cat([dh * u * sg * (1 + g * (1 - sg)), dh * act], dim=-1)
        ctx.layer.send_grads(torch.bmm(dgu.transpose(1, 2), xb), torch.bmm(dy.transpose(1, 2), act * u))
        return torch.bmm(dgu, wgu), None


def _rows(t, stochastic):
    """t [..., k] arrondi en int8 par ligne le long de k (dimension sommée) : (q [lignes, k], s [lignes])."""
    return _operand(t.reshape(-1, t.size(-1)), True, stochastic, 127, False)


def _cols(t, stochastic):
    """t [n, k] arrondi par colonne (somme sur n) : (q [k, n], s [k]), rangé pour _qmm."""
    return _operand(t, False, stochastic, 127, False)


class _ExpertsInt8(torch.autograd.Function):
    """_Experts sur les cœurs tensoriels entiers, comme le cœur (model/int8.py, mode all, fiche 31). Les poids sont déjà
    en int8 sur la carte, arrondis par ligne le long de la dimension sommée : l'aller les prend tels quels. Au retour,
    l'échelle de chaque ligne passe du côté du gradient (dy · diag(s) · q, comme pour les poids ternaires) ; les
    gradients des poids, sommés sur les tokens, s'arrondissent par colonne. Gradients arrondis au hasard."""

    @staticmethod
    def forward(ctx, xb, layer):  # xb [E, capacité, d] en bfloat16
        E, cap, _ = xb.shape
        (qgu, sgu), (qd, sd) = layer.int8_weights()
        x = _rows(xb, False)
        gu = torch.stack([_qmm(_slice(x, e, cap), (qgu[e], sgu[e]), BF16) for e in range(E)])
        g, u = gu.chunk(2, dim=-1)
        a = _rows(F.silu(g) * u, False)
        ctx.save_for_backward(xb, gu)
        ctx.layer = layer
        return torch.stack([_qmm(_slice(a, e, cap), (qd[e], sd[e]), BF16) for e in range(E)])

    @staticmethod
    def backward(ctx, dy):
        xb, gu = ctx.saved_tensors
        E, cap, d = xb.shape
        (qgu, sgu), (qd, sd) = ctx.layer.int8_weights()
        g, u = gu.chunk(2, dim=-1)
        sg = torch.sigmoid(g)
        act = g * sg
        dyq, ones_h = _rows(dy * sd[:, None, :], True), sd.new_ones(qd.size(2))
        qd_t = qd.transpose(1, 2).contiguous()  # [E, h, d] : somme sur d
        dh = torch.stack([_qmm(_slice(dyq, e, cap), (qd_t[e], ones_h), BF16) for e in range(E)])
        dgu = torch.cat([dh * u * sg * (1 + g * (1 - sg)), dh * act], dim=-1)
        dgq, ones_d = _rows(dgu * sgu[:, None, :], True), sgu.new_ones(d)
        qgu_t = qgu.transpose(1, 2).contiguous()  # [E, d, 2h] : somme sur 2h
        dx = torch.stack([_qmm(_slice(dgq, e, cap), (qgu_t[e], ones_d), BF16) for e in range(E)])
        h_out = act * u
        ctx.layer.send_grads(
            torch.stack([_qmm(_cols(dgu[e], True), _cols(xb[e], False), BF16) for e in range(E)]),
            torch.stack([_qmm(_cols(dy[e], True), _cols(h_out[e], False), BF16) for e in range(E)]),
        )
        return dx, None


def _slice(qs, e, cap):
    """Lignes de l'expert e dans un opérande arrondi par ligne (q, s)."""
    return qs[0][e * cap : (e + 1) * cap], qs[1][e * cap : (e + 1) * cap]


class _AuxLoss(torch.autograd.Function):
    """Rend x tel quel et donne au retour un gradient 1 à la loss d'équilibre : elle passe par le graphe du bloc. Gardée
    en attribut, elle retiendrait le graphe recalculé de chaque bloc jusqu'à la fin du retour (le 9 décembre : ~0,3 Gio
    par bloc, la carte débordait au 8e). Le gradient 1 suppose une loss ni divisée ni mise à l'échelle : un seul
    micro-lot, bf16 sans GradScaler, ce qu'imposent les gardes de train_pretrain.py."""

    @staticmethod
    def forward(ctx, x, aux):
        ctx.dtype = aux.dtype
        return x

    @staticmethod
    def backward(ctx, grad):
        return grad, torch.ones((), dtype=ctx.dtype, device=grad.device)


class CreuxLayer(nn.Module):
    """Experts d'un bloc. Seul le routeur est un paramètre du modèle (nommé mem_ : AdamW du cœur, sans decay)."""

    def __init__(self, ffn, n_experts, ctrl, capacity, alpha, noise):
        super().__init__()
        d, h = ffn.gate_proj.in_features, ffn.gate_proj.out_features // 2
        dev = ffn.gate_proj.weight.device
        self.n_experts, self.d, self.h, self.capacity, self.alpha = n_experts, d, h, capacity, alpha
        self.ctrl = ctrl
        self.mem_router = nn.Parameter(torch.randn(n_experts, d, device=dev) * 0.02)
        gate, up = (w.weight.detach().float().cpu() for w in (ffn.gate_proj, ffn.up_proj))
        halves = [torch.cat([gate[i * h : (i + 1) * h], up[i * h : (i + 1) * h]]) for i in (0, 1)]
        gu = torch.cat([halves[2 * e // n_experts] for e in range(n_experts)])  # première moitié, puis la seconde
        gu += torch.randn_like(gu) * noise * gu.std()
        self.master = [gu, torch.zeros(n_experts * d, h)]  # down nul : au départ, le bloc calcule la Fusion
        self.m = [torch.zeros_like(p, dtype=BF16) for p in self.master]
        self.v = [torch.zeros_like(p, dtype=BF16) for p in self.master]
        self.grads = [[_pinned(p.shape, BF16) for p in self.master] for _ in range(2)]  # double tampon
        self.staged = [(_pinned(p.shape, torch.int8), _pinned((p.size(0), 1), torch.float32)) for p in self.master]
        self.q = [torch.empty(p.shape, dtype=torch.int8, device=dev) for p in self.master]
        self.s = [torch.empty(p.size(0), 1, device=dev) for p in self.master]
        self.ready, self.aux_loss, self.dropped, self.load = None, None, None, None

    def weights(self):
        E, d, h = self.n_experts, self.d, self.h
        return tuple(
            (q.to(BF16) * s.to(BF16)).view(shape)
            for q, s, shape in zip(self.q, self.s, ((E, 2 * h, d), (E, d, h)))
        )

    def int8_weights(self):
        """Copies int8 de la carte, par expert : (q [E, 2h, d], s [E, 2h]) puis (q [E, d, h], s [E, d])."""
        E, d, h = self.n_experts, self.d, self.h
        return tuple((q.view(shape), s.view(shape[:2])) for q, s, shape in zip(self.q, self.s, ((E, 2 * h, d), (E, d, h))))

    def send_grads(self, d_gu, d_d):
        stream = self.ctrl.stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for buf, g in zip(self.grads[self.ctrl.buf], (d_gu, d_d)):
                buf.copy_(g.view_as(buf), non_blocking=True)
                g.record_stream(stream)  # mémoire du gradient rendue à la carte une fois copiée

    @torch.compiler.disable  # hors des graphes compilés : copies, flux et événements CUDA (voir compile_blocks)
    def forward(self, x):
        torch.cuda.current_stream().wait_event(self.ready)  # poids neufs peut-être encore en route vers la carte
        shape, dtype, E = x.shape, x.dtype, self.n_experts
        x = x.reshape(-1, shape[-1])
        with torch.autocast("cuda", enabled=False):
            probs = (x.float() @ self.mem_router.t()).softmax(-1)
        gate, idx = probs.max(-1)
        onehot = F.one_hot(idx, E)
        aux = self.alpha * E * (onehot.float().mean(0) * probs.mean(0)).sum() if self.training else None  # Switch
        self.aux_loss = None if aux is None else aux.detach()  # pour le journal seulement
        cap = max(1, int(self.capacity * x.size(0) / E))
        pos = (onehot.cumsum(0) - 1).gather(1, idx[:, None]).squeeze(1)
        slot = torch.where(pos < cap, idx * cap + pos, E * cap)  # en surnombre : la ligne jetée
        self.dropped, self.load = (pos >= cap).float().mean().detach(), onehot.sum(0).detach()
        xb = x.new_zeros(E * cap + 1, x.size(1), dtype=BF16).index_copy(0, slot, x.to(BF16))[:-1]
        yb = (_ExpertsInt8 if self.ctrl.int8 else _Experts).apply(xb.view(E, cap, -1), self).reshape(E * cap, -1)
        y = (torch.cat([yb, yb.new_zeros(1, yb.size(1))])[slot] * gate[:, None].to(BF16)).view(shape).to(dtype)
        return y if aux is None else _AuxLoss.apply(y, aux)


def compile_blocks(model):
    """Compile chaque bloc entier, normes et résiduels compris (étude 66 : l'attention et le FFN seuls laissaient les
    normes en float32 hors compilation) ; la couche d'experts y fait une coupure de graphe."""
    for block in model.model.layers:
        block.compile()


class Creux:
    """Les experts de tous les blocs et leur mise à jour sur le processeur, un pas en retard."""

    def __init__(self, model, n_experts, weight_decay=0.1, capacity=1.25, alpha=0.01, noise=0.01, threads=4, int8=False):
        self.int8 = int8  # produits des experts en int8 (étude 66), sinon en bfloat16
        self.wd, self.threads, self.t, self.buf, self.job, self.uploaded = weight_decay, threads, 0, 0, None, None
        self.stream, self.pool = torch.cuda.Stream(), ThreadPoolExecutor(1)
        self.layers = []
        for block in model.model.layers:
            block.memory = CreuxLayer(block.mlp, n_experts, self, capacity, alpha, noise)
            self.layers.append(block.memory)
        self._cpu_update(0, 0.0)  # copie int8 des poids de départ (lr nul, m, v et gradients nuls : maîtres inchangés)
        self._upload()
        self.stream.synchronize()

    def numel(self):
        return sum(p.numel() for layer in self.layers for p in layer.master)

    def update(self, lr):
        """Fin d'une mise à jour, après le pas des optimiseurs du cœur ; lr : celui des experts à ce pas."""
        self.stream.synchronize()  # gradients de cette mise à jour arrivés en mémoire centrale
        self.finish()  # le pas précédent est appliqué : ses poids int8 partent vers la carte
        self.t += 1
        self.job = self.pool.submit(self._cpu_update, self.buf, lr)
        self.buf ^= 1

    def finish(self):
        if self.job is not None:
            self.job.result()
            self.job = None
            self._upload()

    def flush(self):
        """Fin d'entraînement : le dernier pas est appliqué et ses poids sont sur la carte."""
        self.stream.synchronize()
        self.finish()
        self.stream.synchronize()

    def _upload(self):
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for layer in self.layers:
                for dst, (q, s) in zip(zip(layer.q, layer.s), layer.staged):
                    dst[0].copy_(q, non_blocking=True)
                    dst[1].copy_(s, non_blocking=True)
                layer.ready = torch.cuda.Event()
                layer.ready.record(self.stream)
        self.uploaded = self.layers[-1].ready

    def _cpu_update(self, buf, lr):
        if self.uploaded is not None:
            self.uploaded.synchronize()  # les tampons int8 ont fini de partir vers la carte
        t = max(self.t, 1)
        decay, step, bc2 = 1 - lr * self.wd, lr / (1 - B1**t), (1 - B2**t) ** 0.5
        for layer in self.layers:
            for k, p in enumerate(layer.master):
                adamw_requant(p, layer.grads[buf][k], layer.m[k], layer.v[k], *layer.staged[k], decay, step, bc2,
                              self.threads)

    def stats(self):
        """Part des tokens en surnombre et charge de l'expert le plus demandé (rapportée à la moyenne), sur les blocs."""
        loads = torch.stack([layer.load.float() for layer in self.layers])
        return {
            "creux_surnombre": torch.stack([layer.dropped for layer in self.layers]).mean().item(),
            "creux_charge_max": (loads.max(1).values / loads.mean(1)).mean().item(),
        }

    def save(self, path):
        torch.save([layer.master for layer in self.layers], path)  # float32 tels quels : une copie bf16 coûterait 3,6 Go
