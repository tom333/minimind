"""Le 2 Md creux (étude 65) : des experts par bloc, tenus en mémoire centrale, à côté du FFN partagé.

Creux(model, ...) donne à chaque bloc un `memory` : un routeur top-1 envoie chaque token vers un expert SwiGLU
(1 024 × 1 632, un demi-FFN), dans la limite d'une capacité ; la sortie de l'expert, multipliée par sa probabilité,
s'ajoute à celle du FFN du bloc. Les poids des experts vivent sur le processeur (maîtres float32, m et v en bfloat16) ;
la carte n'en garde qu'une copie int8 par ligne. Les gradients partent vers la mémoire centrale pendant la passe
arrière ; AdamW tourne sur le processeur pendant la mise à jour suivante (un pas de retard) ; les poids int8 neufs
reviennent sur la carte entre deux mises à jour, si bien qu'un recalcul voit les mêmes poids que l'aller.
Un seul micro-lot par mise à jour : les gradients des experts ne se cumulent pas. Règles : docs/etudes/scripts/65.
"""

from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn as nn
import torch.nn.functional as F

B1, B2, EPS = 0.9, 0.95, 1e-8
BF16 = torch.bfloat16


@torch.compile(dynamic=False)
def _adamw(p, g, m, v, decay, step_size, bc2_sqrt):
    """AdamW en place : maître float32, gradient, m et v en bfloat16 (variante C10, fiche 64)."""
    gf = g.float()
    m32 = m.float() * B1 + gf * (1 - B1)
    v32 = v.float() * B2 + gf * gf * (1 - B2)
    p.mul_(decay).add_(-step_size * m32 / (v32.sqrt() / bc2_sqrt + EPS))
    m.copy_(m32.to(BF16))
    v.copy_(v32.to(BF16))


@torch.compile(dynamic=False)
def _requant(w, q, s):
    scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127
    q.copy_((w / scale).round().clamp(-127, 127).to(torch.int8))
    s.copy_(scale)


def _pinned(shape, dtype):
    """Mémoire centrale épinglée à la taille exacte : les copies avec la carte se font sans bloquer le processeur."""
    t = torch.zeros(shape, dtype=dtype)
    err = torch.cuda.cudart().cudaHostRegister(t.data_ptr(), t.numel() * t.element_size(), 0)
    assert err == torch.cuda.cudart().cudaError.success, f"cudaHostRegister : {err}"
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

    def send_grads(self, d_gu, d_d):
        stream = self.ctrl.stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for buf, g in zip(self.grads[self.ctrl.buf], (d_gu, d_d)):
                buf.copy_(g.view_as(buf), non_blocking=True)
                g.record_stream(stream)  # mémoire du gradient rendue à la carte une fois copiée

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
        yb = _Experts.apply(xb.view(E, cap, -1), self).reshape(E * cap, -1)
        y = (torch.cat([yb, yb.new_zeros(1, yb.size(1))])[slot] * gate[:, None].to(BF16)).view(shape).to(dtype)
        return y if aux is None else _AuxLoss.apply(y, aux)


class Creux:
    """Les experts de tous les blocs et leur mise à jour sur le processeur, un pas en retard."""

    def __init__(self, model, n_experts, weight_decay=0.1, capacity=1.25, alpha=0.01, noise=0.01, threads=4):
        torch.set_num_threads(threads)
        self.wd, self.t, self.buf, self.job, self.uploaded = weight_decay, 0, 0, None, None
        self.stream, self.pool = torch.cuda.Stream(), ThreadPoolExecutor(1)
        self.layers = []
        for block in model.model.layers:
            block.memory = CreuxLayer(block.mlp, n_experts, self, capacity, alpha, noise)
            self.layers.append(block.memory)
        self._cpu_update(0, 0.0)  # compile AdamW et la requantification ici, pas dans le fil (lr nul, m et v nuls)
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
        decay, step, bc2 = (torch.tensor(x) for x in (1 - lr * self.wd, lr / (1 - B1**t), (1 - B2**t) ** 0.5))
        for layer in self.layers:
            for k, p in enumerate(layer.master):
                _adamw(p, layer.grads[buf][k], layer.m[k], layer.v[k], decay, step, bc2)
                _requant(p, *layer.staged[k])

    def stats(self):
        """Part des tokens en surnombre et charge de l'expert le plus demandé (rapportée à la moyenne), sur les blocs."""
        loads = torch.stack([layer.load.float() for layer in self.layers])
        return {
            "creux_surnombre": torch.stack([layer.dropped for layer in self.layers]).mean().item(),
            "creux_charge_max": (loads.max(1).values / loads.mean(1)).mean().item(),
        }

    def save(self, path):
        torch.save([layer.master for layer in self.layers], path)  # float32 tels quels : une copie bf16 coûterait 3,6 Go
