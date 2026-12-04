"""Tables de n-grammes à l'entrée : beaucoup de paramètres, presque aucun calcul par token."""
import torch
import torch.nn.functional as F
from torch import nn

from .config import MiniMindConfig


# -------------------------------------------------------------------------------------
# NgramEmbedding : chaque position reçoit un vecteur qui dépend de ses n derniers tokens
# -------------------------------------------------------------------------------------
# Idée : l'embedding classique ne connaît que le token courant ; les premiers blocs dépensent leur
# capacité à reconstruire le contexte immédiat (« de la », « il y a »). Ici ce contexte est LU dans une
# table : pour chaque ordre n (2, 3, 4…), les n derniers tokens sont hachés en un numéro de ligne.
#   → la table ajoute ordres × lignes × dim paramètres, pour le coût d'une lecture par ordre.
# Deux n-grammes différents peuvent tomber sur la même ligne (collision) : le modèle fait avec.
# Causal par construction : la position t ne lit que les tokens t, t-1, … (jamais le futur).
# Parenté : embeddings hachés (fastText), N-Grammer (Roy et al. 2022).
class NgramEmbedding(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.orders, self.rows = tuple(config.ngram_orders), config.ngram_rows
        # table externe (NgramTable, tenue par l'entraîneur) : le module ne garde que la projection
        self.external = getattr(config, "ngram_external", False)
        # nom en "mem_" : paramètre exclu de Muon et du weight decay (table à accès épars)
        if not self.external:
            self.mem_ngram = nn.Parameter(torch.randn(len(self.orders) * self.rows, config.ngram_dim) * 0.02)
        width = (len(self.orders) + len(getattr(config, "ngram_skips", ()))) * config.ngram_dim
        self.proj = nn.Linear(width, config.hidden_size, bias=False)
        # injection à la sortie : les mêmes vecteurs, ajoutés juste avant la normalisation finale (départ à zéro)
        self.proj_out = nn.Linear(width, config.hidden_size, bias=False) if getattr(config, "ngram_out", False) else None
        if self.proj_out is not None:
            nn.init.zeros_(self.proj_out.weight)

    def forward(self, input_ids, vec=None):
        if self.external:
            assert vec is not None, "table de n-grammes externe : passer ngram_vec (NgramTable.lookup)"
            return self.proj(vec)
        h, shifted, parts = input_ids.long(), input_ids.long(), []
        for n in range(2, max(self.orders) + 1):
            shifted = F.pad(shifted[:, :-1], (1, 0))  # token de la position t-(n-1) ; 0 avant le début
            h = (h * 1000003 + shifted * 7919 + n) % 2147483647  # hachage roulant des n derniers tokens
            if n in self.orders:
                parts.append(F.embedding(h % self.rows + self.orders.index(n) * self.rows, self.mem_ngram))
        return self.proj(torch.cat(parts, dim=-1))



# -------------------------------------------------------------------------------------
# NgramTable : une très grande table, tenue hors du modèle (course nanoGPT, tables de n-grammes hachées)
# -------------------------------------------------------------------------------------
# La table est lue avant le passage avant (ses vecteurs entrent dans le modèle comme une entrée qui demande un
# gradient), puis seules les lignes lues sont mises à jour après le passage arrière : Adam sans moment d'ordre 1,
# un second moment par ligne. Mémoire : la table et une valeur par ligne, ni gradient complet ni états par élément.
# Signe haché (±1 par n-gramme) : deux n-grammes qui partagent une ligne s'annulent en partie au lieu de s'ajouter.
class NgramTable:
    def __init__(self, orders, rows, dim, device, beta2=0.95, eps=1e-8, store=None, skips=()):
        # store : où vit la table (« cpu » : en RAM, seules les lignes lues passent sur la carte à chaque pas)
        # skips : n-grammes à trous, une table par écart k (le token t et le token t-k, sans ceux d'entre eux)
        self.orders, self.skips, self.rows, self.dim = tuple(orders), tuple(skips), rows, dim
        self.store = torch.device(store or device)
        n_tables = len(self.orders) + len(self.skips)
        self.table = torch.randn(n_tables * rows, dim, device=self.store) * 0.02
        self.v = torch.zeros(n_tables * rows, device=self.store)
        self.beta2, self.eps = beta2, eps

    def index(self, input_ids):
        """Lignes (une par ordre) et signes de chaque position : tenseurs [lot, longueur, ordres]."""
        h, shifted, idx, sign = input_ids.long(), input_ids.long(), [], []
        for n in range(2, max(self.orders) + 1):
            shifted = F.pad(shifted[:, :-1], (1, 0))
            h = (h * 1000003 + shifted * 7919 + n) % 2147483647  # même hachage roulant que NgramEmbedding
            if n in self.orders:
                idx.append(h % self.rows + self.orders.index(n) * self.rows)
                sign.append(1.0 - 2.0 * ((h // self.rows) % 2).float())
        for j, k in enumerate(self.skips):
            far = F.pad(input_ids.long()[:, :-k], (k, 0))  # token de la position t-k ; 0 avant le début
            h = (input_ids.long() * 1000003 + far * 7919 + 100 + k) % 2147483647
            idx.append(h % self.rows + (len(self.orders) + j) * self.rows)
            sign.append(1.0 - 2.0 * ((h // self.rows) % 2).float())
        return torch.stack(idx, -1), torch.stack(sign, -1)

    def lookup(self, idx, sign):
        rows = self.table[idx.to(self.store)].to(idx.device, non_blocking=True)
        return (rows * sign.unsqueeze(-1)).flatten(-2)  # [lot, longueur, ordres × dim]

    @torch.no_grad()
    def step(self, idx, sign, grad, lr, surprise=None):
        """surprise [lot, longueur] (facultatif) : chaque ligne avance d'un pas multiplié par la plus forte surprise
        des positions qui l'ont lue (écriture par la surprise : un événement mal prédit s'inscrit plus fort)."""
        g = (grad.float().view(*idx.shape, self.dim) * sign.unsqueeze(-1)).reshape(-1, self.dim)
        rows, inverse = idx.reshape(-1).unique(return_inverse=True)
        acc = torch.zeros(rows.numel(), self.dim, device=g.device).index_add_(0, inverse, g)
        scale = None
        if surprise is not None:
            per_pos = surprise.float().unsqueeze(-1).expand(idx.shape).reshape(-1)
            scale = torch.zeros(rows.numel(), device=g.device).scatter_reduce_(0, inverse, per_pos, "amax", include_self=False)
            scale = scale.to(self.store)
        rows, acc = rows.to(self.store), acc.to(self.store)  # agrégat calculé sur la carte, écrit là où vit la table
        g2, old = acc.pow(2).mean(1), self.v[rows]
        v = torch.where(old > 0, self.beta2 * old + (1 - self.beta2) * g2, g2)  # première lecture : pas de biais
        self.v[rows] = v
        update = acc / (v.sqrt().unsqueeze(1) + self.eps)
        if scale is not None:
            update = update * scale.unsqueeze(1)
        self.table.index_add_(0, rows, -lr * update)
