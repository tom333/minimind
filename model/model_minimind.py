import functools

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch import nn
from transformers import GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import MoeCausalLMOutputWithPast

from .attention import Attention, StaticKV, repeat_kv  # noqa: F401  (ré-exportés)
from .config import MiniMindConfig
from .feedforward import FeedForward, MOEFeedForward
from .grid import GridFFN
from .memory import MemoryLayer
from .ngram import NgramEmbedding
from .int8 import convert_to_int8
from .ternary import convert_to_ternary
from .norm import RMSNorm
from .rope import apply_rotary_pos_emb, precompute_freqs_cis  # noqa: F401

# =====================================================================================
# GUIDE DE LECTURE (annotations pédagogiques)
# -------------------------------------------------------------------------------------
# Ce fichier DÉFINIT l'architecture (le "plan"). Instancier MiniMindForCausalLM(config)
# donne un modèle aux poids ALÉATOIRES ; les poids utiles viennent de l'entraînement
# (trainer/*.py) ou d'un fichier .pth / .safetensors.
#
# Flux complet (≈ architecture Qwen3 / Llama 3) :
#
#   ids → Embedding → [ RMSNorm → Attention(Q,K,V + RoPE + masque causal + GQA) → +résiduel
#                       RMSNorm → FFN SwiGLU (ou MoE)                          → +résiduel ] × 8
#       → RMSNorm → lm_head → logits (un score par token du vocabulaire)
#   entraînement : cross_entropy(logits décalés d'une position, labels)
#   inférence    : boucle generate() + KV-cache + sampling (température, top-k, top-p)
#
# Répartition des 63.9M paramètres (config par défaut) :
#   embedding 4.9M (6400 × 768, partagé avec lm_head)
#   1 bloc    7.4M = attention 1.8M + MLP 5.6M   → × 8 blocs ≈ 59M
#
# Organisation du package model/ (dans l'ordre de lecture conseillé) :
#   config.py       MiniMindConfig : toutes les dimensions
#   norm.py         RMSNorm
#   rope.py         RoPE (+ YaRN) : positions par rotation de q/k
#   attention.py    Attention : Q/K/V, GQA, masque causal, KV-cache
#   feedforward.py  FeedForward SwiGLU + MOEFeedForward
#   model_minimind.py (ce fichier) : bloc Transformer, tronc, modèle complet, loss, generate
# Les autres scripts n'importent que ce fichier (MiniMindConfig, MiniMindForCausalLM) : il ré-exporte tout.
# =====================================================================================


# -------------------------------------------------------------------------------------
# Bloc Transformer : la brique répétée 8 fois
# -------------------------------------------------------------------------------------
#   h = h + Attention(RMSNorm(h))   → "communiquer" entre tokens
#   h = h + MLP(RMSNorm(h))         → "réfléchir" token par token
# - Connexion résiduelle (+ h) : chaque bloc AJOUTE une correction au lieu de remplacer
#   le vecteur → le signal (et le gradient) traverse les couches sans se dégrader.
# - Pre-norm (normaliser AVANT chaque sous-bloc) : standard moderne, plus stable que post-norm.
class MiniMindBlock(nn.Module):
    def __init__(self, layer_id: int, config: MiniMindConfig):
        super().__init__()
        self.self_attn = Attention(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        if layer_id in getattr(config, "grid_layers", ()):  # le savoir du bloc dans des grilles 3D, pas des matrices
            self.mlp = GridFFN(config)
        else:
            self.mlp = FeedForward(config) if not config.use_moe else MOEFeedForward(config)
        # couche mémoire optionnelle, en parallèle du FFN (même entrée normalisée, sortie ajoutée)
        self.memory = MemoryLayer(config) if layer_id in getattr(config, "memory_layers", ()) else None
        # Mixture-of-Depths : un bloc sur deux (les impairs) est « routé ». Le routeur donne une note par
        # token ; à l'entraînement les mod_capacity·S mieux notés traversent le bloc (formes fixes, donc
        # rapide), les autres gardent leur valeur. Une loss auxiliaire apprend au routeur à ce que
        # « note > 0 » prédise ce choix : à l'évaluation, la décision ne dépend plus du futur.
        self.mod_capacity = getattr(config, "mod_capacity", 0.0) if layer_id % 2 == 1 else 0.0
        self.mod_aux_coef = getattr(config, "mod_aux_coef", 0.01)
        self.mod_sort = getattr(config, "mod_sort", False)
        self.router = nn.Linear(config.hidden_size, 1, bias=False) if self.mod_capacity else None
        self.aux_loss = 0.0

    def forward(self, hidden_states, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None,
                value_embed=None):
        if self.router is None:
            return self.block(hidden_states, position_embeddings, past_key_value, use_cache, attention_mask,
                              value_embed=value_embed)
        assert past_key_value is None and not use_cache, "Mixture-of-Depths : génération avec cache non gérée"
        score = self.router(hidden_states).squeeze(-1)  # [batch, seq]
        if self.training:
            k = max(1, int(hidden_states.size(1) * self.mod_capacity))
            top = score.topk(k, dim=1).indices
            target = torch.zeros_like(score).scatter(1, top, 1.0)  # 1 pour les tokens retenus
            if self.mod_sort:  # ancien chemin, gardé pour le diagnostic (trainer/diag_compile_mod.py)
                idx = top.sort(dim=1).values
            else:
                # tokens retenus dans l'ordre du texte, SANS tri : un second topk sur « masque × rang inversé »
                # rend les positions croissantes. torch.compile transforme un `sort` de petite taille en tri
                # bitonique déroulé, dont la compilation peut prendre un quart d'heure selon la taille.
                # en float32 : en demi-précision, les rangs au-delà de 256 ne sont plus tous distincts
                rank = torch.arange(score.size(1), 0, -1, device=score.device, dtype=torch.float32)
                idx = (target.float() * rank).topk(k, dim=1).indices
            gather_idx = idx.unsqueeze(-1).expand(-1, -1, hidden_states.size(-1))
            chosen = hidden_states.gather(1, gather_idx)
            cos, sin = position_embeddings
            out, _ = self.block(chosen, (cos[idx], sin[idx]))  # chaque token garde sa position d'origine
            delta = (out - chosen) * score.gather(1, idx).unsqueeze(-1)
            self.aux_loss = self.mod_aux_coef * F.binary_cross_entropy_with_logits(score.float(), target.float())
            return hidden_states.scatter_add(1, gather_idx, delta.to(hidden_states.dtype)), None
        keep = score > 0  # décision causale
        self.keep_rate = keep.float().mean()
        out, _ = self.block(hidden_states, position_embeddings, key_mask=keep)  # clés = tokens retenus
        delta = (out - hidden_states) * score.unsqueeze(-1)
        return torch.where(keep.unsqueeze(-1), hidden_states + delta.to(hidden_states.dtype), hidden_states), None

    def block(
        self,
        hidden_states,
        position_embeddings,
        past_key_value=None,
        use_cache=False,
        attention_mask=None,
        key_mask=None,
        value_embed=None,
    ):
        residual = hidden_states
        hidden_states, present_key_value = self.self_attn(
            self.input_layernorm(hidden_states),
            position_embeddings,
            past_key_value,
            use_cache,
            attention_mask,
            key_mask,
            value_embed=value_embed,
        )
        hidden_states += residual  # résiduel après attention
        normed = self.post_attention_layernorm(hidden_states)
        update = self.mlp(normed)
        if self.memory is not None:
            update = update + self.memory(normed)
        hidden_states = hidden_states + update  # résiduel après MLP (+ mémoire)
        return hidden_states, present_key_value


    def dca_block(self, q_in, k_in, v_in, x_res, position_embeddings, past_key_value=None, use_cache=False,
                  attention_mask=None):
        """Bloc DeepCrossAttention : requêtes, clés et valeurs lues dans trois mélanges des couches précédentes ; rend
        l'apport du bloc (attention + FFN), sans le flux d'entrée, qui figure déjà parmi les couches précédentes."""
        norm = self.input_layernorm
        attn, present = self.self_attn(norm(q_in), position_embeddings, past_key_value, use_cache, attention_mask,
                                       kv=(norm(k_in), norm(v_in)))
        normed = self.post_attention_layernorm(x_res + attn)
        update = self.mlp(normed)
        if self.memory is not None:
            update = update + self.memory(normed)
        return attn + update, present


class GRN(nn.Module):
    """Mélange appris des sorties des couches précédentes (DeepCrossAttention, Heddes et al., ICML 2025, GRN-v3) :
    pour chaque couche de la pile, un poids par dimension (au départ 1) plus un poids qui dépend du token, relu(w·g)
    (au départ 0). Au départ, c'est la somme du réseau résiduel classique."""

    def __init__(self, dim, size):
        super().__init__()
        self.dca_b = nn.Parameter(torch.ones(size, dim))
        self.dca_w = nn.Parameter(torch.zeros(dim))

    def forward(self, stack):
        out = 0
        for i, g in enumerate(stack):
            out = out + g * (self.dca_b[i] + F.relu(g @ self.dca_w.to(g.dtype)).unsqueeze(-1))
        return out


# -------------------------------------------------------------------------------------
# MiniMindModel : le "tronc" (embedding → 8 blocs → norme finale), sans tête de prédiction
# -------------------------------------------------------------------------------------
class MiniMindModel(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.config = config
        self.recompute = 0  # blocs dont les activations sont recalculées au retour (les premiers), à l'entraînement
        self.vocab_size, self.num_hidden_layers = (
            config.vocab_size,
            config.num_hidden_layers,
        )
        # Embedding = table 6400 lignes × 768 colonnes : le token 500 → ligne 500.
        # Aléatoire au départ ; l'entraînement rapproche les vecteurs des tokens de sens proche.
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.ngram = NgramEmbedding(config) if getattr(config, "ngram_orders", ()) else None
        # Boucle (GLM-5.4 ; Universal Transformer, 2018) : plus de profondeur sans plus de paramètres. Une porte par passage
        # et par token dose la mise à jour écrite dans le flux résiduel (sinon l'ampleur des états explose d'un passage
        # à l'autre). Au départ, le premier passage écrit presque tout (σ(4) = 0,98) et les suivants presque rien
        # (σ(−2) = 0,12) : le modèle commence presque comme sans boucle, puis apprend à se servir des passages en plus.
        self.loop = tuple(getattr(config, "loop_layers", ()))
        self.loop_count = getattr(config, "loop_count", 1) if self.loop else 1
        # Nombre de passages imposé (None = loop_count) : tiré au hasard à chaque pas d'entraînement par
        # train_pretrain.py --loop_random 1, ou augmenté à l'usage (au-delà de loop_count, la dernière porte sert).
        self.loop_passes = None
        # Sans portes (loop_gated=False) : chaque passage écrit tout, le modèle ne peut pas éteindre les passages en
        # plus (avec portes et passages tirés au hasard, il apprend à les fermer : fiche 33).
        self.loop_gated = getattr(config, "loop_gated", True)
        if self.loop and self.loop_gated:
            self.loop_gates = nn.ModuleList([nn.Linear(config.hidden_size, 1) for _ in range(self.loop_count)])
            for k, gate in enumerate(self.loop_gates):
                nn.init.zeros_(gate.weight)
                nn.init.constant_(gate.bias, 4.0 if k == 0 else -2.0)
        # DeepCrossAttention (dca_k > 0) : chaque bloc lit l'entrée, la somme des couches intermédiaires et les dca_k
        # dernières sorties, mêlées par trois GRN (requêtes, clés, valeurs) ; une GRN finale mêle la pile pour la sortie.
        self.dca_k = getattr(config, "dca_k", 0)
        if self.dca_k:
            size = self.dca_k + 2
            self.dca = nn.ModuleList([nn.ModuleList([GRN(config.hidden_size, size) for _ in range(3)])
                                      for _ in range(config.num_hidden_layers)])
            self.dca_out = GRN(config.hidden_size, size)
        self.dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList(
            [MiniMindBlock(l, config) for l in range(self.num_hidden_layers)]
        )
        # Course nanoGPT (cf. config) ; noms en « embed_tokens » : ces tables vont dans AdamW, comme l'embedding
        n_layers, self.n_ve = self.num_hidden_layers, getattr(config, "value_embeds", 0)
        assert 2 * self.n_ve <= n_layers, "value_embeds : au plus la moitié des blocs"
        self.value_embed_tokens = nn.ModuleList(
            [nn.Embedding(config.vocab_size, (config.num_key_value_heads or config.num_attention_heads) * config.head_dim)
             for _ in range(self.n_ve)]
        )
        self.x0_lambdas = nn.Parameter(torch.tensor([[1.0, 0.0]] * n_layers)) if getattr(config, "x0_mix", False) else None
        self.skip_weights = nn.Parameter(torch.ones(n_layers // 2)) if getattr(config, "unet_skips", False) else None
        if getattr(config, "ffn_shared", False):  # tous les blocs consultent la même « mémoire »
            for layer in self.layers[1:]:
                layer.mlp = self.layers[0].mlp
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        if getattr(config, "ternary", ""):  # matrices des blocs en −1/0/+1 (embedding et sortie restent précis)
            convert_to_ternary(self.layers, scale_mode=config.ternary, hadamard=getattr(config, "ternary_hadamard", False))
        if getattr(config, "int8", ""):  # produits de matrices des blocs sur les cœurs tensoriels int8
            convert_to_int8(self.layers, config.int8, bits=getattr(config, "int_bits", 8),
                            hadamard=getattr(config, "int_hadamard", False))
        # cos/sin RoPE précalculés : buffers (déplacés sur GPU avec le modèle) mais pas des poids
        # appris, et non sauvegardés (persistent=False)
        freqs_cos, freqs_sin = precompute_freqs_cis(
            dim=config.head_dim,
            end=config.max_position_embeddings,
            rope_base=config.rope_theta,
            rope_scaling=config.rope_scaling,
        )
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    def forward(
        self,
        input_ids,
        attention_mask=None,
        past_key_values=None,
        use_cache=False,
        patch_size=1,
        **kwargs,
    ):
        batch_size, seq_length = input_ids.shape
        if hasattr(past_key_values, "layers"):
            past_key_values = None
        past_key_values = past_key_values or [None] * len(self.layers)
        # start_pos = nb de tokens déjà dans le KV-cache → les nouveaux tokens reçoivent
        # la bonne position RoPE (et pas 0)
        first = past_key_values[0]
        start_pos = first.n if isinstance(first, StaticKV) else first[0].shape[1] if first is not None else 0
        hidden_states = self.embed_tokens(input_ids)  # ids → vecteurs [B, T, 768]
        if patch_size > 1:
            # Entraînement par paquets (Patch-Level Training, Shao et al., ICLR 2025) : chaque position lit la moyenne des
            # embeddings de patch_size tokens ; les blocs ne traitent plus que seq_length / patch_size positions.
            assert seq_length % patch_size == 0, "paquets : la longueur doit être un multiple de patch_size"
            assert attention_mask is None and not use_cache and not start_pos, "paquets : ni masque ni cache de génération"
            assert self.ngram is None and not self.loop and not self.dca_k and all(l.router is None for l in self.layers), (
                "paquets : ni tables de n-grammes, ni boucle, ni DeepCrossAttention, ni routage")
            seq_length //= patch_size
            hidden_states = hidden_states.view(batch_size, seq_length, patch_size, -1).mean(2)
        if self.ngram is not None:
            if start_pos:  # le cache ne garde pas les tokens précédents, dont le hachage a besoin
                raise NotImplementedError("tables de n-grammes : génération avec cache non gérée")
            hidden_states = hidden_states + self.ngram(input_ids, kwargs.get("ngram_vec"))
        hidden_states = self.dropout(hidden_states)
        # Recompute RoPE buffers lost during meta-device init (transformers>=5.x)
        if self.freqs_cos[0, 0] == 0:
            freqs_cos, freqs_sin = precompute_freqs_cis(
                dim=self.config.head_dim,
                end=self.config.max_position_embeddings,
                rope_base=self.config.rope_theta,
                rope_scaling=self.config.rope_scaling,
            )
            self.freqs_cos, self.freqs_sin = (
                freqs_cos.to(hidden_states.device),
                freqs_sin.to(hidden_states.device),
            )
        position_embeddings = (
            self.freqs_cos[start_pos : start_pos + seq_length],
            self.freqs_sin[start_pos : start_pos + seq_length],
        )
        presents = []
        if self.dca_k:
            assert not self.loop and all(l.router is None for l in self.layers), "DeepCrossAttention : ni boucle ni routage"
            x0, middle, lasts = hidden_states, None, []
            for i, layer in enumerate(self.layers):
                stack = [x0] + ([middle] if middle is not None else []) + lasts
                q_in, k_in, v_in = (grn(stack) for grn in self.dca[i])
                inc, present = layer.dca_block(q_in, k_in, v_in, sum(stack), position_embeddings, past_key_values[i],
                                               use_cache, attention_mask)
                presents.append(present)
                lasts.append(inc)
                if len(lasts) > self.dca_k:  # la plus ancienne des dernières sorties rejoint la somme intermédiaire
                    old = lasts.pop(0)
                    middle = old if middle is None else middle + old
            hidden_states = self.dca_out([x0] + ([middle] if middle is not None else []) + lasts)
            aux_loss = hidden_states.new_zeros(1).squeeze()
            return self.norm(hidden_states), presents, aux_loss
        if self.loop and (use_cache or start_pos):
            raise NotImplementedError("boucle : génération avec cache non gérée")
        n_layers, x0, skips = len(self.layers), F.rms_norm(hidden_states, (hidden_states.size(-1),)), []
        half = n_layers // 2
        ve = [emb(input_ids) for emb in self.value_embed_tokens]  # motif en U : mêmes tables au début et à la fin
        ve = ve + [None] * (n_layers - 2 * len(ve)) + ve if ve else [None] * n_layers
        i = 0
        while i < len(self.layers):
            if self.loop and i == self.loop[0]:  # groupe en boucle : même poids, plusieurs passages
                group = self.layers[self.loop[0] : self.loop[1] + 1]
                for k in range(self.loop_passes or self.loop_count):
                    if not self.loop_gated:
                        for layer in group:
                            hidden_states, _ = layer(hidden_states, position_embeddings, attention_mask=attention_mask)
                        continue
                    gate = self.loop_gates[min(k, len(self.loop_gates) - 1)]
                    start = hidden_states
                    for layer in group:
                        hidden_states, _ = layer(hidden_states, position_embeddings, attention_mask=attention_mask)
                    g = torch.sigmoid(gate(F.rms_norm(start, (start.size(-1),))))  # [lot, longueur, 1]
                    hidden_states = start + g * (hidden_states - start)
                presents += [None] * len(group)
                i = self.loop[1] + 1
                continue
            if self.skip_weights is not None and i >= n_layers - half:  # saut en U depuis le bloc symétrique
                hidden_states = hidden_states + self.skip_weights[i - (n_layers - half)] * skips.pop()
            if self.x0_lambdas is not None:
                hidden_states = self.x0_lambdas[i, 0] * hidden_states + self.x0_lambdas[i, 1] * x0
            run = self.layers[i]
            if self.training and i < self.recompute:  # activations recalculées au retour (étude 65)
                run = functools.partial(checkpoint, run, use_reentrant=False)
            hidden_states, present = run(
                hidden_states,
                position_embeddings,
                past_key_value=past_key_values[i],
                use_cache=use_cache,
                attention_mask=attention_mask,
                value_embed=ve[i],
            )
            if self.skip_weights is not None and i < half:
                skips.append(hidden_states)
            presents.append(present)
            i += 1
        if self.ngram is not None and self.ngram.proj_out is not None:  # n-grammes aussi juste avant la sortie
            hidden_states = hidden_states + self.ngram.proj_out(kwargs["ngram_vec"])
        hidden_states = self.norm(hidden_states)
        aux_loss = sum(
            [l.mlp.aux_loss for l in self.layers if isinstance(l.mlp, MOEFeedForward)]
            + [l.aux_loss for l in self.layers if l.router is not None and self.training]
            # creux (étude 65) : valeur détachée, pour le journal ; son gradient passe par le graphe du bloc
            + [l.memory.aux_loss for l in self.layers if getattr(l.memory, "aux_loss", None) is not None and self.training],
            hidden_states.new_zeros(1).squeeze(),
        )
        return hidden_states, presents, aux_loss


# -------------------------------------------------------------------------------------
# MiniMindForCausalLM : le modèle complet (tronc + lm_head + loss + génération)
# -------------------------------------------------------------------------------------
# C'est la classe qu'on instancie. Hérite de PreTrainedModel/GenerationMixin pour être
# compatible transformers (from_pretrained, save_pretrained...).
class MiniMindForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = MiniMindConfig
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: MiniMindConfig = None):
        self.config = config or MiniMindConfig()
        super().__init__(self.config)
        self.model = MiniMindModel(self.config)
        # lm_head : vecteur 768 → 6400 scores (logits), un par token du vocabulaire
        self.lm_head = nn.Linear(
            self.config.hidden_size, self.config.vocab_size, bias=False
        )
        # Weight tying : même matrice pour embedding et lm_head ("reconnaître" et "prédire" un
        # token sont liés) → économise 4.9M params (8% du modèle)
        if self.config.tie_word_embeddings:
            self.model.embed_tokens.weight = self.lm_head.weight
        self.loss_chunk = 0  # > 0 : loss par tranches de positions, logits jamais entiers en mémoire (étude 65)
        self.post_init()

    def forward(
        self,
        input_ids,
        attention_mask=None,
        past_key_values=None,
        use_cache=False,
        logits_to_keep=0,
        labels=None,
        patch_size=1,
        **kwargs,
    ):
        hidden_states, past_key_values, aux_loss = self.model(
            input_ids, attention_mask, past_key_values, use_cache, patch_size=patch_size, **kwargs
        )
        cap = getattr(self.config, "logit_softcap", 0.0)
        if labels is not None and patch_size == 1 and self.loss_chunk:
            h, y = hidden_states[:, :-1].reshape(-1, hidden_states.size(-1)), labels[:, 1:].reshape(-1)

            def piece(a, b):  # recalculée au retour : seuls les logits d'une tranche existent à la fois
                logits = self.lm_head(a)
                logits = cap * torch.tanh(logits / cap) if cap else logits
                return F.cross_entropy(logits, b, ignore_index=-100, reduction="sum")

            n = self.loss_chunk
            loss = sum(checkpoint(piece, h[i : i + n], y[i : i + n], use_reentrant=False) for i in range(0, y.numel(), n))
            return MoeCausalLMOutputWithPast(loss=loss / (y != -100).sum(), aux_loss=aux_loss, logits=None,
                                             past_key_values=past_key_values, hidden_states=hidden_states)
        slice_indices = (
            slice(-logits_to_keep, None)
            if isinstance(logits_to_keep, int)
            else logits_to_keep
        )
        logits = self.lm_head(hidden_states[:, slice_indices, :])
        # softcap : tanh écrase en douceur les scores extrêmes vers ±cap (aucun effet sur les petits)
        if cap:
            logits = cap * torch.tanh(logits / cap)
        loss = None
        # LOSS = cœur de l'entraînement : prédire le token SUIVANT (décalage d'une position).
        #   phrase [Le, chat, dort] : sortie@"Le" doit prédire "chat", sortie@"chat" → "dort".
        #   cross_entropy mesure l'erreur. ignore_index=-100 : positions non comptées
        #   (ex. en SFT, la question de l'utilisateur et le padding sont mis à -100).
        if labels is not None and patch_size == 1:
            x, y = logits[..., :-1, :].contiguous(), labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100
            )
        elif labels is not None:
            # Paquets : la sortie de la position i prédit, d'une seule distribution, les patch_size tokens du paquet i+1
            # (moyenne de leurs entropies croisées ; comme plus haut, les cibles à -100 ne comptent pas).
            logp = F.log_softmax(logits[:, :-1], dim=-1)
            y = labels[:, patch_size:].reshape(labels.size(0), -1, patch_size)
            keep = y != -100
            loss = -(logp.gather(-1, y.clamp_min(0)) * keep).sum() / keep.sum()
        return MoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=aux_loss,
            logits=logits,
            past_key_values=past_key_values,
            hidden_states=hidden_states,
        )

    # ---------------------------------------------------------------------------------
    # generate : le modèle ne produit que 6400 scores ; on CHOISIT un token, on l'ajoute,
    # on recommence. Boucle :
    #   1. forward → logits du dernier token (grâce au KV-cache, seuls les nouveaux tokens
    #      passent dans le modèle : input_ids[:, past_len:])
    #   2. modifier la distribution :
    #      - temperature : logits/T. T<1 = prudent/répétitif, T>1 = créatif puis incohérent,
    #        T→0 ≈ greedy (do_sample=False → argmax)
    #      - repetition_penalty : réduit le score des tokens déjà présents (anti-boucles)
    #      - top_k : ne garder que les k meilleurs (garde-fou contre la longue traîne)
    #      - top_p (nucleus) : garder le plus petit ensemble de tokens dont la proba cumulée
    #        atteint p. Adaptatif : 1 candidat si le modèle est sûr, beaucoup s'il hésite.
    #   3. tirer un token au hasard selon les probas (multinomial)
    #   4. l'ajouter, garder le KV-cache
    #   5. stop quand toutes les séquences ont produit EOS (fin de réponse)
    # ---------------------------------------------------------------------------------
    # https://github.com/jingyaogong/minimind/discussions/611
    @torch.inference_mode()
    def generate(
        self,
        inputs=None,
        attention_mask=None,
        max_new_tokens=8192,
        temperature=0.85,
        top_p=0.85,
        top_k=50,
        eos_token_id=2,
        streamer=None,
        use_cache=True,
        num_return_sequences=1,
        do_sample=True,
        repetition_penalty=1.0,
        **kwargs,
    ):
        input_ids = kwargs.pop("input_ids", inputs).repeat(num_return_sequences, 1)
        attention_mask = (
            attention_mask.repeat(num_return_sequences, 1)
            if attention_mask is not None
            else None
        )
        past_key_values = kwargs.pop("past_key_values", None)
        finished = torch.zeros(
            input_ids.shape[0], dtype=torch.bool, device=input_ids.device
        )
        if streamer:
            streamer.put(input_ids.cpu())
        for _ in range(max_new_tokens):
            past_len = past_key_values[0][0].shape[1] if past_key_values else 0
            outputs = self.forward(
                input_ids[:, past_len:],
                attention_mask,
                past_key_values,
                use_cache=use_cache,
                **kwargs,
            )
            attention_mask = (
                torch.cat(
                    [
                        attention_mask,
                        attention_mask.new_ones(attention_mask.shape[0], 1),
                    ],
                    -1,
                )
                if attention_mask is not None
                else None
            )
            logits = outputs.logits[:, -1, :] / temperature  # température
            if repetition_penalty != 1.0:
                for i in range(input_ids.shape[0]):
                    seen = torch.unique(input_ids[i])
                    score = logits[i, seen]
                    logits[i, seen] = torch.where(
                        score > 0,
                        score / repetition_penalty,
                        score * repetition_penalty,
                    )
            if top_k > 0:  # top-k
                logits[logits < torch.topk(logits, top_k)[0][..., -1, None]] = -float(
                    "inf"
                )
            if top_p < 1.0:  # top-p (nucleus)
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                mask = (
                    torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1) > top_p
                )
                mask[..., 1:], mask[..., 0] = mask[..., :-1].clone(), 0
                logits[mask.scatter(1, sorted_indices, mask)] = -float("inf")
            # tirage aléatoire selon les probas (sampling) ou argmax (greedy)
            next_token = (
                torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)
                if do_sample
                else torch.argmax(logits, dim=-1, keepdim=True)
            )
            if eos_token_id is not None:
                next_token = torch.where(
                    finished.unsqueeze(-1),
                    next_token.new_full((next_token.shape[0], 1), eos_token_id),
                    next_token,
                )
            input_ids = torch.cat([input_ids, next_token], dim=-1)
            past_key_values = outputs.past_key_values if use_cache else None
            if streamer:
                streamer.put(next_token.cpu())
            if eos_token_id is not None:
                finished |= next_token.squeeze(-1).eq(eos_token_id)
                if finished.all():
                    break
        if streamer:
            streamer.end()
        if kwargs.get("return_kv"):
            return {"generated_ids": input_ids, "past_kv": past_key_values}
        return input_ids
