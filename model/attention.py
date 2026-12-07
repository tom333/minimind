"""Attention multi-têtes avec GQA, RoPE, QK-norm, masque causal et KV-cache."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .config import MiniMindConfig
from .norm import RMSNorm
from .rope import apply_rotary_pos_emb


# GQA : duplique les têtes K/V pour qu'elles correspondent au nombre de têtes Q.
# ex n_rep=2 : têtes kv [0,1,2,3] → [0,0,1,1,2,2,3,3] (chaque K/V partagée par 2 têtes Q)
def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    bs, slen, num_key_value_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    return (
        x[:, :, :, None, :]
        .expand(bs, slen, num_key_value_heads, n_rep, head_dim)
        .reshape(bs, slen, num_key_value_heads * n_rep, head_dim)
    )


class StaticKV:
    """Cache d'attention d'une couche, réservé d'avance pour `size` positions ([lot, têtes K/V, positions, dim]) : les
    K/V des nouveaux tokens y sont écrits sur place, le passé n'est jamais recopié (le cache ordinaire, un tuple, est
    recopié en entier à chaque token, puis répété pour chaque tête Q). Pour l'écriture par lots (trainer/evolution.py)."""

    def __init__(self, size):
        self.size, self.n, self.k, self.v = size, 0, None, None

    def write(self, xk, xv):
        """xk, xv : [lot, nouveaux tokens, têtes K/V, dim]. Rend K et V de toutes les positions écrites (des vues)."""
        if self.k is None:
            self.k = xk.new_zeros(xk.shape[0], xk.shape[2], self.size, xk.shape[3])
            self.v = torch.zeros_like(self.k)
        m = xk.shape[1]
        self.k[:, :, self.n : self.n + m] = xk.transpose(1, 2)
        self.v[:, :, self.n : self.n + m] = xv.transpose(1, 2)
        self.n += m
        return self.k[:, :, : self.n], self.v[:, :, : self.n]

    def keep(self, rows):
        """Ne garde que ces lignes du lot (les écritures finies le quittent)."""
        self.k, self.v = self.k[rows], self.v[rows]


# -------------------------------------------------------------------------------------
# Attention : les tokens échangent de l'information
# -------------------------------------------------------------------------------------
# Chaque token produit 3 vecteurs (analogie moteur de recherche) :
#   Q (Query) = "ce que je cherche"   K (Key) = "mon étiquette"   V (Value) = "mon contenu"
#   score(i,j) = Qi·Kj / sqrt(head_dim)     (/sqrt évite la saturation du softmax)
#   poids(i,·) = softmax(scores ligne i)    (somme = 1)
#   sortie(i)  = Σj poids(i,j)·Vj           (moyenne pondérée des contenus)
#
# Multi-têtes : 8 attentions indépendantes de 96 dims (8×96=768) au lieu d'une de 768.
#   Chaque tête peut se spécialiser (syntaxe, token précédent, ponctuation...).
#   o_proj recombine les points de vue.
#
# GQA (Grouped Query Attention) : 8 têtes Q mais seulement 4 têtes K/V
#   → k_proj/v_proj sortent 384 au lieu de 768 → KV-cache divisé par 2
#     (32k tokens fp16 : 0.81 Go → 0.40 Go), perte de qualité négligeable.
#
# Masque causal : un token ne voit que le PASSÉ (triangle de -inf au-dessus de la diagonale,
#   -inf → 0 après softmax). Empêche de "lire la réponse" à l'entraînement, et permet
#   d'entraîner toutes les positions d'une séquence en UNE passe.
#
# KV-cache : en génération, K et V des tokens passés ne changent pas (grâce au masque causal)
#   → on les garde et on ne calcule que ceux du nouveau token.
class Attention(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.num_key_value_heads = (
            config.num_attention_heads
            if config.num_key_value_heads is None
            else config.num_key_value_heads
        )
        self.n_local_heads = config.num_attention_heads
        self.n_local_kv_heads = self.num_key_value_heads
        self.n_rep = (
            self.n_local_heads // self.n_local_kv_heads
        )  # 8/4 = 2 têtes Q par tête K/V
        self.head_dim = config.head_dim
        self.is_causal = True
        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=False
        )  # 768 → 768
        self.k_proj = nn.Linear(
            config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False
        )  # 768 → 384 (GQA)
        self.v_proj = nn.Linear(
            config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False
        )  # 768 → 384 (GQA)
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=False
        )  # 768 → 768
        self.q_norm = RMSNorm(
            self.head_dim, eps=config.rms_norm_eps
        )  # QK-norm (Qwen3) : stabilise l'attention
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.sub_norm = (
            RMSNorm(config.num_attention_heads * self.head_dim, eps=config.rms_norm_eps)
            if config.subln
            else nn.Identity()
        )  # SubLN (BitNet), cf. config.subln
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.dropout = config.dropout
        self.flash = (
            hasattr(torch.nn.functional, "scaled_dot_product_attention")
            and config.flash_attn
        )
        # embeddings de valeurs (course nanoGPT) : v ← λ0·v + λ1·ve, ve lu dans une table selon le token
        self.ve_lambdas = (
            nn.Parameter(torch.tensor([0.5, 0.5]))
            if getattr(config, "value_embeds", 0)
            else None
        )

    def forward(
        self,
        x,
        position_embeddings,
        past_key_value=None,
        use_cache=False,
        attention_mask=None,
        key_mask=None,
        kv=None,
        value_embed=None,
    ):
        # Shapes indiquées pour batch=1, seq_len=10
        bsz, seq_len, _ = x.shape  # x : [1, 10, 768]
        k_x, v_x = kv if kv is not None else (x, x)  # DeepCrossAttention : clés et valeurs lues dans d'autres mélanges
        xq, xk, xv = (
            self.q_proj(x),
            self.k_proj(k_x),
            self.v_proj(v_x),
        )  # [1,10,768] [1,10,384] [1,10,384]
        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)  # [1, 10, 8, 96]
        xk = xk.view(
            bsz, seq_len, self.n_local_kv_heads, self.head_dim
        )  # [1, 10, 4, 96]
        xv = xv.view(
            bsz, seq_len, self.n_local_kv_heads, self.head_dim
        )  # [1, 10, 4, 96]
        if value_embed is not None:
            xv = (self.ve_lambdas[0] * xv + self.ve_lambdas[1] * value_embed.view_as(xv)).type_as(xq)
        xq, xk = self.q_norm(xq), self.k_norm(xk)
        cos, sin = position_embeddings
        # cos/sin [seq, dim] en général ; [batch, seq, dim] quand chaque séquence a ses propres positions (MoD)
        xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin, unsqueeze_dim=cos.dim() - 1)  # position via rotation
        if isinstance(past_key_value, StaticKV):  # cache réservé d'avance : écrit sur place, rien n'est recopié
            assert key_mask is None and kv is None, "cache réservé : ni Mixture-of-Depths ni DeepCrossAttention"
            output = self.static_attention(xq, xk, xv, past_key_value, attention_mask)
            return self.resid_dropout(self.o_proj(self.sub_norm(output))), past_key_value
        # KV-cache : on concatène K/V du passé avec ceux des nouveaux tokens
        if past_key_value is not None:
            xk = torch.cat([past_key_value[0], xk], dim=1)
            xv = torch.cat([past_key_value[1], xv], dim=1)
        past_kv = (xk, xv) if use_cache else None
        # repeat_kv 4→8 têtes, puis transpose → [batch, têtes, seq, head_dim] = [1, 8, 10, 96]
        # .contiguous() : avec 1 seule tête K/V (n_rep=8), l'expand de repeat_kv donne une disposition
        # mémoire que le backward compilé de Flash Attention rejette (bug torch.compile). Mêmes valeurs.
        xq, xk, xv = (
            xq.transpose(1, 2),
            repeat_kv(xk, self.n_rep).transpose(1, 2).contiguous(),
            repeat_kv(xv, self.n_rep).transpose(1, 2).contiguous(),
        )
        # Chemin rapide : Flash Attention (kernel GPU optimisé, même calcul, ne matérialise
        # pas la matrice seq×seq). Utilisé si pas de cache ni de padding.
        if key_mask is not None:
            # Mixture-of-Depths à l'évaluation : seuls les tokens retenus (key_mask [batch, seq], booléen)
            # servent de clés. Masque causal ET clés retenues ; chaque token se voit toujours lui-même,
            # pour qu'aucune ligne ne soit vide (les lignes des tokens non retenus sont ignorées ensuite).
            causal = torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device).tril()
            eye = torch.eye(seq_len, dtype=torch.bool, device=x.device)
            mask = (causal & key_mask[:, None, None, :]) | eye
            output = F.scaled_dot_product_attention(xq, xk, xv, attn_mask=mask)
        elif (
            self.flash
            and (seq_len > 1)
            and (not self.is_causal or past_key_value is None)
            and (attention_mask is None or torch.all(attention_mask == 1))
        ):
            output = F.scaled_dot_product_attention(
                xq,
                xk,
                xv,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=self.is_causal,
            )
        else:
            # Chemin "manuel" lisible : la formule de l'attention en clair
            scores = (xq @ xk.transpose(-2, -1)).float() / math.sqrt(
                self.head_dim
            )  # Q·Kᵀ/√d
            # masque causal : -inf au-dessus de la diagonale (interdit de voir le futur)
            if self.is_causal:
                scores[:, :, :, -seq_len:] += torch.full(
                    (seq_len, seq_len), float("-inf"), device=scores.device
                ).triu(1)
            # masque de padding : ignore les tokens de remplissage
            if attention_mask is not None:
                scores += (1.0 - attention_mask.unsqueeze(1).unsqueeze(2)) * -1e9
            output = (
                self.attn_dropout(F.softmax(scores, dim=-1).type_as(xq)) @ xv
            )  # softmax · V
        output = output.transpose(1, 2).reshape(
            bsz, seq_len, -1
        )  # recolle les têtes → [1, 10, 768]
        output = self.resid_dropout(self.o_proj(self.sub_norm(output)))  # mélange final des têtes
        return output, past_kv

    def static_attention(self, xq, xk, xv, cache, attention_mask):
        """Le chemin manuel ci-dessus (mêmes masques : -inf pour les tokens à venir, -1e9 pour le remplissage), avec un
        cache réservé d'avance, calculé par scaled_dot_product_attention : la matrice des scores n'est pas gardée en
        float32 (son noyau la parcourt par blocs), seul le masque l'est, dans la précision du calcul. Les têtes Q qui
        partagent une tête K/V la lisent ensemble ([lot, têtes K/V, n_rep × tokens, dim]), sans répéter K et V.
        Rend [lot, tokens, têtes × dim]."""
        bsz, seq_len = xq.shape[:2]
        keys, values = cache.write(xk, xv)  # [lot, têtes K/V, positions écrites, dim]
        q = xq.transpose(1, 2).reshape(bsz, self.n_local_kv_heads, self.n_rep * seq_len, self.head_dim)
        mask = None
        if (self.is_causal and seq_len > 1) or attention_mask is not None:
            mask = q.new_zeros(bsz, 1, seq_len, keys.shape[2])
            if self.is_causal and seq_len > 1:  # les nouveaux tokens ne voient pas ceux qui les suivent
                mask[..., -seq_len:] = torch.full((seq_len, seq_len), float("-inf"), device=q.device).triu(1)
            if attention_mask is not None:  # remplissage : ignoré
                mask += ((1.0 - attention_mask[:, None, None, :]) * -1e9).to(q.dtype)
            mask = mask.repeat(1, 1, self.n_rep, 1)  # une ligne par tête Q du groupe, dans l'ordre de q
        output = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0)
        return output.reshape(bsz, self.n_local_heads, seq_len, self.head_dim).transpose(1, 2).reshape(bsz, seq_len, -1)
