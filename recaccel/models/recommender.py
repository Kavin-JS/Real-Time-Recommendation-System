"""
Self-attention sequential recommender (paper Figure 1/2): item embeddings ->
self-attention over the user's behavior sequence -> pooled user vector ->
dot-product scoring against a candidate set.

Attention and the feed-forward block are implemented from scratch (rather
than nn.MultiheadAttention) specifically so that structured pruning
(models/prune.py::structured_prune_heads / structured_prune_ffn) can
physically shrink the weight matrices -- removing a head or a neuron
actually removes rows/columns from Q/K/V/out_proj or FF1/FF2, which is
what gives structured pruning a *real* latency win (unlike unstructured
magnitude pruning, which only zeroes entries in a matrix that stays the
same shape -- see README).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GroupedLinear(nn.Module):
    """
    Grouped linear projection (paper III-A): split the d-dim feature into
    k groups and apply k independent smaller projections in parallel
    instead of one dense d x d matrix. Used only in the lightweight
    "student" architecture (distillation target), not the baseline.
    """

    def __init__(self, dim: int, groups: int = 4):
        super().__init__()
        assert dim % groups == 0
        self.groups = groups
        self.proj = nn.Conv1d(dim, dim, kernel_size=1, groups=groups)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.proj(x)
        return x.transpose(1, 2)


class MultiHeadSelfAttention(nn.Module):
    """
    Custom multi-head self-attention with explicit, independently-sized
    Q/K/V/out projections so a head can be structurally removed (its rows
    in Q/K/V and its columns in out_proj deleted, not just zeroed).
    """

    def __init__(self, embed_dim: int, num_heads: int, head_dim: int = None, dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = head_dim if head_dim is not None else embed_dim // num_heads
        self.total_dim = self.num_heads * self.head_dim
        self.q_proj = nn.Linear(embed_dim, self.total_dim)
        self.k_proj = nn.Linear(embed_dim, self.total_dim)
        self.v_proj = nn.Linear(embed_dim, self.total_dim)
        self.out_proj = nn.Linear(self.total_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5

    def forward(self, x, key_padding_mask=None):
        B, L, _ = x.shape
        H, Dh = self.num_heads, self.head_dim
        q = self.q_proj(x).view(B, L, H, Dh).transpose(1, 2)  # (B,H,L,Dh)
        k = self.k_proj(x).view(B, L, H, Dh).transpose(1, 2)
        v = self.v_proj(x).view(B, L, H, Dh).transpose(1, 2)

        scores = torch.einsum("bhld,bhmd->bhlm", q, k) * self.scale
        if key_padding_mask is not None:
            mask = key_padding_mask[:, None, None, :].expand(-1, H, L, -1)
            scores = scores.masked_fill(mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        attn = torch.nan_to_num(attn)  # fully-padded rows -> softmax(all -inf) = nan
        attn = self.dropout(attn)

        out = torch.einsum("bhlm,bhmd->bhld", attn, v)
        out = out.transpose(1, 2).contiguous().view(B, L, self.total_dim)
        out = self.out_proj(out)
        return out, attn  # attn: (B, H, L, L) per-head attention maps


class FeedForward(nn.Module):
    """Plain 2-layer FFN with a prunable inner width (structured pruning target)."""

    def __init__(self, dim: int, inner_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, inner_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(inner_dim, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class LightweightFeedForward(nn.Module):
    """Grouped-projection FFN used only in the small student model."""

    def __init__(self, dim: int, groups: int = 4):
        super().__init__()
        self.grouped = GroupedLinear(dim, groups=groups)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x):
        return self.fc2(self.act(self.grouped(x)))


class TransformerBlock(nn.Module):
    def __init__(self, dim, n_heads, head_dim=None, ffn_inner=None, dropout=0.1, lightweight=False, groups=4):
        super().__init__()
        self.attn = MultiHeadSelfAttention(dim, n_heads, head_dim=head_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        if lightweight:
            self.ff = LightweightFeedForward(dim, groups=groups)
        else:
            self.ff = FeedForward(dim, ffn_inner or dim * 2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask=None):
        attn_out, attn_weights = self.attn(x, key_padding_mask=key_padding_mask)
        x = self.norm1(x + self.dropout(attn_out))
        x = self.norm2(x + self.dropout(self.ff(x)))
        return x, attn_weights


class SelfAttentionRecommender(nn.Module):
    def __init__(
        self,
        n_items: int,
        hidden_dim: int = 128,
        n_layers: int = 3,
        n_heads: int = 4,
        seq_len: int = 50,
        dropout: float = 0.1,
        lightweight: bool = False,
        groups: int = 4,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.item_emb = nn.Embedding(n_items + 1, hidden_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(seq_len, hidden_dim)
        self.blocks = nn.ModuleList(
            [TransformerBlock(hidden_dim, n_heads, lightweight=lightweight, groups=groups) for _ in range(n_layers)]
        )
        self.seq_len = seq_len

    def encode_user(self, history, return_attn=False):
        B, L = history.shape
        key_padding_mask = history == 0
        pos_ids = torch.arange(L, device=history.device).unsqueeze(0).expand(B, L)
        x = self.item_emb(history) + self.pos_emb(pos_ids)

        all_attn = []
        for block in self.blocks:
            x, attn_w = block(x, key_padding_mask=key_padding_mask)
            all_attn.append(attn_w)

        mask = (~key_padding_mask).unsqueeze(-1).float()
        summed = (x * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1)
        user_vec = summed / counts
        if return_attn:
            return user_vec, all_attn
        return user_vec

    def forward(self, history, candidates, return_attn=False):
        out = self.encode_user(history, return_attn=return_attn)
        user_vec = out[0] if return_attn else out
        cand_emb = self.item_emb(candidates)
        scores = torch.einsum("bd,bmd->bm", user_vec, cand_emb)
        if return_attn:
            return scores, out[1]
        return scores

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())
