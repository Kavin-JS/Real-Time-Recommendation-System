"""
Dynamic-threshold structured/magnitude pruning, implementing the paper's
Stage 1 (Formulas 5-7):
  - sort |w_ij|, pick threshold theta s.t. fraction p of weights fall below it
  - binary mask M = 1[|w_ij| >= theta]
  - W_k = W_{k-1} ⊙ M_k
  - fine-tune after each pruning round, repeat for K rounds
Applied to nn.Linear weight matrices in the model (the fully-connected /
projection layers that dominate parameter count, matching section II.B).
"""
import torch
import torch.nn as nn


def _prunable_linears(model):
    return [(name, m) for name, m in model.named_modules() if isinstance(m, nn.Linear)]


def compute_threshold(weight: torch.Tensor, p: float) -> float:
    flat = weight.detach().abs().flatten()
    k = max(1, int(p * flat.numel()))
    threshold = torch.kthvalue(flat, k).values.item()
    return threshold


def apply_masks(model, masks):
    with torch.no_grad():
        for name, m in _prunable_linears(model):
            if name in masks:
                m.weight.mul_(masks[name])


def register_grad_hooks(model, masks):
    """Zero gradients of pruned weights so fine-tuning can't revive them."""
    handles = []
    for name, m in _prunable_linears(model):
        if name in masks:
            mask = masks[name]

            def hook(grad, mask=mask):
                return grad * mask

            handles.append(m.weight.register_hook(hook))
    return handles


def iterative_prune(
    model,
    train_fn,
    target_sparsity: float = 0.40,
    rounds: int = 3,
):
    """
    Runs K rounds of: compute per-round threshold -> mask -> prune ->
    fine-tune (train_fn(model)). Sparsity ramps linearly to
    `target_sparsity` over `rounds` iterations, as in the paper's
    empirical K=3 setup (~40% parameter reduction, <1% accuracy loss).

    `train_fn` should be a callable that fine-tunes `model` in place for
    a short number of steps/epochs and returns nothing.
    """
    linears = _prunable_linears(model)
    masks = {name: torch.ones_like(m.weight) for name, m in linears}

    for k in range(1, rounds + 1):
        p_k = target_sparsity * (k / rounds)
        for name, m in linears:
            # only consider currently-unpruned weights for new threshold
            current_mask = masks[name]
            live_weights = m.weight.detach()[current_mask.bool()]
            if live_weights.numel() == 0:
                continue
            theta = compute_threshold(live_weights, p_k)
            new_mask = (m.weight.detach().abs() >= theta).float()
            # never re-enable a previously pruned weight
            masks[name] = new_mask * current_mask

        apply_masks(model, masks)
        hooks = register_grad_hooks(model, masks)
        train_fn(model)
        for h in hooks:
            h.remove()
        apply_masks(model, masks)  # re-apply in case optimizer nudged pruned weights via weight decay etc.

    return model, masks


def sparsity_report(model, masks):
    total, zero = 0, 0
    for name, m in _prunable_linears(model):
        if name in masks:
            total += masks[name].numel()
            zero += (masks[name] == 0).sum().item()
    return zero / max(total, 1)


# =====================================================================
# STRUCTURED PRUNING
# =====================================================================
# Unstructured magnitude pruning above zeroes individual weights but keeps
# every matrix the same shape, so dense CPU/GPU matmul kernels still do
# the full amount of work -- it shrinks model *size* but not *latency*
# (see README caveats). Structured pruning below actually removes whole
# attention heads / FFN neurons, shrinking the matrices themselves, which
# is what gives a genuine, measurable latency reduction on ordinary dense
# kernels with no special sparse hardware required.
import torch.nn as nn
from recaccel.models.recommender import MultiHeadSelfAttention, FeedForward, TransformerBlock


@torch.no_grad()
def head_importance(attn: MultiHeadSelfAttention) -> torch.Tensor:
    """L2 norm of each head's Q/K/V rows + its out_proj columns."""
    H, Dh = attn.num_heads, attn.head_dim
    scores = []
    for h in range(H):
        sl = slice(h * Dh, (h + 1) * Dh)
        s = (
            attn.q_proj.weight[sl].norm()
            + attn.k_proj.weight[sl].norm()
            + attn.v_proj.weight[sl].norm()
            + attn.out_proj.weight[:, sl].norm()
        )
        scores.append(s.item())
    return torch.tensor(scores)


@torch.no_grad()
def prune_attention_heads(attn: MultiHeadSelfAttention, keep_ratio: float) -> MultiHeadSelfAttention:
    """Rebuild a smaller MultiHeadSelfAttention keeping only the top-importance heads."""
    H, Dh = attn.num_heads, attn.head_dim
    n_keep = max(1, round(H * keep_ratio))
    if n_keep >= H:
        return attn
    scores = head_importance(attn)
    keep_heads = torch.topk(scores, n_keep).indices.sort().values
    keep_dims = torch.cat([torch.arange(h * Dh, (h + 1) * Dh) for h in keep_heads.tolist()])

    new_attn = MultiHeadSelfAttention(attn.embed_dim, n_keep, head_dim=Dh, dropout=attn.dropout.p)
    new_attn.q_proj.weight.copy_(attn.q_proj.weight[keep_dims])
    new_attn.q_proj.bias.copy_(attn.q_proj.bias[keep_dims])
    new_attn.k_proj.weight.copy_(attn.k_proj.weight[keep_dims])
    new_attn.k_proj.bias.copy_(attn.k_proj.bias[keep_dims])
    new_attn.v_proj.weight.copy_(attn.v_proj.weight[keep_dims])
    new_attn.v_proj.bias.copy_(attn.v_proj.bias[keep_dims])
    new_attn.out_proj.weight.copy_(attn.out_proj.weight[:, keep_dims])
    new_attn.out_proj.bias.copy_(attn.out_proj.bias)
    return new_attn


@torch.no_grad()
def neuron_importance(ff: FeedForward) -> torch.Tensor:
    """L2 norm of each inner-layer neuron's incoming row (fc1) + outgoing column (fc2)."""
    return ff.fc1.weight.norm(dim=1) + ff.fc2.weight.norm(dim=0)


@torch.no_grad()
def prune_ffn_neurons(ff: FeedForward, keep_ratio: float) -> FeedForward:
    """Rebuild a smaller FeedForward keeping only the top-importance inner neurons."""
    inner_dim = ff.fc1.out_features
    n_keep = max(1, round(inner_dim * keep_ratio))
    if n_keep >= inner_dim:
        return ff
    scores = neuron_importance(ff)
    keep = torch.topk(scores, n_keep).indices.sort().values

    dim = ff.fc1.in_features
    new_ff = FeedForward(dim, n_keep)
    new_ff.fc1.weight.copy_(ff.fc1.weight[keep])
    new_ff.fc1.bias.copy_(ff.fc1.bias[keep])
    new_ff.fc2.weight.copy_(ff.fc2.weight[:, keep])
    new_ff.fc2.bias.copy_(ff.fc2.bias)
    return new_ff


def structured_prune_model(model, head_keep_ratio: float = 0.6, ffn_keep_ratio: float = 0.6):
    """
    Applies structured head- and neuron-pruning to every TransformerBlock
    in place, physically shrinking the attention and FFN matrices. Caller
    should fine-tune afterward to recover any accuracy lost.
    """
    for block in model.blocks:
        block.attn = prune_attention_heads(block.attn, head_keep_ratio)
        block.ff = prune_ffn_neurons(block.ff, ffn_keep_ratio)
    return model
