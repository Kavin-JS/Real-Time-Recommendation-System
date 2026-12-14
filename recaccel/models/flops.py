"""
Hardware-independent analytic FLOPs counting, in the spirit of the
paper's own Formula 2 (FLOPs ~ m(d_e*h + (L-1)h^2 + h)). Wall-clock
latency in this repo is specific to one sandboxed CPU core; FLOPs are a
model-shape-only count that lets the comparison generalize beyond
"however fast this particular container happens to be" (and, with
`count_effective_flops`, separates the *architecture's* compute
requirement from a *sparsity-adjusted, hardware-would-need-support-for-it*
theoretical count -- the same distinction the README draws between
structured pruning's real latency win and unstructured pruning's
size-only win).

Convention: one multiply-add = 2 FLOPs. Embedding lookups aren't counted
(they're memory gathers, not matmuls). Counts are per single
(1-user, seq_len history, n_candidates) request.
"""
from recaccel.models.recommender import FeedForward, LightweightFeedForward


def _block_flops(block, seq_len, embed_dim, sparsity_lookup=None, block_prefix=""):
    attn = block.attn
    H, Dh = attn.num_heads, attn.head_dim
    total_dim = H * Dh

    def scale(name):
        if sparsity_lookup is None:
            return 1.0
        return 1.0 - sparsity_lookup.get(f"{block_prefix}.{name}", 0.0)

    flops = 0.0
    flops += 2 * seq_len * embed_dim * total_dim * scale("attn.q_proj")
    flops += 2 * seq_len * embed_dim * total_dim * scale("attn.k_proj")
    flops += 2 * seq_len * embed_dim * total_dim * scale("attn.v_proj")
    # QK^T and attn@V: two (L x Dh) x (Dh x L) - style matmuls per head; not
    # a nn.Linear, so unaffected by weight-magnitude pruning masks.
    flops += 2 * H * (seq_len ** 2) * Dh * 2
    flops += 2 * seq_len * total_dim * embed_dim * scale("attn.out_proj")

    ff = block.ff
    if isinstance(ff, FeedForward):
        inner = ff.fc1.out_features
        flops += 2 * seq_len * embed_dim * inner * scale("ff.fc1")
        flops += 2 * seq_len * inner * embed_dim * scale("ff.fc2")
    elif isinstance(ff, LightweightFeedForward):
        groups = ff.grouped.groups
        flops += 2 * seq_len * embed_dim * (embed_dim // groups)  # grouped conv, no mask lookup
        flops += 2 * seq_len * embed_dim * embed_dim * scale("ff.fc2")

    return flops


def count_dense_flops(model, seq_len: int, n_candidates: int) -> float:
    """Real hardware work with ordinary dense kernels (what this repo's
    measured wall-clock latency should track), ignoring any zeroed-out
    weights from unstructured pruning -- because dense matmul does the
    full multiply regardless of value."""
    D = model.hidden_dim
    total = sum(_block_flops(b, seq_len, D) for b in model.blocks)
    total += 2 * n_candidates * D  # candidate dot-product scoring
    return total


def count_effective_flops(model, seq_len: int, n_candidates: int, masks: dict = None) -> float:
    """
    Theoretical FLOPs *if* zeroed weights from unstructured pruning were
    skipped by ideal sparse-aware hardware/kernels (ratio "-1x" of what
    the paper's TensorRT/GPU sparse-execution results assume). `masks` is
    the {module_path: binary_mask} dict returned by
    `models.prune.iterative_prune`. This is NOT what actually runs on
    this sandbox's dense CPU kernels -- see `count_dense_flops` /
    measured latency for that -- it exists purely to separate "the
    architecture's compute requirement" from "hardware constraints of
    this specific sandbox," matching the paper's own hardware-agnostic
    Formula 2.
    """
    if not masks:
        return count_dense_flops(model, seq_len, n_candidates)
    sparsity_lookup = {name: 1.0 - (m.sum().item() / m.numel()) for name, m in masks.items()}
    D = model.hidden_dim
    total = 0.0
    for i, block in enumerate(model.blocks):
        total += _block_flops(block, seq_len, D, sparsity_lookup=sparsity_lookup, block_prefix=f"blocks.{i}")
    total += 2 * n_candidates * D
    return total
