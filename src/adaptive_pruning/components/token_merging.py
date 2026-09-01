"""
Token Merging (ToMe-Style) for Vision Transformers

Instead of discarding low-importance tokens (hard pruning), similar tokens
are merged using bipartite soft matching. This preserves information from
all tokens while reducing the sequence length.

Reference:
    - Token Merging: Your ViT But Faster (Bolya et al., ICLR 2023)
    - Adaptive Token Merging (ATM, 2025) - layer-dependent thresholds

Key differences from hard pruning:
    - No information loss: merged tokens carry combined representations
    - Bipartite matching: tokens are paired by cosine similarity
    - Size-aware: prevents merging two already-large tokens
    - Layer-dependent: early layers merge less aggressively

Overhead: O(N^2 * C) for similarity matrix, but N is already small after
earlier pruning layers (e.g., ~80 tokens at layer 6).
"""

import torch
import torch.nn.functional as F
from typing import Tuple, Optional


def bipartite_soft_matching(
    metric: torch.Tensor,
    r: int,
    size: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Bipartite soft matching for token merging (ToMe algorithm).

    Partitions tokens into two sets (alternating), computes pairwise
    cosine similarity, and greedily matches the r most similar pairs.

    Args:
        metric: (B, N, C) token features for similarity computation
        r: Number of tokens to merge (reduce sequence by r)
        size: (B, N) token sizes for size-aware matching

    Returns:
        merge_indices: (B, N-r) indices for gathering merged tokens
        unmerge_info: (B, N-r) weights for weighted averaging
    """
    B, N, C = metric.shape

    if r <= 0 or r >= N:
        # No merging needed
        return torch.arange(N, device=metric.device).unsqueeze(0).expand(B, -1), None

    # Partition into two sets (alternating indices for simplicity)
    # Set A: even indices, Set B: odd indices
    a_idx = torch.arange(0, N, 2, device=metric.device)
    b_idx = torch.arange(1, N, 2, device=metric.device)

    # Ensure we have enough tokens in each set
    if len(a_idx) < r or len(b_idx) < r:
        r = min(len(a_idx), len(b_idx))
        if r <= 0:
            return torch.arange(N, device=metric.device).unsqueeze(0).expand(B, -1), None

    # Extract features for each set
    a_tokens = metric[:, a_idx]  # (B, Na, C)
    b_tokens = metric[:, b_idx]  # (B, Nb, C)

    # Compute cosine similarity between sets A and B
    a_norm = F.normalize(a_tokens, p=2, dim=-1)
    b_norm = F.normalize(b_tokens, p=2, dim=-1)
    similarity = a_norm @ b_norm.transpose(-1, -2)  # (B, Na, Nb)

    # Size-aware penalty: discourage merging two large tokens
    if size is not None:
        a_size = size[:, a_idx].unsqueeze(-1)  # (B, Na, 1)
        b_size = size[:, b_idx].unsqueeze(-2)  # (B, 1, Nb)
        # Penalize pairs where both tokens are large
        size_penalty = (a_size * b_size).sqrt()
        similarity = similarity / size_penalty.clamp(min=1.0)

    # Greedy matching: find top-r most similar pairs
    # For each token in A, find its best match in B
    max_sim, max_idx = similarity.max(dim=-1)  # (B, Na), (B, Na)

    # Select top-r pairs by similarity
    _, top_r = max_sim.topk(r, dim=-1)  # (B, r)

    return a_idx, b_idx, top_r, max_idx


def merge_tokens(
    tokens: torch.Tensor,
    r: int,
    cls_token: bool = True,
    size: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Merge r tokens using bipartite soft matching (ToMe).

    Reduces sequence length from N to N-r by merging similar token pairs
    via weighted averaging. Uses a batched approach that ensures uniform
    output token counts across all samples.

    The algorithm:
    1. Split patch tokens into sets A (even indices) and B (odd indices)
    2. Each A-token finds its most similar B-token
    3. Top-r most similar A-tokens are selected for merging
    4. Each selected A-token is merged with its matched B-token (weighted avg)
    5. Unselected A-tokens + all B-tokens + merged tokens form the output

    Note: When different A-tokens match the same B-token, that B-token gets
    merged with only the highest-similarity A-token. The other A-token that
    matched it stays unmerged but the B-token is "consumed" only once. To
    ensure uniform batch sizes, we keep all B-tokens and only remove r
    A-tokens (replacing them with merged A+B representations that are
    added to the kept set).

    Args:
        tokens: (B, N, C) input tokens (CLS at index 0 if cls_token=True)
        r: Number of tokens to merge (A-set reduces by r)
        cls_token: If True, CLS token at index 0 is excluded from merging
        size: (B, N) optional token sizes for weighted merging

    Returns:
        merged_tokens: (B, N-r, C) output tokens
        new_size: (B, N-r) updated token sizes
    """
    B, N, C = tokens.shape

    if r <= 0:
        return tokens, size

    # Separate CLS if present
    if cls_token:
        cls = tokens[:, 0:1, :]
        patch_tokens = tokens[:, 1:, :]
        if size is not None:
            cls_size = size[:, 0:1]
            patch_size = size[:, 1:]
        else:
            patch_size = torch.ones(B, N - 1, device=tokens.device)
    else:
        patch_tokens = tokens
        patch_size = size if size is not None else torch.ones(B, N, device=tokens.device)
        cls = None

    Np = patch_tokens.shape[1]
    if r >= Np:
        r = Np - 1

    if r <= 0:
        return tokens, size

    # Bipartite partition: A = source (will be merged into B), B = destination
    a_idx = torch.arange(0, Np, 2, device=tokens.device)
    b_idx = torch.arange(1, Np, 2, device=tokens.device)

    Na, Nb = len(a_idx), len(b_idx)
    r = min(r, Na)  # Can only merge up to Na tokens from A-set

    if r <= 0:
        return tokens, size

    # Extract A and B token features + sizes
    a_tokens = patch_tokens[:, a_idx]  # (B, Na, C)
    b_tokens = patch_tokens[:, b_idx]  # (B, Nb, C)
    a_size = patch_size[:, a_idx]      # (B, Na)
    b_size = patch_size[:, b_idx]      # (B, Nb)

    # Cosine similarity: A x B
    a_norm = F.normalize(a_tokens, p=2, dim=-1)
    b_norm = F.normalize(b_tokens, p=2, dim=-1)
    similarity = a_norm @ b_norm.transpose(-1, -2)  # (B, Na, Nb)

    # Size-aware penalty
    size_penalty = (a_size.unsqueeze(-1) * b_size.unsqueeze(-2)).sqrt()
    similarity = similarity / size_penalty.clamp(min=1.0)

    # Each A-token finds its best B-match
    max_sim, best_b_for_a = similarity.max(dim=-1)  # (B, Na), (B, Na)

    # Select top-r A-tokens with highest similarity (to be merged)
    _, merge_a_local = max_sim.topk(r, dim=-1)  # (B, r)

    # Build keep mask for A-set (uniform across batch: r tokens removed)
    # All samples remove exactly r tokens from A, so output is uniform
    a_keep_mask = torch.ones(B, Na, dtype=torch.bool, device=tokens.device)
    a_keep_mask.scatter_(1, merge_a_local, False)  # (B, Na)

    # Kept A-tokens: (B, Na-r, C)
    # Use a fixed output size by selecting the first Na-r kept indices per sample
    num_kept_a = Na - r

    # Gather kept A-tokens using mask -> padded gather for uniform batch output
    # Convert mask to indices
    kept_a_indices = torch.zeros(B, num_kept_a, dtype=torch.long, device=tokens.device)
    for b_i in range(B):
        kept_idx = torch.nonzero(a_keep_mask[b_i], as_tuple=True)[0][:num_kept_a]
        kept_a_indices[b_i] = kept_idx

    kept_a_feat = torch.gather(a_tokens, 1, kept_a_indices.unsqueeze(-1).expand(-1, -1, C))
    kept_a_sz = torch.gather(a_size, 1, kept_a_indices)

    # Compute merged tokens: weighted average of A[merge] + B[best_match]
    merge_a_feat = torch.gather(a_tokens, 1, merge_a_local.unsqueeze(-1).expand(-1, -1, C))  # (B, r, C)
    merge_a_sz = torch.gather(a_size, 1, merge_a_local).unsqueeze(-1)  # (B, r, 1)

    # Get matched B-token indices for merged A-tokens
    matched_b_local = torch.gather(best_b_for_a, 1, merge_a_local)  # (B, r)
    merge_b_feat = torch.gather(b_tokens, 1, matched_b_local.unsqueeze(-1).expand(-1, -1, C))  # (B, r, C)
    merge_b_sz = torch.gather(b_size, 1, matched_b_local).unsqueeze(-1)  # (B, r, 1)

    # Weighted average merge
    merged_feat = (merge_a_feat * merge_a_sz + merge_b_feat * merge_b_sz) / (merge_a_sz + merge_b_sz)  # (B, r, C)
    merged_sz = (merge_a_sz + merge_b_sz).squeeze(-1)  # (B, r)

    # Output: kept_A + all_B + merged = (Na-r) + Nb + r = Na + Nb = Np
    # Wait, that's not reducing! We need to REPLACE the matched B-tokens too.
    #
    # Correct approach: merged token replaces BOTH the A-token and B-token.
    # So output = kept_A + kept_B + merged = (Na-r) + (Nb - unique_merged_B) + r
    # But unique_merged_B may vary per sample. For uniform output:
    #
    # Simpler: merged replaces the A-token. B-tokens are untouched.
    # Output = kept_A + merged_AB + all_B = (Na-r) + r + Nb = Na + Nb = Np (no reduction!)
    #
    # To actually reduce: merged replaces BOTH A and B.
    # Output = kept_A + all_B_minus_matched + merged = (Na-r) + (Nb-?) + r
    # This is non-uniform if duplicate B matches exist.
    #
    # ToMe solution: each merged token replaces the A-token only. The B-token
    # ABSORBS the A-token (B becomes B+A, weighted). So we modify B in-place.
    # Output = kept_A + modified_B = (Na-r) + Nb = Np - r. Correct!

    # Absorb merged A into B: scatter-add weighted contributions
    new_b_tokens = b_tokens.clone()  # (B, Nb, C)
    new_b_size = b_size.clone()      # (B, Nb)

    # For each merged pair, update the destination B-token
    for b_i in range(B):
        for j in range(r):
            b_local = matched_b_local[b_i, j].item()
            a_s = merge_a_sz[b_i, j, 0].item()
            b_s = new_b_size[b_i, b_local].item()
            total = a_s + b_s
            # Weighted update
            new_b_tokens[b_i, b_local] = (
                new_b_tokens[b_i, b_local] * b_s + merge_a_feat[b_i, j] * a_s
            ) / total
            new_b_size[b_i, b_local] = total

    # Output: kept_A + modified_B = (Na-r) + Nb = Np - r
    out_patches = torch.cat([kept_a_feat, new_b_tokens], dim=1)  # (B, Np-r, C)
    out_sizes = torch.cat([kept_a_sz, new_b_size], dim=1)        # (B, Np-r)

    # Prepend CLS
    if cls is not None:
        out_tokens = torch.cat([cls, out_patches], dim=1)
        out_sz = torch.cat([
            size[:, 0:1] if size is not None else torch.ones(B, 1, device=tokens.device),
            out_sizes
        ], dim=1)
    else:
        out_tokens = out_patches
        out_sz = out_sizes

    return out_tokens, out_sz


def get_merge_ratio(layer_idx: int, total_layers: int = 12,
                    base_ratio: float = 0.5, decay: str = 'exponential') -> float:
    """
    Get layer-dependent merge ratio (ATM-style).

    Early layers merge less aggressively, later layers more aggressively.
    This follows the ATM paper's finding that early layers need more tokens
    for representation learning.

    Args:
        layer_idx: Current layer index (0-indexed)
        total_layers: Total number of layers
        base_ratio: Maximum merge ratio at the deepest layer
        decay: 'exponential' or 'linear'

    Returns:
        merge_ratio: Fraction of tokens to merge at this layer [0, base_ratio]
    """
    progress = layer_idx / max(total_layers - 1, 1)

    if decay == 'exponential':
        # Exponential: slow start, aggressive at end
        return base_ratio * (1 - (1 - progress) ** 3)
    elif decay == 'linear':
        return base_ratio * progress
    else:
        return base_ratio
