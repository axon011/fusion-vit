"""
Token Importance Scoring Module

Implements multiple token importance signals for input-adaptive pruning:

1. Attention PageRank (Zero-TPrune, CVPR 2024) - Uses attention graph topology
2. Attention Entropy - Model's uncertainty via attention distribution
3. CLS-Attention Magnitude - Simple sum of CLS-to-patch attention
4. Hessian Sensitivity (HEART-ViT style) - Loss curvature-based importance

References:
- Zero-TPrune: https://arxiv.org/abs/2305.17328 (CVPR 2024)
- HEART-ViT: https://arxiv.org/abs/2512.20120
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List, Literal
from dataclasses import dataclass


@dataclass
class ImportanceConfig:
    damping: float = 0.85
    num_iterations: int = 20
    normalize: bool = True
    exclude_cls: bool = True


class TokenImportanceScorer(nn.Module):
    """
    Unified interface for computing token importance scores.

    Supports multiple signals:
    - 'pagerank': Weighted PageRank on attention graph (Zero-TPrune)
    - 'attention_entropy': Entropy of CLS attention distribution
    - 'cls_attention': Sum of CLS-to-patch attention weights
    - 'hessian': Hessian-based sensitivity (expensive, optional)

    Usage:
        scorer = TokenImportanceScorer(method='pagerank')
        scores = scorer(attention_weights)  # (B, N)
    """

    def __init__(
        self,
        method: Literal[
            "pagerank", "attention_entropy", "cls_attention", "hessian"
        ] = "pagerank",
        config: Optional[ImportanceConfig] = None,
    ):
        super().__init__()
        self.method = method
        self.config = config or ImportanceConfig()

    def forward(
        self,
        attention_weights: torch.Tensor,
        token_features: Optional[torch.Tensor] = None,
        loss_fn: Optional[callable] = None,
    ) -> torch.Tensor:
        """
        Compute token importance scores.

        Args:
            attention_weights: (B, H, N, N) or (B, N, N) attention matrix
            token_features: (B, N, D) token embeddings (for Hessian)
            loss_fn: Loss function (for Hessian)

        Returns:
            scores: (B, N) importance score per token
        """
        if attention_weights.dim() == 4:
            attention_weights = attention_weights.mean(dim=1)

        if self.method == "pagerank":
            return self._compute_pagerank(attention_weights)
        elif self.method == "attention_entropy":
            return self._compute_attention_entropy(attention_weights)
        elif self.method == "cls_attention":
            return self._compute_cls_attention(attention_weights)
        elif self.method == "hessian":
            if token_features is None or loss_fn is None:
                raise ValueError("Hessian method requires token_features and loss_fn")
            return self._compute_hessian(token_features, loss_fn)
        else:
            raise ValueError(f"Unknown method: {self.method}")

    def _compute_pagerank(self, attention: torch.Tensor) -> torch.Tensor:
        """
        Weighted PageRank on attention graph (Zero-TPrune method).

        Args:
            attention: (B, N, N) attention matrix

        Returns:
            scores: (B, N) PageRank scores
        """
        B, N, _ = attention.shape
        device = attention.device

        adj = attention.clone()

        if self.config.exclude_cls:
            adj[:, 0, :] = adj[:, :, 0] = 0
            adj[:, 0, 0] = 1.0

        row_sum = adj.sum(dim=-1, keepdim=True)
        adj = adj / (row_sum + 1e-8)

        scores = torch.ones(B, N, device=device) / N

        damping = self.config.damping
        for _ in range(self.config.num_iterations):
            scores = damping * torch.bmm(
                adj.transpose(1, 2), scores.unsqueeze(-1)
            ).squeeze(-1)
            scores = scores + (1 - damping) / N

        if self.config.exclude_cls:
            scores[:, 0] = 1.0

        if self.config.normalize:
            scores = scores / (scores.sum(dim=-1, keepdim=True) + 1e-8)

        return scores

    def _compute_attention_entropy(self, attention: torch.Tensor) -> torch.Tensor:
        """
        Compute entropy of attention distribution (high entropy = uncertain).

        For CLS token attention: measures model's certainty about important regions.
        Low entropy = model confident = can prune more.
        High entropy = model uncertain = keep more tokens.

        Args:
            attention: (B, N, N) attention matrix

        Returns:
            scores: (B, N) entropy-based importance (inverted)
        """
        B, N, _ = attention.shape

        cls_attention = attention[:, 0, 1:]

        entropy = -torch.sum(cls_attention * torch.log(cls_attention + 1e-8), dim=-1)

        max_entropy = torch.log(
            torch.tensor(N - 1, dtype=torch.float, device=attention.device)
        )
        normalized_entropy = entropy / max_entropy

        importance = 1.0 - normalized_entropy

        scores = torch.zeros(B, N, device=attention.device)
        scores[:, 0] = 1.0
        scores[:, 1:] = importance.unsqueeze(1).expand(-1, N - 1)

        return scores

    def _compute_cls_attention(self, attention: torch.Tensor) -> torch.Tensor:
        """
        Simple CLS-to-patch attention magnitude.

        Args:
            attention: (B, N, N) attention matrix

        Returns:
            scores: (B, N) attention magnitude scores
        """
        B, N, _ = attention.shape

        patch_to_cls = attention[:, 1:, 0]

        scores = torch.zeros(B, N, device=attention.device)
        scores[:, 0] = 1.0
        scores[:, 1:] = patch_to_cls

        if self.config.normalize:
            scores = scores / (scores.sum(dim=-1, keepdim=True) + 1e-8)

        return scores

    def _compute_hessian(
        self,
        token_features: torch.Tensor,
        loss_fn: callable,
    ) -> torch.Tensor:
        """
        Hessian-based token sensitivity (HEART-ViT method).

        Uses Hessian-vector product via Pearlmutter's trick.
        Importance = z^T @ H @ z (curvature along token direction).

        WARNING: Expensive - requires 2 backward passes.

        Args:
            token_features: (B, N, D) token embeddings
            loss_fn: Function that computes loss from features

        Returns:
            scores: (B, N) Hessian-based importance
        """
        B, N, D = token_features.shape
        device = token_features.device

        token_features = token_features.detach().requires_grad_(True)

        loss = loss_fn(token_features)

        grad = torch.autograd.grad(
            loss.sum(),
            token_features,
            create_graph=True,
        )[0]

        scores = torch.zeros(B, N, device=device)

        for i in range(N):
            token_i = token_features[:, i, :]
            grad_i = grad[:, i, :]

            hvp = torch.autograd.grad(
                grad_i.sum(),
                token_features,
                grad_outputs=token_i,
                retain_graph=True,
            )[0][:, i, :]

            scores[:, i] = (token_i * hvp).sum(dim=-1)

        if self.config.normalize:
            scores = scores / (scores.sum(dim=-1, keepdim=True) + 1e-8)

        return scores


class AttentionHook:
    """
    Hook manager for capturing attention weights during forward pass.

    Usage:
        hook = AttentionHook(model.blocks, layer_indices=[0, 1, 2])
        with hook:
            output = model(images)
        attention = hook.get_attention()  # Dict[int, Tensor]
    """

    def __init__(
        self,
        blocks: nn.ModuleList,
        layer_indices: Optional[List[int]] = None,
    ):
        self.blocks = blocks
        self.layer_indices = layer_indices or list(range(len(blocks)))
        self._hooks = []
        self._attention_cache: Dict[int, torch.Tensor] = {}

    def _make_hook(self, layer_idx: int):
        def hook(module, input, output):
            x = input[0]
            B, N, C = x.shape

            qkv = module.qkv(x)
            qkv = qkv.reshape(B, N, 3, module.num_heads, C // module.num_heads)
            qkv = qkv.permute(2, 0, 3, 1, 4)
            q, k, _ = qkv.unbind(0)

            scale = (C // module.num_heads) ** -0.5
            attn = (q @ k.transpose(-2, -1)) * scale
            attn = attn.softmax(dim=-1)

            self._attention_cache[layer_idx] = attn.detach()

        return hook

    def __enter__(self):
        self._hooks = []
        self._attention_cache = {}

        for idx in self.layer_indices:
            if idx < len(self.blocks):
                blk = self.blocks[idx]
                if hasattr(blk, "attn"):
                    hook = blk.attn.register_forward_hook(self._make_hook(idx))
                    self._hooks.append(hook)
        return self

    def __exit__(self, *args):
        for hook in self._hooks:
            hook.remove()
        self._hooks = []

    def get_attention(self, layer_idx: Optional[int] = None) -> torch.Tensor:
        """
        Get cached attention weights.

        Args:
            layer_idx: Specific layer, or None for averaged across all cached layers

        Returns:
            attention: (B, H, N, N) or averaged
        """
        if layer_idx is not None:
            return self._attention_cache.get(layer_idx, None)

        if not self._attention_cache:
            return None

        attentions = list(self._attention_cache.values())
        return torch.stack(attentions, dim=0).mean(dim=0)

    def get_aggregated_attention(
        self, aggregation: Literal["mean", "max", "last"] = "mean"
    ) -> torch.Tensor:
        """
        Get aggregated attention across cached layers.

        Args:
            aggregation: How to combine attention from multiple layers

        Returns:
            attention: (B, H, N, N) aggregated attention
        """
        if not self._attention_cache:
            return None

        attentions = list(self._attention_cache.values())

        if aggregation == "mean":
            return torch.stack(attentions, dim=0).mean(dim=0)
        elif aggregation == "max":
            return torch.stack(attentions, dim=0).max(dim=0)[0]
        elif aggregation == "last":
            return attentions[-1]
        else:
            raise ValueError(f"Unknown aggregation: {aggregation}")


class ImportanceToKeepRatio:
    """
    Map token importance scores to keep ratios.

    Strategies:
    - 'direct': Use importance directly as keep ratio
    - 'threshold': Keep tokens above threshold
    - 'percentile': Keep top-k% tokens
    - 'lookup': Use pre-computed lookup table
    """

    def __init__(
        self,
        strategy: Literal["direct", "threshold", "percentile", "lookup"] = "percentile",
        min_keep: float = 0.3,
        max_keep: float = 0.9,
        threshold: float = 0.5,
        percentile: float = 0.5,
        lookup_table: Optional[Dict[float, float]] = None,
    ):
        self.strategy = strategy
        self.min_keep = min_keep
        self.max_keep = max_keep
        self.threshold = threshold
        self.percentile = percentile
        self.lookup_table = lookup_table

    def __call__(self, importance: torch.Tensor) -> torch.Tensor:
        """
        Compute keep ratio from importance scores.

        Args:
            importance: (B, N) token importance scores

        Returns:
            keep_ratio: (B,) keep ratio per sample
        """
        if self.strategy == "direct":
            keep_ratio = importance.mean(dim=-1)
        elif self.strategy == "threshold":
            keep_ratio = (importance > self.threshold).float().mean(dim=-1)
        elif self.strategy == "percentile":
            B = importance.shape[0]
            keep_ratio = torch.zeros(B, device=importance.device)
            for i in range(B):
                k = int(self.percentile * importance.shape[1])
                topk_vals, _ = importance[i].topk(k)
                keep_ratio[i] = topk_vals.mean()
        elif self.strategy == "lookup":
            avg_importance = importance.mean(dim=-1).cpu().numpy()
            keep_ratio = torch.zeros(importance.shape[0], device=importance.device)
            for i, imp in enumerate(avg_importance):
                for threshold, ratio in sorted(self.lookup_table.items()):
                    if imp <= threshold:
                        keep_ratio[i] = ratio
                        break
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

        return torch.clamp(keep_ratio, self.min_keep, self.max_keep)


def compute_all_signals(
    attention: torch.Tensor,
    token_features: Optional[torch.Tensor] = None,
    loss_fn: Optional[callable] = None,
) -> Dict[str, torch.Tensor]:
    """
    Compute all importance signals for comparison.

    Args:
        attention: (B, N, N) attention matrix
        token_features: Optional, for Hessian
        loss_fn: Optional, for Hessian

    Returns:
        Dict with keys: 'pagerank', 'attention_entropy', 'cls_attention', and optionally 'hessian'
    """
    results = {}

    pagerank_scorer = TokenImportanceScorer(method="pagerank")
    results["pagerank"] = pagerank_scorer(attention)

    entropy_scorer = TokenImportanceScorer(method="attention_entropy")
    results["attention_entropy"] = entropy_scorer(attention)

    cls_scorer = TokenImportanceScorer(method="cls_attention")
    results["cls_attention"] = cls_scorer(attention)

    if token_features is not None and loss_fn is not None:
        hessian_scorer = TokenImportanceScorer(method="hessian")
        results["hessian"] = hessian_scorer(attention, token_features, loss_fn)

    return results
