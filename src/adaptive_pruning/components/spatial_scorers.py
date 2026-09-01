"""
Spatial Complexity Signals for Token Pruning Rate Determination.

This module provides signals that determine HOW MANY tokens to prune,
not WHICH tokens to keep. The latter is handled by token importance scoring
(e.g., CLS-attention, cosine similarity).

Signals:
    - Token Similarity: Mean pairwise cosine similarity of patch embeddings.
      High similarity = redundant patches = prune MORE (lower keep_ratio).
    - Pixel Entropy: Shannon entropy of grayscale histogram.
      High entropy = complex texture = keep MORE (higher keep_ratio).
    - Attention Entropy: CLS-to-patch attention entropy.
      High entropy = diffuse attention = uncertain = keep MORE.
    - Random: Baseline random complexity signal.

Key Design:
    - All signals are normalized to [0, 1] for consistent interpretation.
    - High signal value → keep MORE tokens (inverse mapping for token similarity).
    - Scorers integrate with SimpleSAP via hooks or direct computation.

Phase 6a-Extended: Ablation study to validate which spatial signal is optimal.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from abc import ABC, abstractmethod
from typing import Optional, List, Dict
from dataclasses import dataclass


@dataclass
class SpatialScorerConfig:
    normalize: bool = True
    inverse: bool = False
    min_val: float = 0.0
    max_val: float = 1.0


class SpatialComplexityScorer(ABC):
    """
    Abstract base class for spatial complexity signals.

    Output interpretation:
        - High complexity → keep MORE tokens (harder image, need more info)
        - Low complexity → can prune MORE tokens (easier image, redundant)

    Some signals (like token similarity) need inversion:
        - High token similarity = redundant = LOW complexity
    """

    def __init__(self, config: Optional[SpatialScorerConfig] = None):
        self.config = config or SpatialScorerConfig()

    @abstractmethod
    def compute(self, *args, **kwargs) -> torch.Tensor:
        """
        Compute spatial complexity signal.

        Returns:
            complexity: (B,) tensor in [0, 1]
        """
        pass

    def _normalize(self, values: torch.Tensor) -> torch.Tensor:
        """Normalize to [0, 1] using min-max or fixed range."""
        if not self.config.normalize:
            return values

        if self.config.min_val != 0.0 or self.config.max_val != 1.0:
            values = (values - self.config.min_val) / (
                self.config.max_val - self.config.min_val + 1e-8
            )

        values = torch.clamp(values, 0.0, 1.0)

        if self.config.inverse:
            values = 1.0 - values

        return values

    def reset(self):
        """Reset any cached state (for stateful scorers like attention hooks)."""
        pass


class TokenSimilarityScorer(SpatialComplexityScorer):
    """
    Compute spatial complexity from token pairwise cosine similarity.

    Rationale:
        - High similarity = many redundant patches = LOW complexity
        - Low similarity = diverse patches = HIGH complexity

    After Block 2, patch embeddings capture semantic information.
    Similar patches indicate spatial redundancy.

    Interpretation:
        - High TokSim → prune MORE (many similar patches)
        - Low TokSim → keep MORE (diverse, informative patches)

    Note: This scorer requires access to intermediate tokens (after Block 2).
    """

    def __init__(
        self,
        config: Optional[SpatialScorerConfig] = None,
        block_idx: int = 2,
        expected_range: tuple = (0.10, 0.70),
    ):
        config = config or SpatialScorerConfig(
            normalize=True,
            inverse=True,
            min_val=expected_range[0],
            max_val=expected_range[1],
        )
        super().__init__(config)
        self.block_idx = block_idx
        self.expected_range = expected_range

    def compute(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Compute mean pairwise cosine similarity of patch tokens.

        Args:
            tokens: (B, N, C) token embeddings after block_idx
                    Expected: CLS at index 0, patches at 1:

        Returns:
            complexity: (B,) normalized complexity (inverted similarity)
        """
        B = tokens.shape[0]
        device = tokens.device

        patch_tokens = tokens[:, 1:, :]

        patch_norm = F.normalize(patch_tokens, p=2, dim=-1)

        sim_matrix = torch.bmm(patch_norm, patch_norm.transpose(1, 2))

        N = patch_tokens.shape[1]
        mask = torch.triu(torch.ones(N, N, device=device), diagonal=1).bool()

        similarities = []
        for b in range(B):
            upper_tri = sim_matrix[b][mask]
            similarities.append(upper_tri.mean())

        tok_sim = torch.stack(similarities)

        complexity = self._normalize(tok_sim)

        return complexity

    def compute_from_model(
        self,
        model: nn.Module,
        images: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute token similarity by running through model up to block_idx.

        Args:
            model: ViT model with patch_embed, cls_token, pos_embed, blocks
            images: (B, 3, H, W) input images

        Returns:
            complexity: (B,) normalized complexity
        """
        with torch.no_grad():
            tokens = model.patch_embed(images)
            B = tokens.shape[0]
            cls_tokens = model.cls_token.expand(B, -1, -1)
            tokens = torch.cat((cls_tokens, tokens), dim=1)
            tokens = tokens + model.pos_embed

            for i in range(self.block_idx + 1):
                tokens = model.blocks[i](tokens)

            return self.compute(tokens)


class PixelEntropyScorer(SpatialComplexityScorer):
    """
    Compute spatial complexity from grayscale pixel histogram entropy.

    Rationale:
        - High entropy = complex texture / many edges = HIGH complexity
        - Low entropy = simple / uniform regions = LOW complexity

    Uses Sobel edge density (same as EnhancedShannonEntropy).

    Interpretation:
        - High PixEnt → keep MORE (complex image)
        - Low PixEnt → prune MORE (simple image)
    """

    def __init__(
        self,
        config: Optional[SpatialScorerConfig] = None,
        use_edges: bool = True,
        temperature: float = 1.0,
    ):
        config = config or SpatialScorerConfig(
            normalize=True,
            inverse=False,
        )
        super().__init__(config)
        self.use_edges = use_edges
        self.temperature = temperature

        self.sobel_x = None
        self.sobel_y = None

    def _init_sobel(self, device: torch.device, dtype: torch.dtype):
        if self.sobel_x is None:
            self.sobel_x = torch.tensor(
                [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=dtype, device=device
            ).view(1, 1, 3, 3)
            self.sobel_y = torch.tensor(
                [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=dtype, device=device
            ).view(1, 1, 3, 3)

    def compute(self, images: torch.Tensor) -> torch.Tensor:
        """
        Compute edge-density based complexity.

        Args:
            images: (B, 3, H, W) normalized images

        Returns:
            complexity: (B,) normalized complexity
        """
        if self.use_edges:
            return self._compute_edge_density(images)
        else:
            return self._compute_histogram_entropy(images)

    def _compute_edge_density(self, images: torch.Tensor) -> torch.Tensor:
        """Sobel edge density (same as EnhancedShannonEntropy)."""
        B = images.shape[0]
        device = images.device
        dtype = images.dtype

        self._init_sobel(device, dtype)

        gray = (
            0.2126 * images[:, 0:1] + 0.7152 * images[:, 1:2] + 0.0722 * images[:, 2:3]
        )

        grad_x = F.conv2d(gray, self.sobel_x, padding=1)
        grad_y = F.conv2d(gray, self.sobel_y, padding=1)

        magnitude = torch.sqrt(grad_x.pow(2) + grad_y.pow(2) + 1e-6)

        edge_map = torch.sigmoid(magnitude - 1.0)

        density = edge_map.mean(dim=[1, 2, 3])

        complexity = torch.sqrt(density + 1e-6)

        if self.temperature != 1.0:
            centered = (complexity - 0.5) * self.temperature
            complexity = torch.sigmoid(centered)

        return self._normalize(complexity)

    def _compute_histogram_entropy(self, images: torch.Tensor) -> torch.Tensor:
        """Shannon entropy of grayscale histogram."""
        B = images.shape[0]

        gray = 0.299 * images[:, 0] + 0.587 * images[:, 1] + 0.114 * images[:, 2]

        entropies = []
        for i in range(B):
            img = gray[i].cpu().numpy().flatten()
            img_uint8 = np.clip(
                (img - img.min()) / (img.max() - img.min() + 1e-8) * 255, 0, 255
            ).astype(np.uint8)
            hist, _ = np.histogram(img_uint8, bins=256, range=(0, 255))
            hist = hist.astype(np.float64)
            hist = hist / (hist.sum() + 1e-8)
            hist = hist[hist > 0]
            entropy = -np.sum(hist * np.log2(hist + 1e-10))
            entropies.append(entropy)

        entropy_tensor = torch.tensor(
            entropies, dtype=images.dtype, device=images.device
        )

        return self._normalize(entropy_tensor)


class AttentionEntropyScorer(SpatialComplexityScorer):
    """
    Compute spatial complexity from CLS-to-patch attention entropy.

    Rationale:
        - High attention entropy = diffuse attention = uncertain = HIGH complexity
        - Low attention entropy = focused attention = confident = LOW complexity

    Uses AttentionEntropyEstimator internally.

    Interpretation:
        - High AttnEnt → keep MORE (model uncertain)
        - Low AttnEnt → prune MORE (model confident)
    """

    def __init__(
        self,
        config: Optional[SpatialScorerConfig] = None,
        block_indices: List[int] = [0, 1],
        aggregation: str = "mean",
        num_patches: int = 196,
    ):
        config = config or SpatialScorerConfig(
            normalize=True,
            inverse=False,
        )
        super().__init__(config)
        self.block_indices = block_indices
        self.aggregation = aggregation
        self.num_patches = num_patches

        import math

        self.max_entropy = math.log(num_patches)

        self._hooks = []
        self._captured_attns: List[Optional[torch.Tensor]] = []

    def install_hooks(self, blocks: nn.ModuleList) -> None:
        """Install forward hooks on specified blocks."""
        self.remove_hooks()
        self._captured_attns = [None] * (max(self.block_indices) + 1)

        for idx in self.block_indices:
            if idx < len(blocks):
                hook = blocks[idx].attn.register_forward_hook(self._make_hook(idx))
                self._hooks.append(hook)

    def _make_hook(self, block_idx: int):
        def hook_fn(module, input, output):
            x = input[0]
            B, N, C = x.shape
            qkv = (
                module.qkv(x)
                .reshape(B, N, 3, module.num_heads, C // module.num_heads)
                .permute(2, 0, 3, 1, 4)
            )
            q, k, _ = qkv.unbind(0)
            scale = (C // module.num_heads) ** -0.5
            attn = (q @ k.transpose(-2, -1)) * scale
            attn = attn.softmax(dim=-1)
            self._captured_attns[block_idx] = attn.detach()

        return hook_fn

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def reset(self):
        for i in range(len(self._captured_attns)):
            self._captured_attns[i] = None

    def compute(self, attention: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute attention entropy from captured or provided attention.

        Args:
            attention: Optional (B, H, N, N) attention weights.
                      If None, uses captured attention from hooks.

        Returns:
            complexity: (B,) normalized complexity
        """
        if attention is not None:
            return self._compute_from_attention(attention)

        entropies = []
        for idx in self.block_indices:
            if idx < len(self._captured_attns):
                attn = self._captured_attns[idx]
                if attn is not None:
                    entropies.append(self._compute_entropy(attn))

        if not entropies:
            raise RuntimeError(
                "No attention captured. Call forward pass after install_hooks()."
            )

        if self.aggregation == "mean":
            entropy = torch.stack(entropies, dim=0).mean(dim=0)
        elif self.aggregation == "max":
            entropy = torch.stack(entropies, dim=0).max(dim=0)[0]
        elif self.aggregation == "last":
            entropy = entropies[-1]
        else:
            raise ValueError(f"Unknown aggregation: {self.aggregation}")

        return self._normalize(entropy)

    def _compute_from_attention(self, attention: torch.Tensor) -> torch.Tensor:
        """Compute entropy from provided attention tensor."""
        entropy = self._compute_entropy(attention)
        return self._normalize(entropy)

    def _compute_entropy(self, attention: torch.Tensor) -> torch.Tensor:
        """Compute Shannon entropy of CLS attention distribution."""
        cls_attn = attention[:, :, 0, 1:]
        cls_attn_mean = cls_attn.mean(dim=1)
        entropy = -torch.sum(cls_attn_mean * torch.log(cls_attn_mean + 1e-8), dim=-1)
        entropy = entropy / self.max_entropy
        return torch.clamp(entropy, 0.0, 1.0)


class RandomScorer(SpatialComplexityScorer):
    """
    Random baseline complexity signal.

    Used for ablation to test if any spatial signal provides benefit
    over random selection of keep ratio.
    """

    def __init__(
        self,
        config: Optional[SpatialScorerConfig] = None,
        fixed_value: Optional[float] = None,
    ):
        config = config or SpatialScorerConfig(normalize=True, inverse=False)
        super().__init__(config)
        self.fixed_value = fixed_value

    def compute(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """
        Generate random complexity values.

        Args:
            batch_size: Number of samples
            device: Torch device

        Returns:
            complexity: (B,) random values in [0, 1]
        """
        if self.fixed_value is not None:
            return torch.full((batch_size,), self.fixed_value, device=device)

        return torch.rand(batch_size, device=device)


class FixedScorer(SpatialComplexityScorer):
    """
    Fixed complexity signal (constant for all images).

    Used for baseline comparison against adaptive signals.
    """

    def __init__(
        self,
        fixed_value: float = 0.5,
        config: Optional[SpatialScorerConfig] = None,
    ):
        config = config or SpatialScorerConfig(normalize=True, inverse=False)
        super().__init__(config)
        self.fixed_value = fixed_value

    def compute(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.full((batch_size,), self.fixed_value, device=device)


def get_spatial_scorer(name: str, **kwargs) -> SpatialComplexityScorer:
    """
    Factory function to create spatial scorers by name.

    Args:
        name: 'token_sim', 'pixel_ent', 'attn_ent', 'random', 'fixed'
        **kwargs: Additional arguments passed to scorer constructor

    Returns:
        SpatialComplexityScorer instance
    """
    scorers = {
        "token_sim": TokenSimilarityScorer,
        "pixel_ent": PixelEntropyScorer,
        "attn_ent": AttentionEntropyScorer,
        "attention_entropy": AttentionEntropyScorer,
        "random": RandomScorer,
        "fixed": FixedScorer,
    }

    name_lower = name.lower()
    if name_lower not in scorers:
        raise ValueError(f"Unknown scorer: {name}. Available: {list(scorers.keys())}")

    return scorers[name_lower](**kwargs)
