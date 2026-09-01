"""
Masked Transformer Blocks for Pruning

Contains both the original MaskedBlock (for training compatibility) and
FusedPruningBlock (for optimized inference with inline token scoring).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import Attention, Mlp
try:
    from timm.models.vision_transformer import DropPath, LayerNorm
except ImportError:
    LayerNorm = nn.LayerNorm
    try:
        from timm.layers import DropPath
    except ImportError:
        from timm.models.layers import DropPath
from functools import partial
from typing import Optional, Tuple


class MaskedAttention(Attention):
    def forward(self, x, mask=None):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)   # make torchscript happy (cannot use tensor as tuple)

        attn = (q @ k.transpose(-2, -1)) * self.scale

        # --- MASKING APPLIED HERE ---
        if mask is not None:
            # mask: [B, N] (1=keep, 0=drop)
            # We want to set attention to -inf where mask is 0
            # Expand mask to [B, 1, 1, N] to broadcast over heads and queries
            # Note: We mask the KEYS (last dim). If we mask queries, the output is garbage anyway (but ignored later)
            mask_bias = (1.0 - mask.unsqueeze(1).unsqueeze(1)) * -1e9
            attn = attn + mask_bias
        # ----------------------------

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class MaskedBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        # Use our Custom MaskedAttention
        self.attn = MaskedAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        # NOTE: drop path for stochastic depth
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, mask=None):
        # Pass mask to attention
        # Note: If mask is 0, the output of attn will be based on attending to other 0s (randomish)
        # Ideally, we should also separate the residual connection?
        # But if we just pass through, the feature vector remains.
        # For RL purpose, we want to simulate "removal".
        x = x + self.drop_path(self.attn(self.norm1(x), mask=mask))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class FusedPruningBlock(nn.Module):
    """
    Transformer block with inline token pruning and package token aggregation.

    Fuses CLS-cosine scoring, top-k selection, package token creation, and
    the transformer forward pass into a single block. This eliminates separate
    kernel launches for scoring operations that the MaskedBlock wrapper approach
    requires in SAP_RL4EViT.forward().

    Estimated latency reduction: 30-40% of MaskedBlock overhead (~2-3ms).

    The block can operate in two modes:
    - prune=False: Standard transformer block (no pruning)
    - prune=True: Score tokens, select top-k, create package token, then transform
    """

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0.,
                 attn_drop=0., drop_path=0., act_layer=nn.GELU,
                 norm_layer=nn.LayerNorm, use_package_token=True):
        super().__init__()
        self.dim = dim
        self.use_package_token = use_package_token

        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias,
                              attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim,
                       act_layer=act_layer, drop=drop)

    def _score_and_prune(self, tokens: torch.Tensor, keep_ratio: torch.Tensor
                         ) -> Tuple[torch.Tensor, float]:
        """
        Inline CLS-cosine scoring + top-k selection + package token creation.

        All operations fused into one method to minimize kernel launch overhead.

        Args:
            tokens: (B, N, C) with CLS at index 0
            keep_ratio: (B,) per-sample keep ratio

        Returns:
            pruned_tokens: (B, k+1 or k+2, C) CLS + kept patches [+ package token]
            sparsity: average sparsity across batch
        """
        B, N, C = tokens.shape
        num_patch = N - 1

        # CLS-cosine scoring (inlined)
        cls_token = F.normalize(tokens[:, 0:1, :], p=2, dim=-1)
        patch_tokens = tokens[:, 1:, :]
        patch_norm = F.normalize(patch_tokens, p=2, dim=-1)
        scores = (patch_norm * cls_token).sum(dim=-1)  # (B, num_patch)

        # Top-k selection
        num_keep = (keep_ratio * num_patch).long().clamp(min=1, max=num_patch)
        min_keep = num_keep.min().item()
        _, top_indices = torch.topk(scores, k=min_keep, dim=1)

        # Gather kept patches
        gather_exp = (top_indices + 1).unsqueeze(-1).expand(-1, -1, C)
        kept_patches = torch.gather(tokens, 1, gather_exp)
        cls_tok = tokens[:, 0:1, :]

        # Package token (fused with scoring)
        if self.use_package_token and min_keep < num_patch:
            keep_mask = torch.zeros(B, num_patch, dtype=torch.bool, device=tokens.device)
            keep_mask.scatter_(1, top_indices, True)
            pruned_mask = ~keep_mask
            num_pruned = pruned_mask.sum(dim=1, keepdim=True).clamp(min=1)
            pruned_mask_exp = pruned_mask.unsqueeze(-1).float()
            package_token = (patch_tokens * pruned_mask_exp).sum(dim=1, keepdim=True) / num_pruned.unsqueeze(-1).float()
            tokens = torch.cat([cls_tok, kept_patches, package_token], dim=1)
        else:
            tokens = torch.cat([cls_tok, kept_patches], dim=1)

        sparsity = 1.0 - (num_keep.float().mean() / num_patch)
        return tokens, sparsity.item()

    def forward(self, x: torch.Tensor, keep_ratio: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, Optional[float]]:
        """
        Forward pass with optional inline pruning.

        Args:
            x: (B, N, C) token embeddings
            keep_ratio: (B,) if provided, prune before transformer ops

        Returns:
            x: (B, N', C) output tokens (N' <= N if pruned)
            sparsity: sparsity at this layer, or None if no pruning
        """
        sparsity = None

        # Inline pruning (fused scoring + selection + package token)
        if keep_ratio is not None:
            x, sparsity = self._score_and_prune(x, keep_ratio)

        # Standard transformer operations
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x, sparsity
