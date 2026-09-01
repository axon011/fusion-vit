"""
MoDTP-ViT: Mixture-of-Depths Token Pruning Vision Transformer

Phase 6b implementation: Adds a learned token pruning router (Axis 1) to the
SimpleSAP framework (which already has confidence-based early exit as Axis 2).

The router is a small MLP (~12K params) that reads the CLS token after block 2
and predicts a per-image keep_ratio. This replaces the fixed keep_ratio profiles
from SimpleSAP, allowing the model to allocate spatial computation adaptively
based on image content.

Two-axis computation allocation:
    Axis 1 (Spatial): Learned router → per-image token keep_ratio
    Axis 2 (Depth):   Confidence-based early exit at block 9

Starting point: simple_sap_no_rl_balanced.pth (97.27% accuracy)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import os
import types
import numpy as np
from typing import List, Dict, Optional, Tuple

from adaptive_pruning.components.flops import ViTFlopsCounter
from adaptive_pruning.components.early_exit import EarlyExitHead, SpatialPoolExitHead, DepthRouter
from adaptive_pruning.components.token_pruning_router import TokenPruningRouter
from adaptive_pruning.components.unified_router import UnifiedRouter
from adaptive_pruning.components.spatial_scorers import TokenSimilarityScorer


def _proportional_attn_forward(self, x):
    """ToMe-style proportional attention (H3) — drop-in for timm 1.0.x Attention.forward.

    Mirrors timm.models.vision_transformer.Attention.forward exactly; when a
    per-token size tensor is present on ``self._modtp_size`` (shape (B, N)), adds
    ``log(size)`` to the attention logits over the KEY dimension before softmax, so
    a merged token that stands for k patches is attended to as if k tokens remained.
    The bias is built out-of-place (no autograd in-place hazard) and is constant
    w.r.t. model parameters. When the size is ``None`` (before the first merge or
    after a prune reset) the result is bit-identical to the stock forward.

    Bound per Attention instance via types.MethodType, so no submodules or
    parameters are added and state_dict keys are unchanged.
    """
    B, N, C = x.shape
    # version-robust attribute access: timm 1.0.x Attention has head_dim/q_norm/k_norm/
    # fused_attn; timm 0.4.x (cluster) has NONE of them -> fall back to the classic
    # explicit-softmax path with locally derived head_dim.
    head_dim = getattr(self, 'head_dim', C // self.num_heads)
    qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    if hasattr(self, 'q_norm'):
        q, k = self.q_norm(q), self.k_norm(k)

    size = getattr(self, '_modtp_size', None)
    attn_bias = None
    if size is not None:
        # log(size) over the key dim; CLS size==1 -> 0. clamp guards size<=0
        # (only reachable via unused paths) so the bias stays finite.
        attn_bias = torch.log(size.clamp(min=1e-6)).to(q.dtype)[:, None, None, :]  # (B,1,1,N)

    if getattr(self, 'fused_attn', False):
        x = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_bias,
            dropout_p=self.attn_drop.p if self.training else 0.,
        )
    else:
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)
        if attn_bias is not None:
            attn = attn + attn_bias
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = attn @ v

    x = x.transpose(1, 2).reshape(B, N, C)
    x = self.proj(x)
    x = self.proj_drop(x)
    return x


# ============================================================
# MoDTP Device Profiles
# ============================================================

MODTP_PROFILES = {
    'performance': {
        'target_keep': 0.85,
        'min_keep': 0.70,
        'max_keep': 0.95,
        'confidence_threshold': 0.99,
        'early_exit': False,
    },
    'balanced': {
        'target_keep': 0.70,
        'min_keep': 0.50,
        'max_keep': 0.90,
        'confidence_threshold': 0.50,
        'target_exit_rate': 0.30,
        'early_exit': True,
    },
    'power_save': {
        'target_keep': 0.50,
        'min_keep': 0.30,
        'max_keep': 0.70,
        'confidence_threshold': 0.40,
        'target_exit_rate': 0.50,
        'early_exit': True,
    },
    # Ablation profiles: exit-only (no token pruning)
    'exit_only_balanced': {
        'target_keep': 1.0,
        'min_keep': 1.0,
        'max_keep': 1.0,
        'confidence_threshold': 0.50,
        'target_exit_rate': 0.30,
        'early_exit': True,
    },
    'exit_only_power_save': {
        'target_keep': 1.0,
        'min_keep': 1.0,
        'max_keep': 1.0,
        'confidence_threshold': 0.40,
        'target_exit_rate': 0.50,
        'early_exit': True,
    },
    # Sequential profiles: manually tuned thresholds for block 8 exit
    'seq_performance': {
        'target_keep': 0.85,
        'min_keep': 0.70,
        'max_keep': 0.95,
        'confidence_threshold': 0.95,
        'confidence_thresholds': [0.95, 0.99],
        'early_exit': True,
    },
    'seq_balanced': {
        'target_keep': 0.70,
        'min_keep': 0.50,
        'max_keep': 0.90,
        'confidence_threshold': 0.80,
        'confidence_thresholds': [0.80, 0.95],
        'target_exit_rate': 0.50,
        'early_exit': True,
    },
    'seq_power_save': {
        'target_keep': 0.50,
        # Decoupled merge<->prune allocation (2026-06-27): merge harder (merge_scale, independent of
        # the prune target) while pruning LESS (raised keep band). At iso accuracy this saves ~2.3pp
        # more FLOPs (~40.1% -> ~42.4% reduction) vs the rigid (1-target_keep)/0.30 coupling, because
        # merging preserves information that pruning discards. Verified local n=5k+n=10k (adopt_ps_decouple).
        'min_keep': 0.50,          # was 0.30 — prune less
        'max_keep': 0.80,          # was 0.70 — prune less
        'merge_scale': 2.0,        # decouple merge from prune target (rigid coupling would give 1.667)
        'confidence_threshold': 0.60,
        'confidence_thresholds': [0.60, 0.80],
        'target_exit_rate': 0.70,
        'early_exit': True,
    },
    # Wide-adaptive profile: forces router to produce genuinely per-image keep ratios
    # by widening the output range. Used with weakened budget loss to prevent collapse.
    'seq_wide_adaptive': {
        'target_keep': 0.70,
        'min_keep': 0.30,
        'max_keep': 0.95,
        'confidence_threshold': 0.80,
        'confidence_thresholds': [0.80, 0.95],
        'target_exit_rate': 0.50,
        'early_exit': True,
    },
}


class MoDTP_ViT(nn.Module):
    """
    Mixture-of-Depths Token Pruning Vision Transformer.

    Extends SimpleSAP with a learned router that predicts per-image keep_ratio
    from the CLS token after an early block. The backbone, pruning logic,
    package token, and early exit are inherited from SimpleSAP.

    Usage:
        model = MoDTP_ViT(num_classes=10, device_mode='balanced')
        model.load_from_simple_sap('models/checkpoints/simple_sap_no_rl_balanced.pth')
        logits, info = model(images)
    """

    def __init__(
        self,
        base_model_name: str = 'vit_tiny_patch16_224',
        prune_layers: List[int] = [3, 6, 9],
        num_classes: int = 10,
        device_mode: str = 'balanced',
        early_exit_layer: int = 9,
        early_exit_layers: Optional[List[int]] = None,
        use_package_token: bool = True,
        scoring: str = 'attention',
        router_hidden_dim: int = 64,
        router_block_idx: int = 2,
        use_unified_router: bool = False,
        merge_r: int = 0,
        merge_block: int = 2,
        use_proportional_attn: bool = False,
    ):
        super().__init__()

        self.prune_layers = set(prune_layers)
        self.prune_layers_sorted = sorted(prune_layers)
        self.num_classes = num_classes
        self.use_package_token = use_package_token
        self.scoring = scoring
        self.router_block_idx = router_block_idx
        self.merge_r = merge_r
        self.merge_block = merge_block
        # Trajectory merge: list of blocks at which to cascade-merge toward a target
        # set by keep_ratio. If None, use single-point merge at merge_block.
        self.trajectory_blocks = None  # e.g. [3, 5, 7]
        self.trajectory_target_block = None  # where to hit target; typically first exit layer
        self.use_exit_conditioned_pruning = True
        # Lever-1 token-concentration training: when set to a float (during the P4 "concentrate"
        # forward), it overrides the merge profile_scale to force aggressive merging, so the backbone
        # learns to route class information into fewer tokens -> raises the extractable-redundancy
        # ceiling. None = off (normal forward, byte-identical behaviour).
        self._concentrate_scale = None
        self.use_entropy_adaptive_merge = True
        self.use_merge_aware_exit = True

        # ARM (Attention-Role-aware Merge): opt-in novel merge algorithm.
        # Uses V × K similarity instead of ToMe's K-only similarity.
        # When False (default): exact ToMe-style merge. Zero behavior change.
        self.use_arm_merge = False
        self._cached_kv = None  # populated by hook when use_arm_merge=True
        self._arm_hook_handle = None

        # Position-aware merging: weight merge scores by spatial locality.
        # Rationale: spatially nearby patches more likely share semantic content.
        # When False (default): exact ToMe-style, no spatial term.
        self.use_position_aware_merge = False
        self.position_sigma = 5.0  # larger = more global, smaller = more local
        self._position_grid_size = 14  # 14x14 = 196 patches for 224/16

        # Cluster merging: break bipartite pairing, allow multi-token clusters.
        # When enabled, tokens in the same high-similarity chain all merge into one.
        # Novel vs ToMe: ToMe pairs 1-to-1, cluster absorbs N-to-1 in dense regions.
        self.use_cluster_merge = False
        self.cluster_threshold = 0.5  # min similarity to join a cluster

        # Proportional attention (H3, ToMe-style): opt-in. When True, merged tokens
        # bias attention by +log(size) over the key dim and the merge average is
        # size-weighted. Parameter-free; patches each block attn's bound forward
        # (no state_dict change). Default False => exact prior behaviour. The install
        # happens after the backbone blocks are attached (end of __init__).
        self.use_proportional_attn = use_proportional_attn

        # Multi-exit configuration
        if early_exit_layers is not None:
            self.early_exit_layers = sorted(early_exit_layers)
        else:
            self.early_exit_layers = [early_exit_layer]
        self.early_exit_layer = self.early_exit_layers[-1]  # backward compat
        self._exit_layer_set = set(self.early_exit_layers)

        # Device profile (sets self._profile, self.device_mode)
        self._profile = MODTP_PROFILES['balanced'].copy()
        self.device_mode = 'balanced'

        # Load backbone ViT (timm blocks directly, same as SimpleSAP)
        backbone = timm.create_model(base_model_name, pretrained=True, num_classes=num_classes)
        self.base_model_name = base_model_name   # kept for per-backbone merge_scale correction

        self.patch_embed = backbone.patch_embed
        self.cls_token = backbone.cls_token
        self.pos_embed = backbone.pos_embed
        self.pos_drop = backbone.pos_drop
        self.norm = backbone.norm
        self.head = backbone.head
        self.embed_dim = backbone.embed_dim
        self.num_heads = backbone.blocks[0].attn.num_heads
        self.blocks = backbone.blocks

        # Multi-exit heads (Axis 2)
        # Shallow exits (< 80% depth) use SpatialPoolExitHead (all tokens),
        # deep exits use EarlyExitHead (CLS only)
        num_blocks = len(self.blocks)
        exit_head_list = []
        for layer_idx in self.early_exit_layers:
            depth_frac = (layer_idx + 1) / num_blocks
            if depth_frac < 0.80:
                exit_head_list.append(SpatialPoolExitHead(self.embed_dim, num_classes))
            else:
                exit_head_list.append(EarlyExitHead(self.embed_dim, num_classes))
        self.exit_heads = nn.ModuleList(exit_head_list)

        # Confidence-only gating (Path B) — no learned depth routers needed
        # Keep depth_routers as empty ModuleList for checkpoint compat
        self.depth_routers = nn.ModuleList()
        self.use_confidence_gating = True
        self.depth_router_detach = False

        # Routing (Axis 1 + Axis 2)
        profile = MODTP_PROFILES[device_mode]
        self.use_unified_router = use_unified_router

        if use_unified_router:
            # Novel: Unified dual-axis router with orthogonality-preserving training
            self.router = UnifiedRouter(
                embed_dim=self.embed_dim,
                hidden_dim=router_hidden_dim,
                min_keep=profile['min_keep'],
                max_keep=profile['max_keep'],
            )
        else:
            # Legacy: separate token pruning router
            self.router = TokenPruningRouter(
                embed_dim=self.embed_dim,
                hidden_dim=router_hidden_dim,
                min_keep=profile['min_keep'],
                max_keep=profile['max_keep'],
            )

        # Soft mask temperature for differentiable training (Phase 6c)
        self.soft_mask_temperature = 5.0

        # Token similarity scorer for auxiliary supervision (Phase 6d)
        self.token_sim_scorer = TokenSimilarityScorer()

        # Per-block inline merge routers: each reads current CLS token and outputs
        # a merge ratio for that block. Enables truly per-image per-block adaptive merging.
        # Only created when use_inline_merge_routers=True and trajectory_blocks is set.
        self.use_inline_merge_routers = False
        self.inline_merge_routers = nn.ModuleDict()
        self._inline_merge_target = 0.70

        # FLOPs counter
        self.flops_counter = ViTFlopsCounter(base_model_name)

        # Attention hook state (for token scoring)
        self._last_attn_weights = None
        self._attn_hook = None

        # Now apply profile (after router exists)
        self.set_device_mode(device_mode)

        # Proportional attention: patch block attentions only when enabled, so the
        # flag-off path leaves the backbone blocks (and their state_dict) untouched.
        if self.use_proportional_attn:
            self._install_proportional_attn()

        del backbone

    # ============================================================
    # Profile management
    # ============================================================

    def set_device_mode(self, mode: str) -> None:
        """Switch device profile and update router keep range."""
        if mode not in MODTP_PROFILES:
            raise ValueError(f"Unknown mode '{mode}'. Use: {list(MODTP_PROFILES.keys())}")
        self.device_mode = mode
        self._profile = MODTP_PROFILES[mode].copy()
        self.router.set_keep_range(
            self._profile['min_keep'],
            self._profile['max_keep'],
        )

    def set_temperature(self, temperature: float) -> None:
        """Set soft mask temperature for differentiable training."""
        self.soft_mask_temperature = temperature

    def _install_proportional_attn(self) -> None:
        """Bind the size-biased forward to every backbone block's attention (H3).

        Replaces only the bound ``forward`` (via types.MethodType) and seeds a
        plain ``_modtp_size`` attribute — neither is a Parameter/buffer/submodule,
        so state_dict keys stay identical and existing checkpoints load unchanged.
        The size for each block is set in ``forward`` right before that block runs.
        """
        for blk in self.blocks:
            blk.attn._modtp_size = None
            blk.attn.forward = types.MethodType(_proportional_attn_forward, blk.attn)

    # ============================================================
    # Attention hooks (same as SimpleSAP)
    # ============================================================

    def _install_attn_hook(self, block_idx: int):
        """Install hook on a specific block's attention to capture CLS-to-patch scores.

        Two modes:
        - Training: hooks on attn module, recomputes full QKV (needed for gradient flow)
        - Eval: hooks on attn.qkv submodule to intercept QKV output without recomputing.
          Only computes CLS query row @ all keys — O(N*C) instead of O(N^2*C).
        """
        self._remove_attn_hook()
        blk = self.blocks[block_idx]
        if self.training:
            # Training: hook on full attention module (recomputes QKV for grad)
            self._attn_hook = blk.attn.register_forward_hook(self._hook_fn_train)
        else:
            # Eval: hook on QKV linear to intercept its output (zero extra compute)
            self._hook_block_attn = blk.attn  # store ref for num_heads/head_dim
            self._attn_hook = blk.attn.qkv.register_forward_hook(self._hook_fn_eval)

    def _remove_attn_hook(self):
        if self._attn_hook is not None:
            self._attn_hook.remove()
            self._attn_hook = None
        self._hook_block_attn = None

    def _install_arm_kv_hook(self, block_idx: int):
        """Install hook to capture K, V for ARM merge from the specified block's attn."""
        self._remove_arm_kv_hook()
        blk = self.blocks[block_idx]
        self._arm_hook_handle = blk.attn.qkv.register_forward_hook(self._arm_kv_hook_fn)

    def _remove_arm_kv_hook(self):
        if self._arm_hook_handle is not None:
            self._arm_hook_handle.remove()
            self._arm_hook_handle = None
        self._cached_kv = None

    def _arm_kv_hook_fn(self, module, input, output):
        """Capture K and V from qkv output. output shape: (B, N, 3*C)."""
        B, N, three_C = output.shape
        C = three_C // 3
        qkv = output.reshape(B, N, 3, C)
        K = qkv[:, :, 1].contiguous()  # (B, N, C)
        V = qkv[:, :, 2].contiguous()
        self._cached_kv = (K.detach(), V.detach())

    def _hook_fn_train(self, module, input, output):
        """Training hook: recompute QKV + full attention (for gradient flow)."""
        x = input[0]
        B, N, C = x.shape
        qkv = module.qkv(x).reshape(B, N, 3, module.num_heads, C // module.num_heads).permute(2, 0, 3, 1, 4)
        q, k, _ = qkv.unbind(0)
        scale = (C // module.num_heads) ** -0.5
        attn = (q @ k.transpose(-2, -1)) * scale
        attn = attn.softmax(dim=-1)
        self._last_attn_weights = attn[:, :, 0, 1:].mean(dim=1).detach()  # (B, N-1)

    def _hook_fn_eval(self, module, input, output):
        """Eval hook: intercept QKV output — zero extra compute, only CLS row attention.

        The QKV linear has already run as part of the normal forward pass.
        We just read its output tensor and compute CLS-to-patch attention scores.
        Cost: O(N * head_dim * num_heads) — negligible vs recomputing full QKV.
        """
        # output shape: (B, N, 3 * C)
        x_out = output.detach()
        attn_module = self._hook_block_attn
        B, N, _ = x_out.shape
        num_heads = attn_module.num_heads
        # timm <=0.4.x Attention has no `head_dim`; compute from qkv output shape
        head_dim = getattr(attn_module, 'head_dim', None) or (x_out.shape[-1] // 3) // num_heads

        # Reshape to (3, B, num_heads, N, head_dim)
        qkv = x_out.reshape(B, N, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4)
        q, k, _ = qkv.unbind(0)  # each (B, num_heads, N, head_dim)

        # Only need CLS query (row 0) @ all keys — O(N * head_dim) per head
        q_cls = q[:, :, 0:1, :]  # (B, num_heads, 1, head_dim)
        scale = head_dim ** -0.5
        attn_cls = (q_cls @ k.transpose(-2, -1)).squeeze(2) * scale  # (B, num_heads, N)
        attn_cls = attn_cls.softmax(dim=-1)

        # CLS attention to patches (exclude CLS-to-CLS), average across heads
        self._last_attn_weights = attn_cls[:, :, 1:].mean(dim=1)  # (B, N-1)

    def _score_tokens(self, tokens: torch.Tensor, num_patch: int) -> torch.Tensor:
        """Score patch tokens for pruning (same as SimpleSAP)."""
        B = tokens.shape[0]
        if self.scoring == 'random':
            return torch.rand(B, num_patch, device=tokens.device)
        elif self.scoring == 'attention' and self._last_attn_weights is not None:
            scores = self._last_attn_weights
            # Guard: stale hook weights from a different batch (e.g. training→val transition)
            if scores.shape[0] != B:
                import warnings
                warnings.warn(
                    f"[MoDTP-ViT] Attention hook batch mismatch ({scores.shape[0]} vs {B}), "
                    f"falling back to CLS-cosine scoring", stacklevel=2
                )
                scores = None
            elif scores.shape[1] != num_patch:
                # Token count changed since attention was captured (e.g. merge
                # in same block). Truncating/padding stale positions would index
                # into a different token layout — fall back to CLS-cosine.
                scores = None
            else:
                return scores
        # Fallback: CLS-cosine similarity
        cls_norm = F.normalize(tokens[:, 0:1, :], p=2, dim=-1)
        patch_norm = F.normalize(tokens[:, 1:, :], p=2, dim=-1)
        return (patch_norm * cls_norm).sum(dim=-1)

    # ============================================================
    # Weight management
    # ============================================================

    def _remap_legacy_state_dict(self, state_dict):
        """Remap legacy checkpoint keys, drop depth_router weights, drop mismatched exit head weights."""
        remapped = {}
        last_idx = len(self.early_exit_layers) - 1
        dropped = []
        for k, v in state_dict.items():
            if k.startswith('early_exit_head.'):
                new_key = k.replace('early_exit_head.', f'exit_heads.{last_idx}.', 1)
                remapped[new_key] = v
            elif k.startswith(('depth_router.', 'depth_routers.')):
                dropped.append(k)  # no longer needed — confidence gating
            else:
                remapped[k] = v
        if dropped:
            print(f"[MoDTP-ViT] Dropped {len(dropped)} depth_router keys (confidence gating)")

        # Drop exit head MLP weights if input dim changed (e.g., old dim→new 2*dim for dual-pool)
        current_sd = self.state_dict()
        exit_dropped = []
        for k in list(remapped.keys()):
            if k in current_sd and remapped[k].shape != current_sd[k].shape:
                exit_dropped.append(f"{k}: {remapped[k].shape} -> {current_sd[k].shape}")
                del remapped[k]
        if exit_dropped:
            print(f"[MoDTP-ViT] Dropped {len(exit_dropped)} shape-mismatched keys (will reinit):")
            for d in exit_dropped:
                print(f"  {d}")
        return remapped

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        """Override to auto-remap legacy single-exit checkpoint keys."""
        state_dict = self._remap_legacy_state_dict(state_dict)
        return super().load_state_dict(state_dict, strict=strict, **kwargs)

    def load_from_simple_sap(self, checkpoint_path: str) -> None:
        """
        Load backbone from SimpleSAP/baseline checkpoint.
        Router/exit keys are missing (randomly initialized). Uses strict=False.
        """
        sd = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        if 'model_state_dict' in sd:
            sd = sd['model_state_dict']

        # Filter out keys that don't belong (entropy, lookup, exit, router, etc.)
        mapped = {}
        for k, v in sd.items():
            if k.startswith(('entropy_processor', 'sap_lookup', '_attn_entropy',
                             'early_exit_head', 'depth_router', 'exit_heads', 'depth_routers')):
                continue
            mapped[k] = v

        missing, unexpected = self.load_state_dict(mapped, strict=False)
        print(f"[MoDTP-ViT] Loaded weights from {checkpoint_path}")
        expected_prefixes = ('router.', 'exit_heads.')
        print(f"[MoDTP-ViT]   Missing: {len(missing)} (expected: {', '.join(expected_prefixes)})")
        print(f"[MoDTP-ViT]   Unexpected: {len(unexpected)}")
        if missing:
            router_missing = [k for k in missing if k.startswith(expected_prefixes)]
            other_missing = [k for k in missing if not k.startswith(expected_prefixes)]
            print(f"[MoDTP-ViT]   Expected missing keys: {router_missing}")
            if other_missing:
                print(f"[MoDTP-ViT]   WARNING — other missing: {other_missing}")

    def freeze_backbone(self) -> None:
        """Freeze everything except routing components (for Phase 1 warm-up)."""
        routing_prefixes = ('router.', 'inline_merge_routers.')
        for name, param in self.named_parameters():
            if any(name.startswith(p) for p in routing_prefixes):
                param.requires_grad = True
            else:
                param.requires_grad = False
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[MoDTP-ViT] Backbone frozen. Trainable params: {trainable:,} (router only)")

    def unfreeze_all(self) -> None:
        """Unfreeze all parameters (for Phase 2 joint training)."""
        for param in self.parameters():
            param.requires_grad = True
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[MoDTP-ViT] All params unfrozen. Trainable params: {trainable:,}")

    def freeze_for_exit_head_warmup(self) -> None:
        """Freeze everything except exit_heads (for exit head pre-training)."""
        for name, param in self.named_parameters():
            if name.startswith('exit_heads.'):
                param.requires_grad = True
            else:
                param.requires_grad = False
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[MoDTP-ViT] Frozen for exit head warmup. Trainable params: {trainable:,} "
              f"({len(self.exit_heads)} exit heads)")

    # Keep old name as alias for backward compat
    def freeze_for_depth_router_warmup(self) -> None:
        self.freeze_for_exit_head_warmup()

    # ============================================================
    # Exit helpers
    # ============================================================

    def _get_exit_threshold(self, profile, exit_idx):
        """Get confidence threshold for a specific exit point."""
        thresholds = profile.get('confidence_thresholds')
        if thresholds and exit_idx < len(thresholds):
            return thresholds[exit_idx]
        return profile.get('confidence_threshold', 0.5)

    # ============================================================
    # Fault-tolerant guards (reliability Phase 2)
    # ============================================================
    # Prevent hardware-fault propagation using the dynamic-routing machinery
    # itself. All guards are INERT unless `model.fault_tolerant = True` is set
    # on the instance — no constructor or checkpoint change, zero effect on
    # existing evals. Design follows the SFI study findings: a bit-30 weight
    # flip turns activations huge (~1e35, often still finite) or NaN; NaN
    # reaching the inline merge router crashes at int(NaN) (the DUE class),
    # a saturated router over-merges (measured -6% FLOPs), and corrupted token
    # features otherwise propagate to a NaN or silently-wrong output.

    _FT_CLAMP = 1.0e4   # clean ViT activations are O(1e1-1e2); faults reach ~1e35
    # Severity-aware trigger (opt-in via `self.ft_severity_aware`). A finite value
    # this large overflows fp32 attention logits (QK^T saturates near sqrt(3.4e38)
    # ~ 1.8e19), which is the actual harm mechanism. Below it LayerNorm renormalises
    # the outlier and the network tolerates the fault (e.g. a bit-28 flip reaches
    # only ~1e11-1e12, finite, and uncontained accuracy stays at clean). The default
    # range-based trigger (_FT_CLAMP) flags any out-of-clean-range value, so it
    # over-masks these tolerable mid-severity faults; the severity-aware trigger
    # contains only non-finite or overflow-scale corruption.
    _FT_SEVERE = 1.0e18

    def _ft_on(self):
        return getattr(self, 'fault_tolerant', False)

    def _ft_bad_mask(self, tokens):
        """Corruption mask used by the containment path. Default is range-based
        (anything outside the clean O(1e1-1e2) range). With `self.ft_severity_aware`
        set, flag only corruption that actually breaks downstream computation:
        non-finite values, or magnitudes large enough to overflow fp32 attention.
        This removes the over-masking of tolerable out-of-range faults (the bit-28
        case in the activation-fault sweep) while preserving every catastrophic
        recovery (bit-30 -> inf; weight-fault channel ~1e35 > _FT_SEVERE)."""
        thr = self._FT_SEVERE if getattr(self, 'ft_severity_aware', False) else self._FT_CLAMP
        return ~torch.isfinite(tokens) | (tokens.abs() > thr)

    def _ft_reset_stats(self):
        self._ft_stats = {'tokens_sanitized': 0, 'values_clamped': 0,
                          'router_fallbacks': 0, 'dims_masked': 0, 'tokens_dropped': 0}

    def _ft_sanitize_tokens(self, tokens):
        """Contain corrupted token features: zero non-finite values, crush
        exploded magnitudes. A token corrupted by a bit flip carries no usable
        information; zeroing makes it a zero-information token that attention
        and the merge/prune scoring naturally down-weight — containment through
        the existing dynamic machinery instead of a crash or silent spread.

        When `self.ft_contain` is set, dispatch to the granular containment that
        removes only the corrupted slice (feature dims or tokens) instead of the
        whole token — this is the pruning-based fault-recovery mechanism."""
        if getattr(self, 'ft_contain', False):
            return self._ft_contain(tokens)
        # Trigger threshold honours the severity-aware flag (overflow scale vs clean range),
        # so the guard path matches _ft_bad_mask instead of silently using _FT_CLAMP; the clamp
        # target stays the safe clean range. With the flag off, thr == _FT_CLAMP (unchanged).
        thr = self._FT_SEVERE if getattr(self, 'ft_severity_aware', False) else self._FT_CLAMP
        bad = ~torch.isfinite(tokens)
        if bad.any():
            self._ft_stats['tokens_sanitized'] += int(bad.any(dim=-1).sum().item())
            tokens = torch.nan_to_num(tokens, nan=0.0, posinf=0.0, neginf=0.0)
        big = tokens.abs() > thr
        if big.any():
            self._ft_stats['values_clamped'] += int(big.sum().item())
            tokens = tokens.clamp(-self._FT_CLAMP, self._FT_CLAMP)
        return tokens

    _FT_DIM_FRAC = 0.10   # corruption confined to <=10% of feature dims -> mask dims
    _FT_TOK_FRAC = 0.10   # corruption confined to <=10% of tokens      -> drop tokens

    def _ft_contain(self, tokens):
        """Granular fault containment built on the pruning machinery (vs the whole-token
        zeroing of `_ft_sanitize_tokens`). Per sample, localize the corruption and remove
        only the smallest slice that carries it:
          - confined to a few FEATURE DIMS -> zero only those dims (keep the rest of every
            token);  (handles per-dim weight faults, e.g. LayerNorm scale)
          - confined to a few TOKENS       -> zero those tokens so the prune/merge scoring
            drops them downstream (the cls token is clamped, never dropped);
          - otherwise (broad corruption)   -> clamp everything (falls back to the guard).
        Shape-preserving (masking, not physical removal) so it is batch-safe; the existing
        prune path then physically removes the zeroed tokens by importance. Counters split
        a *recovered* fault (dims_masked / tokens_dropped) from a *degraded* one
        (values_clamped). Inert on clean input (no bad values -> early return).

        AUTOGRAD WARNING (latent bug, inference-only path): the clamp/zero corrections below
        mutate token features IN-PLACE. This is safe under inference (@torch.no_grad, all SFI/
        adversarial campaigns) but breaks backward if ever called with grad enabled -- it is the
        root cause of the failed weight-fault FAT run (Job 2015, 'variable needed for gradient
        modified by inplace operation'). If weight-FAT is revived, make the corrections
        out-of-place when torch.is_grad_enabled() (torch.where / masked_fill returning a fresh
        tensor). The activation-fault FAT path used token-DROP (out-of-place) and did not hit this."""
        bad = self._ft_bad_mask(tokens)   # [B, N, D]
        if not bool(bad.any()):
            return tokens
        B, N, D = tokens.shape
        out = tokens.clone()
        dim_budget = self._FT_DIM_FRAC * D
        tok_budget = self._FT_TOK_FRAC * N
        for b in range(B):
            bb = bad[b]
            if not bool(bb.any()):
                continue
            bad_dims = bb.any(dim=0)          # [D] dims corrupted in any token
            bad_toks = bb.any(dim=1)          # [N] tokens with any corrupted dim
            nd, nt = int(bad_dims.sum()), int(bad_toks.sum())
            if nd <= dim_budget:
                # Zero only the corrupted feature dims across all tokens; this removes the
                # corruption from CLS's bad dims too (verified to recover better than
                # restoring/clamping CLS — the corruption lives in those dims). CLS is never
                # dropped as a whole token; that protection lives in the token-drop branch.
                sample = out[b]
                sample[:, bad_dims] = 0.0
                sample[~torch.isfinite(sample)] = 0.0
                self._ft_stats['dims_masked'] += nd
            elif nt <= tok_budget:
                drop = bad_toks.clone()
                if bool(drop[0]):             # never drop the cls token — clamp it
                    out[b][0] = torch.nan_to_num(out[b][0], nan=0.0, posinf=0.0,
                                                 neginf=0.0).clamp(-self._FT_CLAMP, self._FT_CLAMP)
                    drop[0] = False
                out[b][drop] = 0.0
                self._ft_stats['tokens_dropped'] += int(drop.sum())
            else:
                out[b] = torch.nan_to_num(out[b], nan=0.0, posinf=0.0,
                                          neginf=0.0).clamp(-self._FT_CLAMP, self._FT_CLAMP)
                self._ft_stats['values_clamped'] += int(bb.sum())
        return out

    def _ft_sanitize_ratio(self, ratio, default, upper=1.0):
        """Guard a routing decision: replace non-finite entries with the
        batch's finite mean (profile default if the whole batch is corrupted),
        bounded to the legal range. Prevents the int(NaN) DUE crash and keeps
        a corrupted router from dictating extreme merging."""
        finite = torch.isfinite(ratio)
        if not bool(finite.all()):
            self._ft_stats['router_fallbacks'] += int((~finite).sum().item())
            fill = ratio[finite].mean() if bool(finite.any()) else ratio.new_tensor(default)
            ratio = torch.where(finite, ratio, fill)
        return ratio.clamp(0.0, upper)

    # ============================================================
    # Forward pass
    # ============================================================

    def init_inline_merge_routers(self, trajectory_blocks: List[int], target_keep: float = 0.70):
        """Initialize per-block inline merge routers for truly adaptive cascade merging.

        Each router is a lightweight Linear(embed_dim, 1) → sigmoid that reads the
        CLS token at its block and outputs a local merge ratio in [0, 1].
        0 = merge nothing, 1 = merge maximum.
        """
        self.trajectory_blocks = sorted(trajectory_blocks)
        self.use_inline_merge_routers = True
        self._inline_merge_target = target_keep
        self.inline_merge_routers = nn.ModuleDict()
        for b in self.trajectory_blocks:
            self.inline_merge_routers[str(b)] = nn.Linear(self.embed_dim, 1)
        total = sum(p.numel() for p in self.inline_merge_routers.parameters())
        print(f"  Inline merge routers: {len(self.trajectory_blocks)} blocks, {total} params")

    def _merge_tokens(self, tokens: torch.Tensor, r: int, token_weights: torch.Tensor = None):
        """Merge r most-similar token pairs (excluding CLS at index 0).

        Default (ToMe-style): similarity on token features.
        If self.use_arm_merge=True AND self._cached_kv is populated: use V × K
        product similarity from the most recent attention block.

        Args:
            tokens: (B, N, C) with CLS at index 0
            r: number of pairs to merge. Output has N-r tokens.
        Returns:
            merged: (B, N-r, C)
        """
        if r <= 0:
            return tokens
        B, N, C = tokens.shape
        cls = tokens[:, :1]
        patch = tokens[:, 1:]
        Np = patch.shape[1]
        if r >= Np // 2:
            r = Np // 2 - 1

        # Cluster-based merge: break bipartite, allow N-to-1 merges
        if self.use_cluster_merge:
            return self._merge_tokens_cluster(tokens, r)

        # Split into disjoint sets
        a = patch[:, ::2]   # (B, Na, C) — source set
        b = patch[:, 1::2]  # (B, Nb, C) — destination set
        Na, Nb = a.shape[1], b.shape[1]

        with torch.no_grad():
            # Position-aware weighting (applied as multiplicative factor)
            position_weight = None
            if self.use_position_aware_merge:
                # Only valid when token layout matches initial grid (pre-first-merge)
                G = self._position_grid_size
                if Np == G * G:
                    # Build position grid: row, col for each patch
                    rows = torch.arange(G, device=tokens.device).repeat_interleave(G)
                    cols = torch.arange(G, device=tokens.device).repeat(G)
                    # Split into even (A) and odd (B) sets to match patch split
                    rows_a, rows_b = rows[::2], rows[1::2]
                    cols_a, cols_b = cols[::2], cols[1::2]
                    # Pairwise Euclidean distance between A and B positions
                    dr = rows_a.unsqueeze(1).float() - rows_b.unsqueeze(0).float()
                    dc = cols_a.unsqueeze(1).float() - cols_b.unsqueeze(0).float()
                    dist = torch.sqrt(dr * dr + dc * dc)  # (Na, Nb)
                    position_weight = torch.exp(-dist / self.position_sigma)
                    position_weight = position_weight.unsqueeze(0).expand(B, -1, -1)

            if self.use_arm_merge and self._cached_kv is not None:
                # ARM: use V × K similarity from preceding attention block
                k_cache, v_cache = self._cached_kv
                # k_cache, v_cache: (B, N_prev, C). Must match current patch count.
                if k_cache.shape[1] == N:
                    k_patch = k_cache[:, 1:]
                    v_patch = v_cache[:, 1:]
                    k_a, k_b = k_patch[:, ::2], k_patch[:, 1::2]
                    v_a, v_b = v_patch[:, ::2], v_patch[:, 1::2]
                    k_sim = torch.bmm(
                        F.normalize(k_a, dim=-1),
                        F.normalize(k_b, dim=-1).transpose(1, 2)
                    )
                    v_sim = torch.bmm(
                        F.normalize(v_a, dim=-1),
                        F.normalize(v_b, dim=-1).transpose(1, 2)
                    )
                    # Multiplicative combine: both must be similar
                    # Clamp to [0, 1] range for cleaner multiplication
                    scores = k_sim.clamp(min=0) * v_sim.clamp(min=0)
                else:
                    # Cached KV doesn't match (after previous merge) — fall back to ToMe
                    scores = torch.bmm(
                        F.normalize(a, dim=-1),
                        F.normalize(b, dim=-1).transpose(1, 2)
                    )
            else:
                # Standard ToMe-style: similarity on token features
                scores = torch.bmm(
                    F.normalize(a, dim=-1),
                    F.normalize(b, dim=-1).transpose(1, 2)
                )
            # Apply position weighting if enabled (multiplicative, down-weights far pairs)
            if position_weight is not None:
                scores = scores * position_weight
            max_scores, b_idx = scores.max(dim=-1)  # (B, Na)

            # Top-r A tokens to merge (highest similarity to their B match)
            _, merge_idx = max_scores.topk(r, dim=-1)  # (B, r)
            # Remaining A tokens to keep
            a_keep_mask = torch.ones(B, Na, dtype=torch.bool, device=tokens.device)
            a_keep_mask.scatter_(1, merge_idx, False)

        # Gather tokens for merging
        a_merge = a.gather(1, merge_idx.unsqueeze(-1).expand(-1, -1, C))
        b_targets = b_idx.gather(1, merge_idx)  # (B, r)
        b_merge = b.gather(1, b_targets.unsqueeze(-1).expand(-1, -1, C))
        merged = (a_merge + b_merge) / 2  # (B, r, C)

        # Proportional attention (H3): size-weighted merge average — a merged token
        # is the size-weighted mean of its two constituents (matches ToMe) rather
        # than a plain mean. Gated + only when sizes are available, so flag-off (or
        # pre-first-merge) behaviour is the plain /2 above. Weights themselves still
        # SUM (out_weights below); this only changes the feature average. Out-of-place.
        if self.use_proportional_attn and token_weights is not None:
            w_patch_m = token_weights[:, 1:]
            w_a_m, w_b_m = w_patch_m[:, ::2], w_patch_m[:, 1::2]
            wa = w_a_m.gather(1, merge_idx)   # (B, r)
            wb = w_b_m.gather(1, b_targets)   # (B, r)
            denom = (wa + wb).clamp(min=1e-6).unsqueeze(-1)
            merged = (wa.unsqueeze(-1) * a_merge + wb.unsqueeze(-1) * b_merge) / denom

        # Unmerged A: fixed count = Na - r per batch (same for all)
        a_keep_idx = a_keep_mask.float().argsort(dim=1, descending=True)[:, :Na - r]  # (B, Na-r)
        a_kept = a.gather(1, a_keep_idx.unsqueeze(-1).expand(-1, -1, C))

        # Unmerged B: remove B tokens that were merged into A
        # b_targets may have duplicates (multiple A match same B), so count unique
        b_keep_mask = torch.ones(B, Nb, dtype=torch.bool, device=tokens.device)
        b_keep_mask.scatter_(1, b_targets, False)
        n_b_kept = int(b_keep_mask[0].sum().item())  # same for all batches? No — duplicates vary
        # Use min across batch for consistent size
        n_b_kept = int(b_keep_mask.sum(dim=1).min().item())
        b_keep_idx = b_keep_mask.float().argsort(dim=1, descending=True)[:, :n_b_kept]
        b_kept = b.gather(1, b_keep_idx.unsqueeze(-1).expand(-1, -1, C))

        # Output: CLS(1) + merged(r) + unmerged_A(Na-r) + unmerged_B(n_b_kept)
        out = torch.cat([cls, merged, a_kept, b_kept], dim=1)

        # Update token weights if provided
        if token_weights is not None:
            w_cls = token_weights[:, :1]
            w_patch = token_weights[:, 1:]
            w_a, w_b = w_patch[:, ::2], w_patch[:, 1::2]
            w_a_merge = w_a.gather(1, merge_idx)
            w_b_merge = w_b.gather(1, b_targets)
            w_merged = w_a_merge + w_b_merge
            w_a_kept = w_a.gather(1, a_keep_idx)
            w_b_kept = w_b.gather(1, b_keep_idx)
            out_weights = torch.cat([w_cls, w_merged, w_a_kept, w_b_kept], dim=1)
            self._last_merge_weights = out_weights
        else:
            self._last_merge_weights = None

        # Invalidate cached attention scores: post-merge token order is
        # [CLS, merged_pairs, unmerged_A, unmerged_B] which does not map back
        # to pre-merge positions. Any prune in the same block must rescore.
        self._last_attn_weights = None

        return out

    def _merge_tokens_cluster(self, tokens: torch.Tensor, r: int) -> torch.Tensor:
        """Cluster-based merge: break bipartite assumption. Allow N-to-1 merges.

        Algorithm:
        1. Compute pairwise cosine similarity (upper-triangular).
        2. Greedy: iteratively pick the top-similarity unused pair.
        3. When a token joins a cluster, all tokens in that cluster share the merged
           representation — multiple tokens can absorb into same cluster.
        4. Exactly r tokens are removed (output has N-r tokens).

        Implementation detail: we use a greedy batched approach with assignment
        tracking — each patch gets a cluster label, then we pool by label.
        """
        B, N, C = tokens.shape
        cls = tokens[:, :1]
        patch = tokens[:, 1:]
        Np = patch.shape[1]
        if r >= Np:
            r = Np - 1

        with torch.no_grad():
            # Pairwise similarity matrix among patches
            patch_norm = F.normalize(patch, dim=-1)
            sim = torch.bmm(patch_norm, patch_norm.transpose(1, 2))  # (B, Np, Np)
            # Mask self and lower triangle (we only want i < j pairs)
            eye_mask = torch.eye(Np, dtype=torch.bool, device=tokens.device)
            sim = sim.masked_fill(eye_mask.unsqueeze(0), -2.0)
            # Mask lower triangle
            lower = torch.tril(torch.ones(Np, Np, dtype=torch.bool, device=tokens.device), diagonal=0)
            sim = sim.masked_fill(lower.unsqueeze(0), -2.0)

            # Initialize cluster labels: each token its own cluster
            labels = torch.arange(Np, device=tokens.device).unsqueeze(0).expand(B, -1).clone()  # (B, Np)

            # Greedy: pick top-r pairs. For each pair, the two tokens' cluster labels
            # are unified (like union-find). A token absorbed into cluster k gets label k.
            flat_sim = sim.view(B, -1)  # (B, Np*Np)
            for step in range(r):
                top_val, top_idx = flat_sim.max(dim=-1)  # (B,)
                # Early stop for images where no good pair remains
                i_idx = top_idx // Np
                j_idx = top_idx % Np
                # Get current labels of tokens i and j
                label_i = labels.gather(1, i_idx.unsqueeze(1)).squeeze(1)
                label_j = labels.gather(1, j_idx.unsqueeze(1)).squeeze(1)
                # Unify: all tokens with label_j -> label_i
                # For each batch element, find tokens with label == label_j and set to label_i
                mask = labels == label_j.unsqueeze(1)  # (B, Np)
                labels = torch.where(mask, label_i.unsqueeze(1), labels)
                # Mask out the picked pair so it can't be picked again
                flat_sim.scatter_(1, top_idx.unsqueeze(1), -3.0)

        # Pool tokens by cluster label: one representative per unique label per batch
        # Compute the number of unique labels per batch element (should be Np - r for all)
        # Use segment mean per batch
        out_list = []
        for b_idx in range(B):
            b_labels = labels[b_idx]  # (Np,)
            b_patch = patch[b_idx]  # (Np, C)
            unique_labels, inverse = torch.unique(b_labels, return_inverse=True)
            num_unique = unique_labels.shape[0]
            # Segment mean (plain, unweighted). NOTE (H3): this cluster variant is left
            # unweighted — it neither receives nor tracks _token_weights, so the
            # size-weighted average and proportional-attention size lifecycle do not
            # apply here. Cluster merge is opt-in (use_cluster_merge) and off by default.
            pooled = torch.zeros(num_unique, C, device=tokens.device, dtype=patch.dtype)
            counts = torch.zeros(num_unique, device=tokens.device, dtype=patch.dtype)
            pooled.index_add_(0, inverse, b_patch)
            counts.index_add_(0, inverse, torch.ones(Np, device=tokens.device, dtype=patch.dtype))
            pooled = pooled / counts.unsqueeze(1).clamp(min=1)
            # Pad/truncate to fixed output size (Np - r)
            target = Np - r
            if pooled.shape[0] < target:
                # Fewer clusters than expected — shouldn't happen if r is valid
                pad = torch.zeros(target - pooled.shape[0], C, device=tokens.device, dtype=patch.dtype)
                pooled = torch.cat([pooled, pad], dim=0)
            elif pooled.shape[0] > target:
                pooled = pooled[:target]
            out_list.append(pooled)

        pooled = torch.stack(out_list, dim=0)  # (B, Np-r, C)
        return torch.cat([cls, pooled], dim=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """
        Two-phase forward pass with learned routing.

        Phase 1: Blocks 0-2 (always execute), router predicts keep_ratio
        Phase 1.5: Merge similar tokens (if merge_r > 0)
        Phase 2: Blocks 3-11 with pruning at [3, 6, 9] + multi-exit

        Returns:
            logits: (B, num_classes)
            info: dict with diagnostics including router_keep_ratios
        """
        B = x.shape[0]
        profile = self._profile

        # Reset per-forward state
        self._inline_merge_losses = []

        # Patch embedding (H6-S2c: accepts off-native input sizes — the fixed-size assert is
        # relaxed and the pos-embed grid is interpolated DIFFERENTIABLY when the token count
        # differs; at the native resolution both branches are inert -> behaviour unchanged)
        _hw = (x.shape[-2], x.shape[-1])
        if tuple(getattr(self.patch_embed, 'img_size', _hw)) != _hw:
            self.patch_embed.img_size = _hw          # relax timm's fixed-size assert (0.4.x/1.0.x)
        tokens = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat((cls_tokens, tokens), dim=1)
        if tokens.shape[1] != self.pos_embed.shape[1]:
            n_patch = tokens.shape[1] - 1
            grid = int(round(n_patch ** 0.5))
            src = int(round((self.pos_embed.shape[1] - 1) ** 0.5))
            pe_cls, pe_spat = self.pos_embed[:, :1], self.pos_embed[:, 1:]
            pe_spat = pe_spat.reshape(1, src, src, -1).permute(0, 3, 1, 2)
            pe_spat = F.interpolate(pe_spat, size=(grid, grid), mode='bicubic',
                                    align_corners=False)
            pe_spat = pe_spat.permute(0, 2, 3, 1).reshape(1, grid * grid, -1)
            tokens = tokens + torch.cat([pe_cls, pe_spat], dim=1)   # grads flow to pos_embed
        else:
            tokens = tokens + self.pos_embed
        tokens = self.pos_drop(tokens)

        # ARM: install K/V hook on block before the merge (typically merge_block)
        # Captures K, V during that block's forward pass for use in merge scoring.
        if self.use_arm_merge:
            self._install_arm_kv_hook(self.merge_block)

        # Fault-tolerant guards: reset counters; sanitize patch-embed output
        # (a fault in patch_embed weights corrupts tokens before block 0).
        self._ft_reset_stats()
        if self._ft_on():
            tokens = self._ft_sanitize_tokens(tokens)

        N_initial = tokens.shape[1]
        token_counts = [N_initial]
        block_token_counts = []  # exactly one entry per block, for FLOPs estimation
        sparsity_per_layer = {}
        early_exit_used = False
        blocks_executed = 0
        exit_state = None

        # Router output placeholders
        router_keep_ratios = None
        router_exit_scores = None
        keep_ratio = profile['target_keep']  # fallback
        eval_keep_ratios = None  # (B,) tensor, per-image keep ratios at eval
        token_sim_targets = None
        keep_ratios_for_pruning = None

        # CLS token capture for depth similarity (exit_score supervision)
        cls_at_exit_layers = {}  # {layer_idx: CLS tensor}
        first_prune_kept_indices = None  # for visualization
        last_exit_confidence = None  # for exit-conditioned pruning

        # Multi-exit state
        all_exit_logits = []
        all_depth_exit_probs = []
        per_exit_counts = [0] * len(self.early_exit_layers)

        # Merge-aware token weights: each token starts at 1.0.
        # When two tokens merge, the result gets the sum of both weights.
        # Passed to SpatialPoolExitHead to bias attention toward merged tokens
        # that carry more information (represent multiple original patches).
        _token_weights = None


        for i, blk in enumerate(self.blocks):
            # --- Router decision after router_block_idx ---
            if i == self.router_block_idx + 1 and router_keep_ratios is None:
                cls_feat = tokens[:, 0]  # (B, C)

                if self.use_unified_router:
                    # Unified dual-axis router: both decisions from one computation
                    router_keep_ratios, router_exit_scores = self.router(cls_feat)
                else:
                    router_keep_ratios = self.router(cls_feat)
                    router_exit_scores = None

                # Guard the global routing decision (covers every downstream
                # int(kr * ...) cast and the pruning keep-ratio path).
                if self._ft_on() and router_keep_ratios is not None:
                    router_keep_ratios = self._ft_sanitize_ratio(
                        router_keep_ratios, profile['target_keep'])

                if self.training:
                    # Phase 6d: compute token similarity targets for auxiliary supervision
                    # Done with no_grad since targets are supervision signal, not part of model
                    with torch.no_grad():
                        tok_sim_complexity = self.token_sim_scorer.compute(tokens)  # (B,) in [0,1]
                    token_sim_targets = (
                        self._profile['min_keep']
                        + tok_sim_complexity * (self._profile['max_keep'] - self._profile['min_keep'])
                    )  # (B,) mapped to [min_keep, max_keep]

                    # Phase 6d: detach keep_ratios from classification gradient path during training.
                    # Backbone still adapts (gradient flows through scores → attention → backbone).
                    # Router only learns via aux loss (token sim MSE) + budget/diversity loss.
                    keep_ratios_for_pruning = router_keep_ratios.detach()
                else:
                    # Eval: store per-image keep_ratios (sliced alongside batch on early exit).
                    # Pruning uses mean of REMAINING images (after early exit removes easy ones).
                    # True per-image pruning would require variable sequence lengths, which
                    # standard transformer blocks don't support. batch_size=1 gives exact per-image routing.
                    eval_keep_ratios = router_keep_ratios.detach()  # (B,) per-image

                # --- Token merging after router block (lossless compression) ---
                # Single-point merge (legacy): merge once at self.merge_block + 1
                if (self.trajectory_blocks is None
                        and self.merge_r != 0
                        and i == self.merge_block + 1):
                    if _token_weights is None:
                        _token_weights = torch.ones(tokens.shape[0], tokens.shape[1], device=tokens.device)
                    if self.merge_r == -1:
                        num_patch = tokens.shape[1] - 1
                        kr = router_keep_ratios.mean().item() if router_keep_ratios is not None else 0.7
                        adaptive_r = int((1.0 - kr) * num_patch * 0.5)
                        adaptive_r = max(0, min(adaptive_r, num_patch // 2 - 1))
                        tokens = self._merge_tokens(tokens, adaptive_r, _token_weights)
                    else:
                        tokens = self._merge_tokens(tokens, self.merge_r, _token_weights)
                    if self._last_merge_weights is not None:
                        _token_weights = self._last_merge_weights
                    token_counts.append(tokens.shape[1])

            # --- Trajectory cascaded merging ---
            if (self.trajectory_blocks is not None
                    and i in self.trajectory_blocks):

                current_N = tokens.shape[1]
                num_patch_now = current_N - 1

                if self.use_inline_merge_routers and str(i) in self.inline_merge_routers:
                    cls_here = tokens[:, 0]  # (B, C)
                    merge_ratio = torch.sigmoid(self.inline_merge_routers[str(i)](cls_here)).squeeze(-1)  # (B,)
                    # Scale by profile aggressiveness: power_save merges more.
                    # 'merge_scale' (if set in the profile) DECOUPLES merge aggressiveness from the
                    # prune target; otherwise it falls back to the rigid coupling (1-target_keep)/0.30.
                    target_keep = profile.get('target_keep', 0.70)
                    profile_scale = profile.get(
                        'merge_scale', (1.0 - target_keep) / max(1.0 - 0.70, 0.01))
                    # Per-backbone correction: DeiT-B over-merges at the shared decoupled scale 2.0
                    # (full-val -0.24pp); a gentler 1.8 holds accuracy AND still saves FLOPs
                    # (full-val +0.14pp acc / +0.7pp FLOPs). Sweep: scripts/efficiency/deitb_merge_scale_sweep.py
                    if 'merge_scale' in profile and 'deit_base' in getattr(self, 'base_model_name', ''):
                        profile_scale = 1.8
                    if getattr(self, '_concentrate_scale', None) is not None:
                        profile_scale = self._concentrate_scale   # Lever-1 concentrate forward: force aggressive merge
                    merge_ratio = (merge_ratio * profile_scale).clamp(0, 0.95)
                    # Guard the per-block merge decision: a NaN here crashes at
                    # the int() cast below (the DUE class in the SFI study).
                    if self._ft_on():
                        merge_ratio = self._ft_sanitize_ratio(
                            merge_ratio, 1.0 - target_keep, upper=0.95)

                    if self.training:
                        with torch.no_grad():
                            patch_tok = tokens[:, 1:, :].detach()
                            patch_norm = F.normalize(patch_tok, p=2, dim=-1)
                            # Efficient: sample 64 random pairs instead of full N^2 matrix
                            n_tok = patch_tok.shape[1]
                            if n_tok > 64:
                                idx = torch.randperm(n_tok, device=tokens.device)[:64]
                                sampled = patch_norm[:, idx]
                                sim = torch.bmm(sampled, sampled.transpose(1, 2))
                                mask = ~torch.eye(64, device=tokens.device, dtype=torch.bool).unsqueeze(0)
                                per_image_sim = (sim * mask).sum(dim=(1, 2)) / (64 * 63)
                            else:
                                sim = torch.bmm(patch_norm, patch_norm.transpose(1, 2))
                                mask = ~torch.eye(n_tok, device=tokens.device, dtype=torch.bool).unsqueeze(0)
                                per_image_sim = (sim * mask).sum(dim=(1, 2)) / max(n_tok * (n_tok - 1), 1)
                            merge_target = per_image_sim.clamp(0, 1)

                        if not hasattr(self, '_inline_merge_losses'):
                            self._inline_merge_losses = []
                        self._inline_merge_losses.append(
                            F.mse_loss(merge_ratio, merge_target)
                        )

                    max_r = num_patch_now // 2 - 1
                    r_this = int(merge_ratio.mean().item() * max_r)
                    r_this = max(0, min(r_this, max_r))

                elif router_keep_ratios is not None:
                    # Fallback: global router target-based cascade
                    kr = router_keep_ratios.mean().item()
                    target_patch = max(8, int(196 * kr))
                    remaining_reduction = max(0, num_patch_now - target_patch)
                    remaining_steps = sum(1 for b in self.trajectory_blocks if b >= i)
                    if remaining_steps > 0 and remaining_reduction > 0:
                        r_this = remaining_reduction // remaining_steps
                    else:
                        r_this = 0
                    r_this = max(0, min(r_this, num_patch_now // 2 - 1))

                else:
                    r_this = 0

                if r_this > 0:
                    if _token_weights is None:
                        _token_weights = torch.ones(tokens.shape[0], tokens.shape[1], device=tokens.device)
                    tokens = self._merge_tokens(tokens, r_this, _token_weights)
                    if self._last_merge_weights is not None:
                        _token_weights = self._last_merge_weights
                    token_counts.append(tokens.shape[1])

            # --- Pruning at designated layers ---
            if i in self.prune_layers:
                N_current = tokens.shape[1]
                current_B = tokens.shape[0]
                num_patch = N_current - 1

                # Install attention hook on preceding block for next pruning layer
                if self.scoring == 'attention' and i > 0:
                    pass  # hook was installed before this block

                scores = self._score_tokens(tokens, num_patch)

                if self.training and router_keep_ratios is not None:
                    # === TRAINING PATH: differentiable soft masking ===
                    # Use detached keep_ratios so classification gradient does NOT reach router
                    keep_counts = keep_ratios_for_pruning * num_patch  # (B,) float

                    # Sort scores descending to find per-image threshold
                    sorted_scores, _ = torch.sort(scores, dim=1, descending=True)  # (B, num_patch)

                    # Interpolate threshold at position keep_counts
                    idx_float = keep_counts - 1.0  # 0-indexed
                    idx_floor = idx_float.long().clamp(0, num_patch - 1)
                    idx_ceil = (idx_floor + 1).clamp(0, num_patch - 1)
                    frac = (idx_float - idx_floor.float()).unsqueeze(1)  # (B, 1)

                    # Gather threshold values at floor and ceil positions
                    floor_vals = sorted_scores.gather(1, idx_floor.unsqueeze(1))  # (B, 1)
                    ceil_vals = sorted_scores.gather(1, idx_ceil.unsqueeze(1))    # (B, 1)
                    threshold = floor_vals * (1.0 - frac) + ceil_vals * frac       # (B, 1)

                    # Soft mask via sigmoid
                    tau = self.soft_mask_temperature
                    soft_mask = torch.sigmoid((scores - threshold) / tau)  # (B, num_patch)

                    cls_tok = tokens[:, 0:1, :]
                    patch_tokens = tokens[:, 1:1 + num_patch, :]

                    # Weighted patches (all tokens remain, near-zero weight for pruned)
                    weighted_patches = patch_tokens * soft_mask.unsqueeze(-1)  # (B, num_patch, C)

                    # Package token from (1 - soft_mask) weighted patches
                    if self.use_package_token:
                        inv_mask = (1.0 - soft_mask).unsqueeze(-1)  # (B, num_patch, 1)
                        inv_sum = inv_mask.sum(dim=1, keepdim=True).clamp(min=1e-6)  # (B, 1, 1)
                        package_token = (patch_tokens * inv_mask).sum(dim=1, keepdim=True) / inv_sum
                        tokens = torch.cat([cls_tok, weighted_patches, package_token], dim=1)
                    else:
                        tokens = torch.cat([cls_tok, weighted_patches], dim=1)

                    # Track sparsity (approximate, for logging — no .item() during forward)
                    avg_mask = soft_mask.mean()
                    sparsity_per_layer[i] = 1.0 - avg_mask.detach()  # keep as tensor
                    token_counts.append(tokens.shape[1])
                else:
                    # === EVAL PATH: hard top-k ===
                    # Use mean of per-image keep_ratios for remaining batch (after early exit).
                    # Falls back to profile target_keep if router didn't run.
                    kr = eval_keep_ratios.mean().item() if eval_keep_ratios is not None else keep_ratio
                    if not (0.0 <= kr <= 1.0):
                        kr = keep_ratio
                    if (self.use_exit_conditioned_pruning
                            and last_exit_confidence is not None
                            and len(last_exit_confidence) > 0):
                        mean_conf = last_exit_confidence.mean().item()
                        kr = kr + (1.0 - mean_conf) * (1.0 - kr) * getattr(self, '_ecp_gamma', 0.5)
                        kr = min(kr, 1.0)
                    num_keep = max(1, min(int(kr * num_patch + 0.5), num_patch))
                    _, top_indices = torch.topk(scores, k=num_keep, dim=1)

                    gather_indices = top_indices + 1
                    if first_prune_kept_indices is None:
                        first_prune_kept_indices = gather_indices
                    cls_tok = tokens[:, 0:1, :]
                    gather_exp = gather_indices.unsqueeze(-1).expand(-1, -1, self.embed_dim)
                    kept_patches = torch.gather(tokens, 1, gather_exp)

                    # Package token (soft pruning)
                    if self.use_package_token and num_keep < num_patch:
                        keep_mask = torch.zeros(current_B, num_patch, dtype=torch.bool, device=tokens.device)
                        keep_mask.scatter_(1, top_indices, True)
                        pruned_mask = ~keep_mask
                        num_pruned = pruned_mask.sum(dim=1, keepdim=True).clamp(min=1)
                        patch_tokens = tokens[:, 1:, :]
                        pruned_mask_exp = pruned_mask.unsqueeze(-1).float()
                        package_token = (patch_tokens * pruned_mask_exp).sum(dim=1, keepdim=True) / num_pruned.unsqueeze(-1).float()
                        tokens = torch.cat([cls_tok, kept_patches, package_token], dim=1)
                    else:
                        tokens = torch.cat([cls_tok, kept_patches], dim=1)

                    avg_sparsity = 1.0 - (num_keep / num_patch)
                    sparsity_per_layer[i] = avg_sparsity
                    token_counts.append(tokens.shape[1])

                # Prune changes token count (and may add a package token), but
                # _token_weights still reflects the pre-prune layout. Invalidate
                # so the next merge re-initialises to ones at the new length.
                _token_weights = None

            # Install hook on block before next pruning layer.
            # Training: hooks on attn module (recomputes QKV for gradient flow)
            # Eval: hooks on attn.qkv submodule (intercepts QKV output, zero recompute)
            if self.scoring == 'attention':
                next_prune = None
                for pl in self.prune_layers_sorted:
                    if pl > i:
                        next_prune = pl
                        break
                if next_prune is not None and i == next_prune - 1:
                    self._install_attn_hook(i)

            # Proportional attention (H3): expose the current per-token sizes to this
            # block's attention so it adds +log(size) over the key dim before softmax.
            # _token_weights tracks the live token set (merge sums weights; prune resets
            # to None; early-exit slices the batch alongside tokens above). CLS size==1.
            if self.use_proportional_attn:
                blk.attn._modtp_size = _token_weights

            # Execute block
            tokens = blk(tokens)
            if self._ft_on():
                tokens = self._ft_sanitize_tokens(tokens)
            token_counts.append(tokens.shape[1])
            block_token_counts.append(tokens.shape[1])
            blocks_executed += 1

            # --- Multi-exit check (Axis 2) ---
            if i in self._exit_layer_set:
                exit_idx = self.early_exit_layers.index(i)

                # Capture CLS token at exit layer for depth similarity computation
                if self.training:
                    cls_at_exit_layers[i] = tokens[:, 0].detach()

                # Skip exit heads when not needed:
                # - During training: always compute for KD loss
                # - During eval: only compute if early_exit is enabled for this profile
                should_compute_exit = self.training or profile.get('early_exit', False)
                if should_compute_exit:
                    exit_head = self.exit_heads[exit_idx]
                    if exit_head.uses_all_tokens:
                        tw = _token_weights if self.use_merge_aware_exit else None
                        exit_logits_i = exit_head(tokens, token_weights=tw)
                    else:
                        exit_logits_i = exit_head(tokens[:, 0])

                    # Exit gating: confidence from exit head
                    confidence_i = F.softmax(exit_logits_i, dim=-1).max(dim=-1).values  # (B,)
                    exit_prob_i = confidence_i

                    all_exit_logits.append(exit_logits_i)
                    all_depth_exit_probs.append(exit_prob_i)
                    last_exit_confidence = confidence_i.detach()

                    # Inference-only cascading exit gate (no exit during training)
                    if not self.training:
                        confidence_threshold = self._get_exit_threshold(profile, exit_idx)
                        # Unified router: exit_score lowers the threshold for easy images
                        if self.use_unified_router and router_exit_scores is not None:
                            # Scale threshold: high exit_score → threshold drops → more exits
                            adjusted_threshold = confidence_threshold * (1.0 - 0.5 * router_exit_scores)
                            exit_mask = confidence_i > adjusted_threshold
                        else:
                            exit_mask = confidence_i > confidence_threshold

                        num_exit = exit_mask.sum()

                        if num_exit > 0:
                            cached_logits = torch.zeros(B, self.num_classes, device=x.device)

                            if exit_state is not None:
                                original_exit_indices = exit_state['continue_indices'][exit_mask]
                                cached_logits = exit_state['cached_logits'].clone()
                                cached_logits[original_exit_indices] = exit_logits_i[exit_mask]
                            else:
                                cached_logits[exit_mask] = exit_logits_i[exit_mask]

                            per_exit_counts[exit_idx] = int(num_exit)

                            if torch.all(exit_mask):
                                # All remaining samples exit early
                                early_exit_used = True
                                self._remove_attn_hook()
                                self._remove_arm_kv_hook()
                                final_logits = exit_state['cached_logits'].clone() if exit_state else cached_logits
                                if exit_state:
                                    final_logits[exit_state['continue_indices']] = cached_logits[exit_state['continue_indices']]

                                remaining = len(self.blocks) - i - 1
                                total_exited = sum(per_exit_counts)
                                avg_sp = float(np.mean([float(v) for v in sparsity_per_layer.values()])) if sparsity_per_layer else 0.0
                                info = self._build_info(
                                    sparsity_per_layer, avg_sp, token_counts,
                                    blocks_executed, remaining, True, total_exited,
                                    confidence_threshold, router_keep_ratios, keep_ratio,
                                    token_sim_targets,
                                    all_exit_logits=all_exit_logits,
                                    all_depth_exit_probs=all_depth_exit_probs,
                                    per_exit_counts=per_exit_counts,
                                    kept_indices=first_prune_kept_indices,
                                    router_exit_scores=router_exit_scores,
                                    block_token_counts=block_token_counts,
                                )
                                return final_logits, info

                            # Partial exit — continue with remaining samples
                            continue_mask = ~exit_mask
                            continue_indices = torch.nonzero(continue_mask, as_tuple=True)[0]
                            num_exit_int = int(num_exit)

                            if exit_state is not None:
                                original_continue = exit_state['continue_indices'][continue_indices]
                                exit_state = {
                                    'cached_logits': cached_logits,
                                    'continue_indices': original_continue,
                                    'num_exited': B - len(original_continue),
                                }
                            else:
                                exit_state = {
                                    'cached_logits': cached_logits,
                                    'continue_indices': continue_indices,
                                    'num_exited': num_exit_int,
                                }

                            tokens = tokens[continue_indices]
                            # Slice router outputs to match remaining batch
                            if router_exit_scores is not None:
                                router_exit_scores = router_exit_scores[continue_indices]
                            if eval_keep_ratios is not None:
                                eval_keep_ratios = eval_keep_ratios[continue_indices]
                            if last_exit_confidence is not None:
                                last_exit_confidence = last_exit_confidence[continue_indices]
                            if _token_weights is not None:
                                _token_weights = _token_weights[continue_indices]
                            # Slice attention hook weights to match remaining batch
                            if self._last_attn_weights is not None:
                                self._last_attn_weights = self._last_attn_weights[continue_indices]
                            early_exit_used = True

        # Cleanup
        self._remove_attn_hook()
        self._remove_arm_kv_hook()

        # Full-depth classification
        tokens = self.norm(tokens)
        cls_final = tokens[:, 0]
        logits = self.head(cls_final)

        # Compute CLS depth similarity (exit_score supervision signal)
        # cosine_sim(CLS at first exit layer, CLS at final layer)
        cls_depth_sim = None
        if self.training and cls_at_exit_layers and self.early_exit_layers:
            first_exit_layer = self.early_exit_layers[0]
            if first_exit_layer in cls_at_exit_layers:
                cls_exit = cls_at_exit_layers[first_exit_layer]  # (B, C) detached
                cls_end = cls_final.detach()  # (B, C) detached
                cls_depth_sim = F.cosine_similarity(cls_exit, cls_end, dim=-1)  # (B,)
                cls_depth_sim = (cls_depth_sim + 1.0) / 2.0  # map [-1,1] → [0,1]

        # Merge early-exited and full-depth results
        if exit_state is not None:
            merged = exit_state['cached_logits'].clone()
            merged[exit_state['continue_indices']] = logits
            logits = merged
            num_exited = exit_state['num_exited']
        else:
            num_exited = 0

        avg_sp = float(np.mean([float(v) for v in sparsity_per_layer.values()])) if sparsity_per_layer else 0.0
        blocks_skipped = 0
        if early_exit_used:
            # Approximate: use the deepest exit layer that was used
            for eidx in reversed(range(len(self.early_exit_layers))):
                if per_exit_counts[eidx] > 0:
                    blocks_skipped = len(self.blocks) - self.early_exit_layers[eidx] - 1
                    break
        info = self._build_info(
            sparsity_per_layer, avg_sp, token_counts,
            blocks_executed, blocks_skipped,
            early_exit_used, num_exited,
            profile.get('confidence_threshold', 0.90),
            router_keep_ratios, keep_ratio,
            token_sim_targets,
            all_exit_logits=all_exit_logits,
            all_depth_exit_probs=all_depth_exit_probs,
            per_exit_counts=per_exit_counts,
            kept_indices=first_prune_kept_indices,
            router_exit_scores=router_exit_scores,
            block_token_counts=block_token_counts,
        )
        # Add depth similarity signal for exit_score supervision
        info['cls_depth_sim'] = cls_depth_sim
        return logits, info

    def _build_info(
        self, sparsity_per_layer, avg_sp, token_counts,
        blocks_executed, blocks_skipped, early_exit_used, num_exited,
        confidence_threshold, router_keep_ratios, keep_ratio_used,
        token_sim_targets=None,
        all_exit_logits=None, all_depth_exit_probs=None, per_exit_counts=None,
        kept_indices=None,
        router_exit_scores=None,
        block_token_counts=None,
    ) -> Dict:
        """Build info dict with router diagnostics."""
        # FLOPs for continued images (full depth with token counts per block)
        btc = block_token_counts if block_token_counts else token_counts
        flops_continued = self._estimate_flops(btc, blocks_executed)

        # Account for early exit savings
        # Exited images used blocks 0..exit_layer with actual token counts (including merge)
        B = router_keep_ratios.shape[0] if isinstance(router_keep_ratios, torch.Tensor) and router_keep_ratios.dim() > 0 else 1
        total_exited = sum(per_exit_counts) if per_exit_counts else 0

        if total_exited > 0 and B > 1:
            exit_flops_sum = 0.0
            for eidx, count in enumerate(per_exit_counts):
                if count > 0:
                    exit_layer = self.early_exit_layers[eidx]
                    # Exited images: actual token counts through exit_layer+1 blocks
                    exit_counts = btc[:exit_layer + 1] if btc else [197] * (exit_layer + 1)
                    exit_flops = self._estimate_flops(
                        exit_counts, exit_layer + 1
                    )
                    exit_flops_sum += count * exit_flops
            n_continued = B - total_exited
            flops_ratio = (exit_flops_sum + n_continued * flops_continued) / B
        else:
            flops_ratio = flops_continued

        # Backward-compat: last exit's logits/prob (used by training script)
        last_exit_logits = all_exit_logits[-1] if all_exit_logits else None
        last_depth_prob = all_depth_exit_probs[-1] if all_depth_exit_probs else None

        info = {
            'sparsity_per_layer': sparsity_per_layer,
            'avg_sparsity': avg_sp,
            'avg_keep_ratio': 1.0 - avg_sp,
            'token_counts': token_counts,
            'flops_ratio': flops_ratio,
            'flops_saved_pct': (1.0 - flops_ratio) * 100,
            'early_exit': early_exit_used,
            'early_exit_used': early_exit_used,
            'blocks_executed': blocks_executed,
            'blocks_skipped': blocks_skipped,
            'device_mode': self.device_mode,
            'num_early_exit_samples': num_exited,
            'confidence_threshold': confidence_threshold,
            # Router-specific diagnostics
            'router_keep_ratios': router_keep_ratios,
            'router_exit_scores': router_exit_scores if hasattr(self, 'use_unified_router') and self.use_unified_router else None,
            'router_keep_ratio_used': keep_ratio_used,
            'router_keep_ratio_mean': router_keep_ratios.mean() if router_keep_ratios is not None else keep_ratio_used,
            'router_keep_ratio_std': router_keep_ratios.std() if router_keep_ratios is not None else 0.0,
            # Token similarity auxiliary targets
            'token_sim_targets': token_sim_targets,
            'token_sim_target_mean': token_sim_targets.mean() if token_sim_targets is not None else None,
            'token_sim_target_std': token_sim_targets.std() if token_sim_targets is not None else None,
            # Multi-exit: all exit logits and depth probs (NOT detached — carry gradients)
            'all_exit_logits': all_exit_logits or [],
            'all_depth_exit_probs': all_depth_exit_probs or [],
            'per_exit_counts': per_exit_counts or [],
            # Backward compat: last exit (used by training script for exit_acc tracking)
            'exit_logits': last_exit_logits,
            'depth_exit_prob': last_depth_prob,
            'depth_exit_prob_mean': last_depth_prob.mean() if last_depth_prob is not None else None,
            'depth_exit_prob_std': last_depth_prob.std() if last_depth_prob is not None else None,
            'kept_indices': kept_indices,
            'block_token_counts': block_token_counts or [],
            # Fault-tolerant guard activations this forward (None when guards off)
            'ft_stats': dict(self._ft_stats) if self._ft_on() else None,
        }
        # Inline merge router losses (if any)
        if hasattr(self, '_inline_merge_losses') and self._inline_merge_losses:
            info['inline_merge_loss'] = torch.stack(self._inline_merge_losses).mean()
            self._inline_merge_losses = []
        return info

    @torch.no_grad()
    def calibrate_exit_threshold(self, val_loader, device, max_batches=50):
        """Calibrate per-exit confidence thresholds from softmax confidence distributions.

        Runs a forward pass with exits disabled, collects max softmax confidence
        at each exit point, and sets per-exit thresholds to achieve target_exit_rate
        via cascading.

        For n exits targeting total exit rate T, each exit targets:
            per_exit_rate = 1 - (1 - T)^(1/n)
        so the cascading product equals (1-T) continuing to full depth.
        """
        profile = self._profile
        # Skip calibration if thresholds are manually set in the profile
        if 'confidence_thresholds' in profile:
            thresholds = profile['confidence_thresholds']
            print(f"[calibrate] Using manual thresholds for {self.device_mode}: {thresholds}")
            return
        target_exit_rate = profile.get('target_exit_rate')
        if target_exit_rate is None or not profile.get('early_exit', False):
            print(f"[calibrate] Skipping -- no target_exit_rate for {self.device_mode}")
            return

        self.eval()
        n_exits = len(self.early_exit_layers)

        # Temporarily disable exits to collect probs for ALL samples at ALL exit points
        saved_threshold = profile.get('confidence_threshold', 0.99)
        saved_thresholds = profile.pop('confidence_thresholds', None)
        profile['confidence_threshold'] = 99.0  # nothing exits

        all_probs = [[] for _ in range(n_exits)]

        for i, (inputs, _) in enumerate(val_loader):
            if i >= max_batches:
                break
            inputs = inputs.to(device)
            _, info = self(inputs)
            for j, probs in enumerate(info.get('all_depth_exit_probs', [])):
                all_probs[j].append(probs.cpu())

        # Restore
        profile['confidence_threshold'] = saved_threshold

        if not any(probs for probs in all_probs):
            print("[calibrate] No exit probs collected — skipping")
            return

        # Per-exit target rate for cascading: 1 - (1-T)^(1/n)
        per_exit_rate = 1.0 - (1.0 - target_exit_rate) ** (1.0 / n_exits)
        percentile = (1.0 - per_exit_rate) * 100.0

        thresholds = []
        for j in range(n_exits):
            if all_probs[j]:
                probs_j = torch.cat(all_probs[j])
                thresh_j = float(np.percentile(probs_j.numpy(), percentile))
                thresholds.append(thresh_j)
            else:
                thresholds.append(0.5)

        profile['confidence_thresholds'] = thresholds

        # Simulate cascading to report effective rate
        probs_tensors = [torch.cat(p) if p else None for p in all_probs]
        if probs_tensors[0] is not None:
            n_samples = len(probs_tensors[0])
            active = torch.ones(n_samples, dtype=torch.bool)
            for j in range(n_exits):
                if probs_tensors[j] is not None:
                    exit_mask = active & (probs_tensors[j] > thresholds[j])
                    active[exit_mask] = False
            effective_rate = 1.0 - active.float().mean().item()
        else:
            effective_rate = 0.0

        thresh_strs = [f'{t:.4f}' for t in thresholds]
        exit_layers_str = [str(l) for l in self.early_exit_layers]
        print(f"[calibrate] {self.device_mode}: exits@blocks[{','.join(exit_layers_str)}] "
              f"thresholds=[{','.join(thresh_strs)}] "
              f"effective_exit_rate={effective_rate:.3f} (target={target_exit_rate})")

    def _estimate_flops(self, token_counts: List[int], blocks_executed: int) -> float:
        """Estimate FLOPs ratio vs baseline (same as SimpleSAP)."""
        counts = list(token_counts)
        while len(counts) < blocks_executed:
            counts.append(counts[-1])
        counts = counts[:blocks_executed]
        while len(counts) < 12:
            counts.append(0)
        actual = 0
        for i, n in enumerate(counts):
            if n > 0:
                actual += self.flops_counter._calculate_block_flops(n)
        return actual / self.flops_counter.base_flops
