"""
SAP_RL4EViT: Static Adaptive Pruning Inference Model

Context-aware Vision Transformer that dynamically modulates computation
based on both input complexity AND device state.

Three key mechanisms:
  1. Token pruning via O(1) entropy-based lookup table (replaces MAPPO agent)
  2. Early-exit fast path: easy images skip final blocks entirely
  3. Device-aware profiles: performance / balanced / power-save modes

Overhead vs baseline ViT:
    SAP overhead:           ~1.7M FLOPs  (0.14% of 1.25G baseline)
    RL4EViT agent overhead: ~60M FLOPs   (4.8% of baseline) -- ELIMINATED
    Early-exit savings:     up to 25% of remaining FLOPs for easy images

References:
    - RL4EViT (Lu et al., 2025): MAPPO-based token pruning foundation
    - DynamicViT (Rao et al., NeurIPS 2021): Gumbel-Softmax pruning
    - ToMe (Bolya et al., ICLR 2023): Bipartite token merging
    - EViT (Liang et al., ICLR 2022): Attention-based token selection
    - Early-Exit DNNs survey (ACM Computing Surveys, 2024)
    - TWDP (ASP-DAC 2025): Token-Weight Dual-Pruning for edge deployment
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import os
import numpy as np
from functools import partial
from typing import List, Dict, Optional, Tuple

from adaptive_pruning.components.entropy import EnhancedShannonEntropy
from adaptive_pruning.components.blocks import MaskedBlock, FusedPruningBlock
from adaptive_pruning.components.sap_lookup import SAPLookup
from adaptive_pruning.components.flops import ViTFlopsCounter
from adaptive_pruning.components.early_exit import EarlyExitHead
from adaptive_pruning.components.token_merging import merge_tokens, get_merge_ratio
from adaptive_pruning.components.attention_entropy import AttentionEntropyEstimator


# ============================================================
# Device-Aware Inference Profiles
# ============================================================

DEVICE_PROFILES = {
    'performance': {
        'description': 'Maximum accuracy, minimal pruning',
        'keep_ratio_scale': 1.3,    # Scale lookup ratios up (less pruning)
        'early_exit_threshold': 0.0, # Disable early exit (max accuracy)
        'confidence_threshold': 0.99,  # Very high confidence required for exit
        'min_keep': 0.5,
        'max_keep': 1.0,
        'percentile_key': None,      # No early exit
    },
    'balanced': {
        'description': 'Default SAP behavior (from RL training)',
        'keep_ratio_scale': 1.0,     # Use lookup ratios as-is
        'early_exit_threshold': 0.55, # Fallback if no percentiles
        'confidence_threshold': 0.90,  # Balanced confidence for early exit
        'min_keep': 0.3,
        'max_keep': 0.9,
        'percentile_key': 'p15',     # Exit for bottom 15% of samples (easy images)
    },
    'power_save': {
        'description': 'Maximum efficiency, aggressive pruning + early exit',
        'keep_ratio_scale': 0.7,     # Scale lookup ratios down (more pruning)
        'early_exit_threshold': 0.56, # Fallback if no percentiles
        'confidence_threshold': 0.80,  # More aggressive early exit
        'min_keep': 0.2,
        'max_keep': 0.7,
        'percentile_key': 'p25',     # Exit for bottom 25% of samples
    },
}


class SAP_RL4EViT(nn.Module):
    """
    Context-Aware Static Adaptive Pruning Vision Transformer.

    Addresses three aspects of context-aware inference:

    1. INPUT CONTEXT: Pixel entropy drives per-image pruning ratios via
       lookup table. Simple images are pruned aggressively (~60% sparsity),
       complex images conservatively (~40%).

    2. CONFIDENCE CONTEXT: Early-exit mechanism allows easy images to skip
       the final transformer blocks when the model is already confident at
       an intermediate layer. This provides "simplified attention for easy
       scenes" as the remaining blocks are never executed.

    3. DEVICE CONTEXT: Three inference profiles (performance / balanced /
       power_save) adjust pruning aggressiveness and early-exit thresholds
       based on the device's current operational requirements (e.g., battery
       level, thermal state, latency budget).

    Soft Pruning (Package Token):
        Instead of discarding pruned tokens (hard pruning), low-importance
        tokens are average-pooled into a single "package token" that preserves
        global context information. This recovers 2-4 percentage points of
        accuracy at minimal overhead (+1 token per pruning layer).

        Reference: SPViT (ECCV 2022) - Latency-Aware Soft Token Pruning

    Overhead analysis (per forward pass, ViT-Tiny 224x224):
        Pixel entropy (Sobel):        1.3M FLOPs   (0.10% of baseline)
        Lookup table read:            ~0 FLOPs     (array index)
        CLS-cosine ranking (x3):      0.34M FLOPs  (3 * 113K, O(N*C))
        Gather / index_select (x3):   0.05M FLOPs
        Package token mean (x3):      ~0.01M FLOPs (average pool pruned tokens)
        Early-exit head (optional):   0.004M FLOPs (LayerNorm + Linear)
        ---------------------------------------------------------
        Total SAP overhead:           ~1.7M FLOPs  (0.14% of 1.25G baseline)
        vs RL4EViT overhead:          ~60M FLOPs   (4.8% of baseline)

        Early-exit savings (easy images): skip 3 blocks = ~0.31G FLOPs (25%)
    """

    def __init__(
        self,
        lookup_table_path: Optional[str] = None,
        base_model_name: str = 'vit_tiny_patch16_224',
        prune_layers: List[int] = [3, 6, 9],
        num_classes: int = 10,
        num_buckets: int = 10,
        device_mode: str = 'balanced',
        early_exit_layer: int = 9,
        use_package_token: bool = True,
        use_token_merging: bool = False,
        complexity_signal: str = 'pixel_entropy',
        attn_block_indices: List[int] = [0, 1],
        attn_aggregation: str = 'mean',
    ):
        """
        Args:
            complexity_signal: Which signal to use for pruning ratio lookup.
                'pixel_entropy'    - Sobel edge density (default, Phase 3)
                'attention_entropy'- CLS-to-patch attention entropy from early blocks (Phase 4)
                'fixed'            - No complexity signal (use fixed_keep_ratio in forward)
            attn_block_indices: Which blocks to extract attention from when
                                 complexity_signal='attention_entropy'. [0, 1] by default.
            attn_aggregation: How to combine multi-block attention entropy.
                              'mean' | 'max' | 'last'
        """
        super().__init__()

        self.prune_layers = set(prune_layers)
        self.prune_layers_sorted = sorted(prune_layers)
        self.num_classes = num_classes
        self.early_exit_layer = early_exit_layer
        self.use_package_token = use_package_token
        self.use_token_merging = use_token_merging
        self.complexity_signal = complexity_signal

        # -- Device profile --
        self.set_device_mode(device_mode)

        # -- Load backbone ViT --
        backbone = timm.create_model(base_model_name, pretrained=True, num_classes=num_classes)

        # Extract components
        self.patch_embed = backbone.patch_embed
        self.cls_token = backbone.cls_token
        self.pos_embed = backbone.pos_embed
        self.pos_drop = backbone.pos_drop
        self.norm = backbone.norm
        self.head = backbone.head
        self.embed_dim = backbone.embed_dim
        self.num_heads = backbone.blocks[0].attn.num_heads

        # Replace blocks with MaskedBlocks (reuses RL4EViT weights)
        self.blocks = nn.ModuleList()
        for blk in backbone.blocks:
            new_blk = MaskedBlock(
                dim=blk.norm1.normalized_shape[0],
                num_heads=blk.attn.num_heads,
                mlp_ratio=4.,
                qkv_bias=blk.attn.qkv.bias is not None,
                norm_layer=partial(nn.LayerNorm, eps=1e-6),
            )
            new_blk.load_state_dict(blk.state_dict(), strict=False)
            self.blocks.append(new_blk)

        # -- Early-exit head at the last pruning layer --
        # Cost: LayerNorm(192) + Linear(192, 10) = 1,930 params, ~4K FLOPs
        self.early_exit_head = EarlyExitHead(self.embed_dim, num_classes)

        # -- Lightweight entropy processor (pixel entropy only) --
        self.entropy_processor = EnhancedShannonEntropy(
            num_classes=num_classes,
            entropy_layers=prune_layers,
        )

        # -- SAP lookup table --
        if lookup_table_path and os.path.exists(lookup_table_path):
            self.sap_lookup = SAPLookup.load(lookup_table_path)
            print(f"[SAP] Loaded lookup table from {lookup_table_path}")
            print(self.sap_lookup.summary())
        else:
            self.sap_lookup = SAPLookup(num_buckets=num_buckets)
            print(f"[SAP] Using default linear lookup table (K={num_buckets})")

        # Re-apply device mode to calibrate early-exit from loaded metadata
        self.set_device_mode(device_mode)

        # FLOPs counter
        self.flops_counter = ViTFlopsCounter(base_model_name)

        # Attention hook for ablation (CLS-attention scoring)
        self._last_attn_weights = None
        self._attn_hooks = []

        # Attention entropy estimator (Phase 4)
        # Installs persistent hooks when complexity_signal='attention_entropy'
        self._attn_entropy_estimator = AttentionEntropyEstimator(
            block_indices=attn_block_indices,
            aggregation=attn_aggregation,
            normalize=True,
        )
        if self.complexity_signal == 'attention_entropy':
            self._attn_entropy_estimator.install_hooks(self.blocks)
            print(f"[SAP] complexity_signal='attention_entropy' "
                  f"(blocks={attn_block_indices}, aggregation='{attn_aggregation}')")
        else:
            print(f"[SAP] complexity_signal='{self.complexity_signal}'")

        del backbone  # free memory

    def _register_attn_hooks(self):
        """Register forward hooks to capture attention weights for ablation."""
        self._remove_attn_hooks()
        for i, blk in enumerate(self.blocks):
            # Register hook on the block before each pruning layer
            if (i + 1) in self.prune_layers:
                hook = blk.attn.register_forward_hook(self._attn_hook_fn)
                self._attn_hooks.append(hook)

    def _remove_attn_hooks(self):
        """Remove all attention hooks."""
        for h in self._attn_hooks:
            h.remove()
        self._attn_hooks = []

    def _attn_hook_fn(self, module, input, output):
        """Hook to capture attention weights from MaskedAttention."""
        # MaskedAttention stores attn weights during forward if we extract them
        # We need to recompute from q, k -- capture from the module's forward
        x = input[0]
        B, N, C = x.shape
        qkv = module.qkv(x).reshape(B, N, 3, module.num_heads, C // module.num_heads).permute(2, 0, 3, 1, 4)
        q, k, _ = qkv.unbind(0)
        scale = (C // module.num_heads) ** -0.5
        attn = (q @ k.transpose(-2, -1)) * scale
        attn = attn.softmax(dim=-1)
        self._last_attn_weights = attn.detach()

    # ============================================================
    # Device-Aware Profile Management
    # ============================================================

    def set_device_mode(self, mode: str) -> None:
        """
        Switch inference profile based on device state.

        Args:
            mode: 'performance' | 'balanced' | 'power_save'

        This can be called at runtime to adapt to changing conditions:
            model.set_device_mode('power_save')  # battery low
            model.set_device_mode('performance')  # plugged in

        Early exit thresholds are auto-calibrated from entropy percentiles
        stored in the lookup table metadata (if available).
        """
        if mode not in DEVICE_PROFILES:
            raise ValueError(f"Unknown mode '{mode}'. Use: {list(DEVICE_PROFILES.keys())}")

        self.device_mode = mode
        self._profile = DEVICE_PROFILES[mode].copy()

        # Auto-calibrate early exit threshold from metadata percentiles
        percentile_key = self._profile.get('percentile_key')
        if percentile_key and hasattr(self, 'sap_lookup'):
            percentiles = self.sap_lookup.metadata.get('entropy_percentiles', {})
            if percentile_key in percentiles:
                calibrated_threshold = percentiles[percentile_key]
                self._profile['early_exit_threshold'] = calibrated_threshold
                print(f"[SAP] Auto-calibrated early_exit_threshold for '{mode}': {calibrated_threshold:.4f} (from {percentile_key})")

    def get_device_profile(self) -> Dict:
        """Return current device profile configuration."""
        return {
            'mode': self.device_mode,
            **self._profile,
        }

    # ============================================================
    # Token Importance Scoring
    # ============================================================

    def _compute_token_importance(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Compute token importance via CLS-patch cosine similarity.

        O(N * C) per call -- 113K FLOPs for ViT-Tiny.

        Args:
            tokens: (B, N, C) current token embeddings (CLS at index 0)

        Returns:
            scores: (B, N-1) importance score per patch token
        """
        cls_token = tokens[:, 0:1, :]   # (B, 1, C)
        patch_tokens = tokens[:, 1:, :]  # (B, N-1, C)

        cls_norm = F.normalize(cls_token, p=2, dim=-1)
        patch_norm = F.normalize(patch_tokens, p=2, dim=-1)

        scores = (patch_norm * cls_norm).sum(dim=-1)  # (B, N-1)
        return scores

    # ============================================================
    # Early-Exit Decision
    # ============================================================

    def _should_early_exit(self, pixel_entropy: torch.Tensor) -> torch.Tensor:
        """
        Determine which samples in the batch can exit early.

        An image exits early if its pixel entropy is below the profile's
        threshold -- meaning it's a "simple" image that doesn't need the
        full network depth.

        Args:
            pixel_entropy: (B,) pixel entropy values in [0, 1]

        Returns:
            exit_mask: (B,) boolean tensor, True = can exit early
        """
        threshold = self._profile['early_exit_threshold']
        if threshold <= 0.0:
            # Early exit disabled in this profile
            return torch.zeros(pixel_entropy.shape[0], dtype=torch.bool,
                               device=pixel_entropy.device)

        return pixel_entropy < threshold

    # ============================================================
    # Forward Pass
    # ============================================================

    def forward(
        self,
        x: torch.Tensor,
        precomputed_entropy: Optional[torch.Tensor] = None,
        fixed_keep_ratio: Optional[float] = None,
        random_selection: bool = False,
        use_attention_scores: bool = False,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Context-aware SAP forward pass with PER-SAMPLE early exit.

        Three levels of adaptation:
          1. Per-image token pruning ratio (entropy lookup)
          2. Per-sample early-exit for easy images (skip final blocks)
          3. Device-mode scaling of pruning aggressiveness

        Soft pruning: At each pruning layer, pruned tokens are average-pooled
        into a single "package token" instead of being discarded, preserving
        global context information (SPViT, ECCV 2022).

        Args:
            x: (B, 3, H, W) input images
            precomputed_entropy: (B,) optional pre-computed entropy values
                to skip Sobel computation during inference
            fixed_keep_ratio: If set, use this constant ratio for ALL images
                instead of entropy-based lookup (ablation parameter)
            random_selection: If True, use random token selection instead of
                CLS-cosine scoring (ablation parameter)
            use_attention_scores: If True, use CLS attention weights from
                the preceding block instead of CLS-cosine similarity
                (ablation parameter)

        Returns:
            logits: (B, num_classes) classification output
            info:   dict with pruning statistics and overhead data
        """
        B = x.shape[0]
        profile = self._profile

        # --- Step 1: Compute image complexity (pre-inference signals) ---
        use_attn_entropy = (
            self.complexity_signal == 'attention_entropy'
            and fixed_keep_ratio is None
            and precomputed_entropy is None
        )

        if fixed_keep_ratio is not None:
            # Ablation: skip entropy, use constant ratio
            pixel_entropy = torch.full((B,), 0.5, device=x.device)
        elif precomputed_entropy is not None:
            # Use cached entropy to skip Sobel computation (~1.7ms savings)
            pixel_entropy = precomputed_entropy.to(x.device)
        elif use_attn_entropy:
            # Attention entropy: placeholder until early blocks run
            # Will be updated after blocks run (hooks capture attention)
            pixel_entropy = torch.full((B,), 0.5, device=x.device)
            self._attn_entropy_estimator.reset()
        else:
            # Default: pixel entropy (Sobel edge density)
            temperature = self.sap_lookup.metadata.get('temperature', 1.0)
            use_multiscale = self.sap_lookup.metadata.get('use_multiscale', False)
            use_composite = self.sap_lookup.metadata.get('use_composite', False)

            with torch.no_grad():
                if use_composite:
                    pixel_entropy = self.entropy_processor.compute_composite_complexity(x, temperature=temperature)
                elif use_multiscale:
                    pixel_entropy = self.entropy_processor.compute_multiscale_complexity(x, temperature=temperature)
                else:
                    pixel_entropy = self.entropy_processor.compute_pixel_entropy(x, temperature=temperature)  # (B,)

        # --- Step 2: Early-exit decision (per sample) ---
        # Note: if use_attn_entropy, this is a placeholder; updated after early blocks run
        exit_mask = self._should_early_exit(pixel_entropy)  # (B,) bool
        num_early = exit_mask.sum().item()

        # --- Attention hooks for ablation (token scoring) ---
        if use_attention_scores:
            self._register_attn_hooks()

        # --- Step 3: Patch embedding ---
        tokens = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat((cls_tokens, tokens), dim=1)  # (B, 197, C)
        tokens = tokens + self.pos_embed
        tokens = self.pos_drop(tokens)

        N_initial = tokens.shape[1]

        # Token size tracking for token merging (weighted average by size)
        if self.use_token_merging:
            self._token_size = torch.ones(B, N_initial, device=x.device)

        # Tracking
        token_counts = [N_initial]
        sparsity_per_layer = {}
        early_exit_used = False
        blocks_executed = 0

        # Per-sample early exit state (will be set at early_exit_layer)
        exit_state = None

        # Track original pixel_entropy for continuing samples
        original_pixel_entropy = pixel_entropy

        # Determine first pruning layer for attention entropy update
        first_prune_layer = self.prune_layers_sorted[0] if self.prune_layers_sorted else None
        attn_entropy_updated = False

        # --- Step 4: Process transformer blocks ---
        for i, blk in enumerate(self.blocks):
            # Update complexity from attention entropy just before first pruning layer
            # (hooks have already captured attention from preceding blocks)
            if use_attn_entropy and not attn_entropy_updated and i == first_prune_layer:
                attn_complexity = self._attn_entropy_estimator.get_complexity(device=x.device)
                if attn_complexity is not None:
                    pixel_entropy = attn_complexity
                    original_pixel_entropy = pixel_entropy
                    # Recompute early-exit mask with the real complexity signal
                    exit_mask = self._should_early_exit(pixel_entropy)
                    num_early = exit_mask.sum().item()
                attn_entropy_updated = True

            if i in self.prune_layers:
                N_current = tokens.shape[1]
                current_B = tokens.shape[0]

                # 4a. Determine keep ratio
                if fixed_keep_ratio is not None:
                    # Ablation: constant ratio for all images
                    keep_ratio = torch.full((current_B,), fixed_keep_ratio, device=tokens.device)
                else:
                    # O(1) lookup for keep ratio (device-mode scaled)
                    keep_ratio = self.sap_lookup.get_ratio(pixel_entropy, layer=i)
                    keep_ratio = keep_ratio * profile['keep_ratio_scale']
                    keep_ratio = torch.clamp(keep_ratio,
                                             profile['min_keep'],
                                             profile['max_keep'])

                num_patch = N_current - 1

                if self.use_token_merging:
                    # 4b-alt. Token Merging (ATM-style bipartite matching)
                    # Merge similar tokens instead of dropping them
                    num_to_merge = int((1.0 - keep_ratio.mean().item()) * num_patch)
                    num_to_merge = max(0, min(num_to_merge, num_patch - 1))

                    if num_to_merge > 0:
                        token_size = getattr(self, '_token_size', None)
                        tokens, token_size = merge_tokens(
                            tokens, r=num_to_merge, cls_token=True, size=token_size
                        )
                        self._token_size = token_size

                    avg_sparsity = 1.0 - (tokens.shape[1] - 1) / num_patch
                    sparsity_per_layer[i] = max(0.0, avg_sparsity)
                    token_counts.append(tokens.shape[1])
                else:
                    # 4b. Token importance scoring
                    if random_selection:
                        # Ablation: random token selection
                        scores = torch.rand(current_B, num_patch, device=tokens.device)
                    elif use_attention_scores and hasattr(self, '_last_attn_weights'):
                        # Ablation: CLS attention from preceding block
                        # _last_attn_weights: (B, num_heads, N, N) from hook
                        attn = self._last_attn_weights
                        # CLS row (index 0) attending to patches (index 1:)
                        cls_attn = attn[:, :, 0, 1:]  # (B, H, N_patch)
                        scores = cls_attn.mean(dim=1)  # Average across heads -> (B, N_patch)
                        # Trim/pad if token count changed from previous layer
                        if scores.shape[1] != num_patch:
                            scores = scores[:, :num_patch] if scores.shape[1] > num_patch else \
                                F.pad(scores, (0, num_patch - scores.shape[1]), value=0.0)
                    else:
                        # Default: CLS-cosine similarity ranking
                        scores = self._compute_token_importance(tokens)

                    # 4c. Select top-k tokens
                    num_keep = (keep_ratio * num_patch).long()
                    num_keep = torch.clamp(num_keep, min=1, max=num_patch)

                    min_keep = num_keep.min().item()
                    _, top_indices = torch.topk(scores, k=min_keep, dim=1)

                    # Gather: CLS + top-k patches
                    gather_indices = top_indices + 1
                    cls_tok = tokens[:, 0:1, :]
                    gather_exp = gather_indices.unsqueeze(-1).expand(-1, -1, self.embed_dim)
                    kept_patches = torch.gather(tokens, 1, gather_exp)

                    # 4c+. Soft pruning: aggregate pruned tokens into package token
                    if self.use_package_token and min_keep < num_patch:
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

                    # Record sparsity
                    avg_sparsity = 1.0 - (num_keep.float().mean() / num_patch)
                    sparsity_per_layer[i] = avg_sparsity.item()
                    token_counts.append(tokens.shape[1])

                tokens = blk(tokens)
                blocks_executed += 1

                # 4d. Early-exit check at the designated layer (Two-Stage Framework)
                if i == self.early_exit_layer:
                    # Compute early exit logits using the MAIN classification head
                    # (norm + head) which is properly trained, instead of the
                    # separate early_exit_head which may be untrained.
                    cls_feat = tokens[:, 0]
                    early_logits = self.head(self.norm(cls_feat))

                    # Stage 2: Compute prediction confidence for early exit decision
                    early_probs = F.softmax(early_logits, dim=-1)
                    pred_confidence = early_probs.max(dim=-1)[0]  # (current_B,)

                    # Confidence-based exit mask (Two-Stage: uses model-aware signal)
                    confidence_threshold = self._profile.get('confidence_threshold', 0.90)
                    exit_mask_confidence = pred_confidence > confidence_threshold

                    # Combine entropy mask (Stage 1 fallback) with confidence mask (Stage 2)
                    # A sample exits if EITHER: low entropy OR high confidence
                    combined_exit_mask = exit_mask | exit_mask_confidence
                    num_exit = combined_exit_mask.sum().item()
                    num_confidence_exit = exit_mask_confidence.sum().item()

                    # ================================================================
                    # PER-SAMPLE EARLY EXIT (NEW IMPLEMENTATION)
                    # ================================================================
                    if num_exit > 0:
                        # Initialize cached logits for ALL original samples
                        cached_logits = torch.zeros(B, self.num_classes, device=x.device)

                        # If we have exit_state from previous partial exit (shouldn't happen in current design)
                        # but handle it gracefully
                        if exit_state is not None:
                            # Map current indices back to original indices
                            original_exit_indices = exit_state['continue_indices'][combined_exit_mask]
                            cached_logits = exit_state['cached_logits'].clone()
                            cached_logits[original_exit_indices] = early_logits[combined_exit_mask]
                        else:
                            # First exit - direct mapping
                            cached_logits[combined_exit_mask] = early_logits[combined_exit_mask]

                        # If ALL samples exited, return immediately
                        if num_exit == current_B:
                            early_exit_used = True
                            if use_attention_scores:
                                self._remove_attn_hooks()

                            # If we had previous partial exits, merge with cached
                            if exit_state is not None:
                                final_logits = exit_state['cached_logits'].clone()
                                final_logits[exit_state['continue_indices']] = cached_logits[exit_state['continue_indices']]
                            else:
                                final_logits = cached_logits

                            # Compute stats for skipped blocks
                            remaining_blocks = len(self.blocks) - i - 1
                            blocks_skipped = remaining_blocks
                            skip_flops_pct = (remaining_blocks / len(self.blocks)) * 100

                            info = {
                                'pixel_entropy': original_pixel_entropy.detach(),
                                'sparsity_per_layer': sparsity_per_layer,
                                'avg_sparsity': float(np.mean(list(sparsity_per_layer.values()))),
                                'avg_keep_ratio': 1.0 - float(np.mean(list(sparsity_per_layer.values()))),
                                'token_counts': token_counts,
                                'flops_ratio': self._estimate_flops(token_counts, blocks_executed),
                                'flops_saved_pct': (1.0 - self._estimate_flops(token_counts, blocks_executed)) * 100,
                                'early_exit': True,
                                'early_exit_used': True,
                                'early_exit_layer': i,
                                'blocks_executed': blocks_executed,
                                'blocks_skipped': blocks_skipped,
                                'blocks_skipped_pct': skip_flops_pct,
                                'device_mode': self.device_mode,
                                'num_early_exit_samples': num_exit,
                                # Two-stage metrics
                                'early_exit_confidence': pred_confidence.mean().item(),
                                'confidence_exit_count': num_confidence_exit,
                                'entropy_exit_count': num_early,
                                'confidence_threshold': confidence_threshold,
                            }
                            return final_logits, info

                        # PARTIAL EXIT: Some samples exit, others continue
                        # Filter to non-exited samples only for remaining computation
                        continue_mask = ~combined_exit_mask
                        continue_indices = torch.nonzero(continue_mask, as_tuple=True)[0]

                        # Store state for merging later
                        if exit_state is not None:
                            # Map continue_indices back to original batch indices
                            original_continue_indices = exit_state['continue_indices'][continue_indices]
                            exit_state = {
                                'cached_logits': cached_logits,
                                'continue_indices': original_continue_indices,
                                'combined_exit_mask': combined_exit_mask,
                                'original_B': B,
                                'num_exited': B - len(original_continue_indices),
                            }
                        else:
                            exit_state = {
                                'cached_logits': cached_logits,
                                'continue_indices': continue_indices,
                                'combined_exit_mask': combined_exit_mask,
                                'original_B': B,
                                'num_exited': num_exit,
                            }

                        # Process only continuing samples through remaining layers
                        tokens = tokens[continue_indices]  # (num_continue, N, C)
                        pixel_entropy = pixel_entropy[continue_indices]  # Update for remaining samples
                        exit_mask = exit_mask[continue_indices]  # Update exit mask for remaining

                        early_exit_used = True  # Mark that we used early exit

            else:
                tokens = blk(tokens)
                token_counts.append(tokens.shape[1])
                blocks_executed += 1

        # --- Step 5: Full-depth classification ---
        tokens = self.norm(tokens)
        cls_output = tokens[:, 0]
        logits = self.head(cls_output)

        # --- Step 6: Merge early-exited and full-depth results ---
        if exit_state is not None:
            # Merge: cached logits for exited samples, new logits for continuing samples
            merged_logits = exit_state['cached_logits'].clone()
            merged_logits[exit_state['continue_indices']] = logits
            logits = merged_logits
            num_exited = exit_state['num_exited']
        else:
            num_exited = 0

        # --- Cleanup attention hooks ---
        if use_attention_scores:
            self._remove_attn_hooks()

        # --- Overhead & stats ---
        avg_sparsity = float(np.mean(list(sparsity_per_layer.values()))) if sparsity_per_layer else 0.0

        info = {
            'pixel_entropy': original_pixel_entropy.detach(),
            'sparsity_per_layer': sparsity_per_layer,
            'avg_sparsity': avg_sparsity,
            'avg_keep_ratio': 1.0 - avg_sparsity,
            'token_counts': token_counts,
            'flops_ratio': self._estimate_flops(token_counts, blocks_executed),
            'flops_saved_pct': (1.0 - self._estimate_flops(token_counts, blocks_executed)) * 100,
            'early_exit': early_exit_used,
            'early_exit_used': early_exit_used,
            'blocks_executed': blocks_executed,
            'blocks_skipped': 0 if not early_exit_used else (len(self.blocks) - self.early_exit_layer - 1),
            'device_mode': self.device_mode,
            'num_early_exit_samples': num_exited,
            # Two-stage metrics
            'early_exit_confidence': 0.0,
            'confidence_exit_count': 0,
            'entropy_exit_count': num_early,
            'confidence_threshold': self._profile.get('confidence_threshold', 0.90),
        }

        return logits, info

    # ============================================================
    # FLOPs Estimation
    # ============================================================

    def _estimate_flops(self, token_counts: List[int], blocks_executed: int) -> float:
        """Estimate FLOPs ratio vs baseline for the actual blocks executed."""
        counts = list(token_counts)
        # Only count FLOPs for blocks actually executed
        while len(counts) < blocks_executed:
            counts.append(counts[-1])
        # Truncate to blocks_executed
        counts = counts[:blocks_executed]
        # Pad with zeros for skipped blocks (no FLOPs)
        while len(counts) < 12:
            counts.append(0)

        actual_flops = 0
        for i, n in enumerate(counts):
            if n > 0:
                actual_flops += self.flops_counter._calculate_block_flops(n)

        return actual_flops / self.flops_counter.base_flops

    # ============================================================
    # Weight Loading
    # ============================================================

    def load_from_rl4evit(self, checkpoint_path: str, strict: bool = False) -> None:
        """
        Load weights from a trained RL4EViT checkpoint.

        Reuses: patch_embed, blocks, norm, head, cls_token, pos_embed.
        Ignores: early_exits, MAPPO agent weights.
        """
        state_dict = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

        if 'model_state_dict' in state_dict:
            state_dict = state_dict['model_state_dict']

        # Filter out keys we don't need
        filtered = {}
        skip_prefixes = ('entropy_processor',)
        for k, v in state_dict.items():
            if any(k.startswith(p) for p in skip_prefixes):
                continue
            # Map RL4EViT early_exit keys to our single early_exit_head
            if k.startswith('early_exits.9.'):
                new_key = k.replace('early_exits.9.', 'early_exit_head.')
                filtered[new_key] = v
            elif k.startswith('early_exits.'):
                # Skip other early exit heads (layers 3, 6)
                continue
            else:
                filtered[k] = v

        missing, unexpected = self.load_state_dict(filtered, strict=strict)
        print(f"[SAP] Loaded RL4EViT weights from {checkpoint_path}")
        print(f"[SAP]   Missing keys: {len(missing)}")
        print(f"[SAP]   Unexpected keys: {len(unexpected)}")
        if missing:
            print(f"[SAP]   Missing (expected): {missing[:5]}{'...' if len(missing) > 5 else ''}")

    # ============================================================
    # Introspection
    # ============================================================

    def count_parameters(self) -> Dict[str, int]:
        """Report parameter counts for overhead analysis."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)

        breakdown = {}
        for name, module in self.named_children():
            n = sum(p.numel() for p in module.parameters())
            if n > 0:
                breakdown[name] = n

        early_exit_params = sum(p.numel() for p in self.early_exit_head.parameters())

        return {
            'total': total,
            'trainable': trainable,
            'breakdown': breakdown,
            'sap_extra_params': early_exit_params,
            'early_exit_head_params': early_exit_params,
            'lookup_storage_bytes': self.sap_lookup.num_buckets * 4,
        }


# ============================================================
# SimpleSAP: Simplified Static Adaptive Pruning
# ============================================================

SIMPLE_PROFILES = {
    'performance': {
        'keep_ratio': 0.90,
        'confidence_threshold': 0.99,
        'early_exit': False,
    },
    'balanced': {
        'keep_ratio': 0.85,
        'confidence_threshold': 0.90,
        'early_exit': True,
    },
    'power_save': {
        'keep_ratio': 0.60,
        'confidence_threshold': 0.80,
        'early_exit': True,
    },
}


class SimpleSAP(nn.Module):
    """
    Simplified Static Adaptive Pruning Vision Transformer.

    Based on ablation findings that showed:
    - Pixel entropy adds marginal value over fixed keep ratios
    - CLS-cosine scoring adds negligible value after fine-tuning
    - Knowledge distillation is the dominant accuracy factor

    Key simplifications vs SAP_RL4EViT:
    - No entropy computation (saves ~1.7ms per inference)
    - No lookup table (fixed keep ratio per device profile)
    - CLS-attention scoring (slightly better in power_save)
    - Uses timm blocks directly (no MaskedBlock overhead)
    - Confidence-only early exit (no entropy threshold)

    Usage:
        model = SimpleSAP(num_classes=10, device_mode='balanced')
        model.load_weights('models/checkpoints/sap_finetuned.pth')
        logits, info = model(images)
    """

    def __init__(
        self,
        base_model_name: str = 'vit_tiny_patch16_224',
        prune_layers: List[int] = [3, 6, 9],
        num_classes: int = 10,
        device_mode: str = 'balanced',
        early_exit_layer: int = 9,
        use_package_token: bool = True,
        scoring: str = 'attention',  # 'attention', 'cosine', or 'random'
        use_attn_entropy: bool = False,
        attn_block_indices: List[int] = [0, 1],
        attn_aggregation: str = 'mean',
        lookup_table_path: Optional[str] = None,
    ):
        """
        Args:
            use_attn_entropy: If True, use attention entropy as adaptive complexity
                signal to replace the fixed keep_ratio. Requires a lookup table.
            attn_block_indices: Which blocks to extract attention from.
            attn_aggregation: 'mean' | 'max' | 'last'
            lookup_table_path: Path to SAPLookup table (required if use_attn_entropy=True).
        """
        super().__init__()

        self.prune_layers = set(prune_layers)
        self.prune_layers_sorted = sorted(prune_layers)
        self.num_classes = num_classes
        self.early_exit_layer = early_exit_layer
        self.use_package_token = use_package_token
        self.scoring = scoring
        self.use_attn_entropy = use_attn_entropy

        # Device profile
        self.set_device_mode(device_mode)

        # Load backbone ViT (use timm blocks directly — no MaskedBlock overhead)
        backbone = timm.create_model(base_model_name, pretrained=True, num_classes=num_classes)

        self.patch_embed = backbone.patch_embed
        self.cls_token = backbone.cls_token
        self.pos_embed = backbone.pos_embed
        self.pos_drop = backbone.pos_drop
        self.norm = backbone.norm
        self.head = backbone.head
        self.embed_dim = backbone.embed_dim
        self.num_heads = backbone.blocks[0].attn.num_heads

        # Use timm blocks directly (faster than MaskedBlock wrapper)
        self.blocks = backbone.blocks

        # Early-exit head
        self.early_exit_head = EarlyExitHead(self.embed_dim, num_classes)

        # FLOPs counter
        self.flops_counter = ViTFlopsCounter(base_model_name)

        # Attention hook state (for token scoring)
        self._last_attn_weights = None
        self._attn_hook = None

        # Attention entropy estimator (Phase 4) — for adaptive complexity signal
        self._attn_entropy_estimator = AttentionEntropyEstimator(
            block_indices=attn_block_indices,
            aggregation=attn_aggregation,
            normalize=True,
        )
        if self.use_attn_entropy:
            self._attn_entropy_estimator.install_hooks(self.blocks)
            print(f"[SimpleSAP] use_attn_entropy=True "
                  f"(blocks={attn_block_indices}, aggregation='{attn_aggregation}')")

        # Optional lookup table for attn entropy → keep ratio mapping
        if lookup_table_path and os.path.exists(lookup_table_path):
            self.sap_lookup = SAPLookup.load(lookup_table_path)
            print(f"[SimpleSAP] Loaded lookup table from {lookup_table_path}")
        else:
            self.sap_lookup = None

        del backbone

    def set_device_mode(self, mode: str) -> None:
        if mode not in SIMPLE_PROFILES:
            raise ValueError(f"Unknown mode '{mode}'. Use: {list(SIMPLE_PROFILES.keys())}")
        self.device_mode = mode
        self._profile = SIMPLE_PROFILES[mode].copy()

    def _install_attn_hook(self, block_idx: int):
        """Install hook on a specific block's attention to capture weights."""
        self._remove_attn_hook()
        blk = self.blocks[block_idx]
        self._attn_hook = blk.attn.register_forward_hook(self._hook_fn)

    def _remove_attn_hook(self):
        if self._attn_hook is not None:
            self._attn_hook.remove()
            self._attn_hook = None

    def _hook_fn(self, module, input, output):
        """Capture CLS attention weights from self-attention."""
        x = input[0]
        B, N, C = x.shape
        qkv = module.qkv(x).reshape(B, N, 3, module.num_heads, C // module.num_heads).permute(2, 0, 3, 1, 4)
        q, k, _ = qkv.unbind(0)
        scale = (C // module.num_heads) ** -0.5
        attn = (q @ k.transpose(-2, -1)) * scale
        attn = attn.softmax(dim=-1)
        # CLS attention to patches: average across heads
        self._last_attn_weights = attn[:, :, 0, 1:].mean(dim=1).detach()  # (B, N-1)

    def _score_tokens(self, tokens: torch.Tensor, num_patch: int) -> torch.Tensor:
        """Score patch tokens for pruning."""
        B = tokens.shape[0]
        if self.scoring == 'random':
            return torch.rand(B, num_patch, device=tokens.device)
        elif self.scoring == 'attention' and self._last_attn_weights is not None:
            scores = self._last_attn_weights
            # Handle size mismatch if tokens were pruned
            if scores.shape[1] != num_patch:
                if scores.shape[1] > num_patch:
                    scores = scores[:, :num_patch]
                else:
                    scores = F.pad(scores, (0, num_patch - scores.shape[1]), value=0.0)
            return scores
        else:
            # Fallback: CLS-cosine similarity
            cls_norm = F.normalize(tokens[:, 0:1, :], p=2, dim=-1)
            patch_norm = F.normalize(tokens[:, 1:, :], p=2, dim=-1)
            return (patch_norm * cls_norm).sum(dim=-1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """
        Simplified forward pass. Fixed ratio (or attn-entropy adaptive), confidence-based exit.
        """
        B = x.shape[0]
        profile = self._profile
        base_keep_ratio = profile['keep_ratio']

        # Attention entropy: reset captured attentions before forward
        if self.use_attn_entropy:
            self._attn_entropy_estimator.reset()

        # Patch embedding
        tokens = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat((cls_tokens, tokens), dim=1)
        tokens = tokens + self.pos_embed
        tokens = self.pos_drop(tokens)

        N_initial = tokens.shape[1]
        token_counts = [N_initial]
        sparsity_per_layer = {}
        early_exit_used = False
        blocks_executed = 0
        exit_state = None

        # Per-image keep ratios (scalar or tensor depending on attn_entropy)
        attn_entropy_updated = False
        complexity_signal = torch.full((B,), 0.5, device=x.device)  # placeholder
        first_prune_layer = self.prune_layers_sorted[0] if self.prune_layers_sorted else None

        for i, blk in enumerate(self.blocks):
            # Update attention entropy signal just before first pruning layer
            if self.use_attn_entropy and not attn_entropy_updated and i == first_prune_layer:
                attn_complexity = self._attn_entropy_estimator.get_complexity(device=x.device)
                if attn_complexity is not None:
                    complexity_signal = attn_complexity
                attn_entropy_updated = True

            if i in self.prune_layers:
                N_current = tokens.shape[1]
                current_B = tokens.shape[0]
                num_patch = N_current - 1

                # Determine keep ratio: adaptive (attn entropy) or fixed
                if self.use_attn_entropy and self.sap_lookup is not None:
                    # Use attention entropy via lookup table for adaptive ratio
                    keep_ratio_t = self.sap_lookup.get_ratio(
                        complexity_signal[:current_B], layer=i
                    )
                    keep_ratio_t = torch.clamp(
                        keep_ratio_t,
                        profile.get('min_keep', 0.2),
                        profile.get('max_keep', 1.0),
                    )
                    # Use minimum keep ratio across batch for consistent tensor shape
                    keep_ratio = keep_ratio_t.mean().item()
                else:
                    keep_ratio = base_keep_ratio

                # Install attention hook on preceding block for next pruning layer
                if self.scoring == 'attention' and i > 0:
                    # Hook was installed before this block ran; use captured weights
                    pass

                # Score and prune
                scores = self._score_tokens(tokens, num_patch)

                num_keep = max(1, min(int(keep_ratio * num_patch), num_patch))
                _, top_indices = torch.topk(scores, k=num_keep, dim=1)

                gather_indices = top_indices + 1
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

            # Install hook on block before next pruning layer
            if self.scoring == 'attention':
                next_prune = None
                for pl in self.prune_layers_sorted:
                    if pl > i:
                        next_prune = pl
                        break
                if next_prune is not None and i == next_prune - 1:
                    self._install_attn_hook(i)

            tokens = blk(tokens)
            token_counts.append(tokens.shape[1])
            blocks_executed += 1

            # Early exit at designated layer
            if i == self.early_exit_layer and profile.get('early_exit', False):
                cls_feat = tokens[:, 0]
                early_logits = self.head(self.norm(cls_feat))
                early_probs = F.softmax(early_logits, dim=-1)
                pred_confidence = early_probs.max(dim=-1)[0]

                confidence_threshold = profile['confidence_threshold']
                exit_mask = pred_confidence > confidence_threshold
                num_exit = exit_mask.sum().item()

                if num_exit > 0:
                    cached_logits = torch.zeros(B, self.num_classes, device=x.device)

                    if exit_state is not None:
                        original_exit_indices = exit_state['continue_indices'][exit_mask]
                        cached_logits = exit_state['cached_logits'].clone()
                        cached_logits[original_exit_indices] = early_logits[exit_mask]
                    else:
                        cached_logits[exit_mask] = early_logits[exit_mask]

                    if num_exit == tokens.shape[0]:
                        early_exit_used = True
                        self._remove_attn_hook()
                        final_logits = exit_state['cached_logits'].clone() if exit_state else cached_logits
                        if exit_state:
                            final_logits[exit_state['continue_indices']] = cached_logits[exit_state['continue_indices']]

                        remaining = len(self.blocks) - i - 1
                        avg_sp = float(np.mean(list(sparsity_per_layer.values()))) if sparsity_per_layer else 0.0
                        info = {
                            'sparsity_per_layer': sparsity_per_layer,
                            'avg_sparsity': avg_sp,
                            'avg_keep_ratio': 1.0 - avg_sp,
                            'token_counts': token_counts,
                            'flops_ratio': self._estimate_flops(token_counts, blocks_executed),
                            'flops_saved_pct': (1.0 - self._estimate_flops(token_counts, blocks_executed)) * 100,
                            'early_exit': True,
                            'early_exit_used': True,
                            'blocks_executed': blocks_executed,
                            'blocks_skipped': remaining,
                            'device_mode': self.device_mode,
                            'num_early_exit_samples': num_exit,
                            'confidence_threshold': confidence_threshold,
                            'attn_entropy_signal': complexity_signal.detach() if self.use_attn_entropy else None,
                        }
                        return final_logits, info

                    # Partial exit
                    continue_mask = ~exit_mask
                    continue_indices = torch.nonzero(continue_mask, as_tuple=True)[0]

                    if exit_state is not None:
                        original_continue = exit_state['continue_indices'][continue_indices]
                        exit_state = {'cached_logits': cached_logits, 'continue_indices': original_continue, 'num_exited': B - len(original_continue)}
                    else:
                        exit_state = {'cached_logits': cached_logits, 'continue_indices': continue_indices, 'num_exited': num_exit}

                    tokens = tokens[continue_indices]
                    early_exit_used = True

        # Cleanup
        self._remove_attn_hook()

        # Full-depth classification
        tokens = self.norm(tokens)
        logits = self.head(tokens[:, 0])

        # Merge early-exited and full-depth results
        if exit_state is not None:
            merged = exit_state['cached_logits'].clone()
            merged[exit_state['continue_indices']] = logits
            logits = merged
            num_exited = exit_state['num_exited']
        else:
            num_exited = 0

        avg_sp = float(np.mean(list(sparsity_per_layer.values()))) if sparsity_per_layer else 0.0
        info = {
            'sparsity_per_layer': sparsity_per_layer,
            'avg_sparsity': avg_sp,
            'avg_keep_ratio': 1.0 - avg_sp,
            'token_counts': token_counts,
            'flops_ratio': self._estimate_flops(token_counts, blocks_executed),
            'flops_saved_pct': (1.0 - self._estimate_flops(token_counts, blocks_executed)) * 100,
            'early_exit': early_exit_used,
            'early_exit_used': early_exit_used,
            'blocks_executed': blocks_executed,
            'blocks_skipped': 0 if not early_exit_used else (len(self.blocks) - self.early_exit_layer - 1),
            'device_mode': self.device_mode,
            'num_early_exit_samples': num_exited,
            'confidence_threshold': profile.get('confidence_threshold', 0.90),
            'attn_entropy_signal': complexity_signal.detach() if self.use_attn_entropy else None,
        }
        return logits, info

    def _estimate_flops(self, token_counts: List[int], blocks_executed: int) -> float:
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

    def load_weights(self, checkpoint_path: str, strict: bool = False) -> None:
        """Load weights from fine-tuned SAP or RL4EViT checkpoint."""
        sd = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        if 'model_state_dict' in sd:
            sd = sd['model_state_dict']

        # Map MaskedBlock keys to timm Block keys
        mapped = {}
        for k, v in sd.items():
            if k.startswith('entropy_processor'):
                continue
            if k.startswith('early_exits.9.'):
                mapped[k.replace('early_exits.9.', 'early_exit_head.')] = v
            elif k.startswith('early_exits.'):
                continue
            elif k.startswith('sap_lookup'):
                continue
            else:
                mapped[k] = v

        missing, unexpected = self.load_state_dict(mapped, strict=strict)
        print(f"[SimpleSAP] Loaded weights from {checkpoint_path}")
        print(f"[SimpleSAP]   Missing: {len(missing)}, Unexpected: {len(unexpected)}")
        if missing:
            print(f"[SimpleSAP]   Missing: {missing[:5]}{'...' if len(missing) > 5 else ''}")
