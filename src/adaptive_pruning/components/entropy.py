"""
Enhanced Shannon Entropy Implementation for Input-Aware RL4EViT
"""
import torch
import torch.nn.functional as F
import numpy as np
import os
from typing import Dict, List, Tuple, Optional

class EnhancedShannonEntropy:
    """
    Enhanced Shannon entropy computation for RL4EViT input-awareness.
    
    Features:
    - Multi-layer entropy aggregation
    - Normalized entropy features
    - Token-level entropy computation
    - Curriculum learning support
    """
    
    def __init__(self, num_classes: int = 10, entropy_layers: List[int] = [3, 6, 9]):
        """
        Args:
            num_classes: Number of output classes for entropy bounds
            entropy_layers: Layer indices where entropy should be computed
        """
        self.num_classes = num_classes
        self.entropy_layers = set(entropy_layers)
        
        # Theoretical entropy bounds for normalization
        self.max_entropy = np.log(num_classes)  # Maximum possible entropy
        self.min_entropy = 0.0  # Minimum entropy (perfect confidence)
        
        print(f"[Entropy] Initialized with bounds: [{self.min_entropy:.3f}, {self.max_entropy:.3f}]")
    
    def compute_pixel_entropy(self, x: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
        """
        Compute image complexity using Edge Density (Sobel Gradient Magnitude).
        This replaces the simple pixel histogram entropy with a more semantically relevant measure
        for 'Input Awareness'. High edge density = High complexity.

        IMPROVED: Uses proper ITU-R BT.709 luma weights for better perceptual accuracy.
        IMPROVED: Temperature scaling to sharpen easy/hard distinction.

        Args:
            x: (B, C, H, W) raw image tensor
            temperature: Sharpness of easy/hard distinction (higher = sharper)
        Returns:
            entropy: (B,) normalized complexity [0, 1]
        """
        # 1. Convert to grayscale using proper luma weights (ITU-R BT.709)
        # This is perceptually more accurate than simple RGB average
        if x.dim() == 4 and x.shape[1] == 3:
            # Proper luma conversion: Y = 0.2126*R + 0.7152*G + 0.0722*B
            x_gray = 0.2126 * x[:, 0:1, :, :] + 0.7152 * x[:, 1:2, :, :] + 0.0722 * x[:, 2:3, :, :]
        elif x.dim() == 4:
             # Handle other channel counts by averaging
            x_gray = x.mean(dim=1, keepdim=True)
        else:
            # Fallback for unexpected shapes
            return torch.zeros(x.shape[0], device=x.device)
            
        # 2. Sobel Filters for Edge Detection
        device = x.device
        dtype = x.dtype
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=dtype, device=device).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=dtype, device=device).view(1, 1, 3, 3)

        # 3. Compute Gradients
        # Use simple padding to keep dimensions
        grad_x = F.conv2d(x_gray, sobel_x, padding=1)
        grad_y = F.conv2d(x_gray, sobel_y, padding=1)

        # 4. Gradient Magnitude
        magnitude = torch.sqrt(grad_x.pow(2) + grad_y.pow(2) + 1e-6)

        # 5. Compute Edge Density
        # Soft thresholding using sigmoid to make it differentiable and smooth
        # Assuming input x is roughly standardized (mean=0, std=1), gradients can be large.
        # We want to detect "significant" edges.
        
        # Sigmoid compresses large gradients to 1, small noise to 0
        edge_map = torch.sigmoid(magnitude - 1.0) # Shift by 1.0 to suppress noise
        
        # Mean edge density per image
        density = edge_map.mean(dim=[1, 2, 3]) # (B,)
        
        # 6. Normalize to [0, 1] effectively
        # Density is usually low (sparse edges), so we stretch it.
        # sqrt(density) is a good heuristic to spread the distribution.
        normalized_complexity = torch.sqrt(density + 1e-6)

        # 7. Apply temperature scaling to sharpen easy/hard distinction
        # Higher temperature = sharper transition around 0.5
        if temperature != 1.0:
            # Sigmoid-based sharpening: maps [0,1] -> [0,1] with steeper transition
            centered = (normalized_complexity - 0.5) * temperature
            normalized_complexity = torch.sigmoid(centered)

        # Clamp just in case
        normalized_complexity = torch.clamp(normalized_complexity, 0.0, 1.0)

        return normalized_complexity

    def compute_shannon_entropy(self, logits: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        """
        Compute Shannon entropy from logits with improved numerical stability.

        Args:
            logits: (B, num_classes) - raw model outputs
            normalize: Whether to normalize entropy to [0, 1] range

        Returns:
            entropy: (B,) - Shannon entropy per sample

        Formula:
            H = -Σ p_i * log(p_i) where p_i = softmax(logits_i)

        Improvements:
            - Better numerical stability with log-sum-exp trick
            - Optional normalization to [0, 1] range
            - Gradient-safe computation
        """
        # Compute probabilities with numerical stability
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)

        # Shannon entropy: H = -Σ p_i * log(p_i)
        entropy = -torch.sum(probs * log_probs, dim=-1)  # (B,)

        # Normalize to [0, 1] range if requested
        if normalize:
            entropy = entropy / self.max_entropy
            entropy = torch.clamp(entropy, 0.0, 1.0)

        return entropy

    def compute_prediction_confidence(self, logits: torch.Tensor,
                                      method: str = 'max_prob',
                                      temperature: float = 1.0) -> torch.Tensor:
        """
        Compute prediction confidence from logits - LIGHTWEIGHT.

        Overhead: Just softmax + max/sort = O(num_classes) per sample = ~10 ops

        Args:
            logits: (B, num_classes) - raw model outputs
            method: 'max_prob' or 'breaking_ties' (top2 difference, more robust)
            temperature: Temperature scaling for calibration

        Returns:
            confidence: (B,) - prediction confidence [0, 1]
        """
        # Apply temperature scaling
        scaled_logits = logits / temperature
        probs = F.softmax(scaled_logits, dim=-1)

        if method == 'max_prob':
            # Simple max probability
            confidence = probs.max(dim=-1)[0]
        elif method == 'breaking_ties':
            # Difference between top-2 probabilities (more robust)
            top2 = torch.topk(probs, k=2, dim=-1)[0]
            confidence = top2[:, 0] - top2[:, 1]  # Range [0, 1]
        else:
            confidence = probs.max(dim=-1)[0]

        return confidence

    def compute_prediction_complexity(self, logits: torch.Tensor,
                                      method: str = 'max_prob',
                                      temperature: float = 1.0) -> torch.Tensor:
        """
        Compute prediction-based complexity (1 - confidence).

        High complexity = low confidence = hard image.

        Args:
            logits: (B, num_classes) - raw model outputs
            method: 'max_prob' or 'breaking_ties'
            temperature: Temperature for calibration

        Returns:
            complexity: (B,) - prediction complexity [0, 1]
        """
        confidence = self.compute_prediction_confidence(logits, method, temperature)
        return 1.0 - confidence

    def compute_fusion_complexity(self,
                                  images: torch.Tensor,
                                  logits: torch.Tensor,
                                  alpha: float = 0.3,
                                  pixel_temperature: float = 1.5,
                                  pred_temperature: float = 1.0,
                                  pred_method: str = 'max_prob') -> torch.Tensor:
        """
        Fuse pixel entropy + prediction complexity for strongest input-awareness.

        This is the CORE THESIS CONTRIBUTION: combining visual + semantic signals.

        Overhead: pixel_entropy (~1.3M FLOPs) + softmax (~10 ops) = negligible

        Args:
            images: (B, C, H, W) raw images
            logits: (B, num_classes) model predictions (from early exit or final)
            alpha: Weight for pixel entropy (1-alpha for prediction)
                   Recommended: 0.3 (30% visual, 70% semantic)
            pixel_temperature: Temperature for pixel entropy
            pred_temperature: Temperature for prediction confidence
            pred_method: 'max_prob' or 'breaking_ties'

        Returns:
            complexity: (B,) fused complexity signal [0, 1]
        """
        # Visual complexity (pre-model)
        pixel_complexity = self.compute_pixel_entropy(images, pixel_temperature)

        # Semantic complexity (from model predictions)
        pred_complexity = self.compute_prediction_complexity(
            logits, pred_method, pred_temperature
        )

        # Weighted fusion
        fused = alpha * pixel_complexity + (1.0 - alpha) * pred_complexity

        return torch.clamp(fused, 0.0, 1.0)
    
    def compute_multi_layer_entropy(self, 
                                  features_list: List[torch.Tensor], 
                                  head: torch.nn.Module, 
                                  norm: torch.nn.Module) -> Dict[str, torch.Tensor]:
        """
        Compute entropy from multiple layers and aggregate for robustness.
        
        Args:
            features_list: List of (B, D) feature tensors from different layers
            head: Classification head for logit computation
            norm: Layer normalization module
            
        Returns:
            Dict containing:
                'entropy_mean': Average entropy across layers
                'entropy_std': Standard deviation of entropy
                'entropy_trend': Trend from early to late layers
                'layer_entropies': Individual layer entropies
        """
        layer_entropies = []
        
        for features in features_list:
            # Compute logits for this layer
            with torch.no_grad():
                normalized_features = norm(features)
                logits = head(normalized_features)
            
            # Compute entropy
            entropy = self.compute_shannon_entropy(logits, normalize=True)
            layer_entropies.append(entropy)
        
        # Stack for analysis: (num_layers, B)
        entropy_stack = torch.stack(layer_entropies, dim=0)
        
        # Aggregate statistics
        entropy_mean = entropy_stack.mean(dim=0)  # (B,)
        entropy_std = entropy_stack.std(dim=0)    # (B,)
        
        # Compute entropy trend (late - early)
        if len(layer_entropies) >= 2:
            entropy_trend = layer_entropies[-1] - layer_entropies[0]
        else:
            entropy_trend = torch.zeros_like(entropy_mean)
        
        return {
            'entropy_mean': entropy_mean,
            'entropy_std': entropy_std, 
            'entropy_trend': entropy_trend,
            'layer_entropies': layer_entropies
        }
    
    def compute_token_entropy_features(self,
                                     cls_features: torch.Tensor,
                                     all_features: torch.Tensor,
                                     head: torch.nn.Module,
                                     norm: torch.nn.Module,
                                     global_context: Optional[torch.Tensor] = None,
                                     scale_by_complexity: bool = True) -> torch.Tensor:
        """
        Compute enhanced entropy features for each token.

        IMPROVED: Added complexity-scaled token importance to naturally induce
        more aggressive pruning on easy images (lower importance scores).

        Args:
            cls_features: (B, D) - CLS token features
            all_features: (B, N, D) - All token features
            head: Classification head
            norm: Normalization layer
            global_context: (B,) - Optional pre-computed global complexity anchor
            scale_by_complexity: If True, scale token importance by image complexity

        Returns:
            entropy_features: (B, N, 4) - Multi-dimensional entropy features per token
                - Column 0: GLOBAL CONTEXT ANCHOR (Pixel Entropy)
                - Column 1: Complexity-scaled token importance (KEY FOR INPUT-AWARENESS)
                - Column 2: Current Layer Normalized entropy (0-1 range)
                - Column 3: Pruning pressure signal (1 - complexity) - encourages pruning easy images
        """
        B, N, D = all_features.shape

        # 1. Compute image-level Shannon entropy (Current Layer)
        with torch.no_grad():
            cls_normalized = norm(cls_features)
            cls_logits = head(cls_normalized)

        shannon_entropy = self.compute_shannon_entropy(cls_logits, normalize=False)  # (B,)
        normalized_entropy = shannon_entropy / self.max_entropy  # Normalize to [0, 1]

        # 2. Compute token importance via similarity to CLS
        cls_expanded = cls_features.unsqueeze(1).expand(-1, N, -1)  # (B, N, D)

        # Cosine similarity between each token and CLS
        token_norm = F.normalize(all_features, p=2, dim=-1)  # (B, N, D)
        cls_norm = F.normalize(cls_expanded, p=2, dim=-1)    # (B, N, D)

        similarity = torch.sum(token_norm * cls_norm, dim=-1)  # (B, N)
        token_importance = (1.0 + similarity) / 2.0  # Normalize to [0, 1]

        # 3. Handle Global Context Anchor
        if global_context is not None:
            anchor_feature = global_context
        else:
            anchor_feature = normalized_entropy

        # 4. IMPROVED: Scale token importance by image complexity
        # This makes tokens in easy images appear "less important" to the agent
        # Agent will naturally prune more tokens when importance scores are lower
        if scale_by_complexity and global_context is not None:
            # Complexity scale: easy images (low entropy) -> 0.5, hard images (high entropy) -> 1.0
            complexity_scale = 0.5 + 0.5 * global_context  # [0.5, 1.0]
            scaled_importance = token_importance * complexity_scale.unsqueeze(1)  # (B, N)
        else:
            scaled_importance = token_importance

        # 5. Pruning pressure signal: inverse of complexity
        # High for easy images (encourages aggressive pruning)
        # Low for hard images (encourages conservative pruning)
        pruning_pressure = 1.0 - anchor_feature  # (B,)

        # 6. Combine into multi-dimensional features
        entropy_features = torch.stack([
            anchor_feature.unsqueeze(1).expand(-1, N),       # GLOBAL ANCHOR (complexity)
            scaled_importance,                                # Complexity-SCALED importance
            normalized_entropy.unsqueeze(1).expand(-1, N),   # Current Layer Entropy
            pruning_pressure.unsqueeze(1).expand(-1, N)      # Pruning pressure signal
        ], dim=-1)  # (B, N, 4)

        return entropy_features
    
    def entropy_modulated_reward(self,
                                base_reward: torch.Tensor,
                                entropy: torch.Tensor,
                                sparsity: torch.Tensor,
                                alpha: float = 2.0,
                                gamma: float = 3.0,
                                sparsity_target: float = 0.50) -> torch.Tensor:
        """
        Apply entropy-based reward modulation for input-awareness.

        IMPROVED: Added explicit correlation reward that directly incentivizes
        the desired behavior (prune easy, preserve hard).
        IMPROVED: Added explicit sparsity target bonus to encourage aggressive pruning.

        Args:
            base_reward: (B,) - Base accuracy/efficiency reward
            entropy: (B,) - Normalized pixel entropy [0, 1] (complexity)
            sparsity: (B,) - Current sparsity level [0, 1]
            alpha: Alignment reward strength
            gamma: Correlation bonus strength
            sparsity_target: Target sparsity level (default 0.50 for 50% pruning)

        Returns:
            modulated_reward: (B,) - Entropy-modulated reward

        Logic:
            1. Alignment reward: rewards matching target sparsity based on entropy
            2. Correlation bonus: explicitly rewards high sparsity on easy images
               and low sparsity on hard images
            3. Sparsity target bonus: rewards achieving the global sparsity target
        """
        # 1. Target-based alignment reward (existing logic)
        # Goal: High Entropy (1.0) -> Target Sparsity 0.0 (Keep all)
        #       Low Entropy (0.0)  -> Target Sparsity 1.0 (Prune all)
        target_sparsity = 1.0 - entropy
        alignment_reward = 1.0 - torch.abs(sparsity - target_sparsity)

        # 2. Explicit correlation reward
        # This directly rewards the negative correlation we want:
        # - Easy images (low entropy) + high sparsity = positive reward
        # - Hard images (high entropy) + low sparsity = positive reward
        # Formula: (1 - entropy) * sparsity + entropy * (1 - sparsity)
        # Equivalent to: 1 - |entropy - (1 - sparsity)| = 1 - |entropy + sparsity - 1|
        correlation_bonus = (1.0 - entropy) * sparsity + entropy * (1.0 - sparsity)

        # 3. NEW: Explicit sparsity target bonus
        # Reward = +1.0 when sparsity = target, penalty when too conservative
        # This encourages aggressive pruning towards the target (e.g., 50%)
        sparsity_bonus = 1.0 - torch.abs(sparsity - sparsity_target) / max(sparsity_target, 0.01)
        sparsity_bonus = torch.clamp(sparsity_bonus, -1.0, 1.0) * 5.0  # Scale for impact

        # 4. Combine rewards
        modulated_reward = base_reward + alpha * alignment_reward + gamma * correlation_bonus + sparsity_bonus

        return modulated_reward

    def entropy_modulated_reward_wide_range(self,
                                            base_reward: torch.Tensor,
                                            entropy: torch.Tensor,
                                            sparsity: torch.Tensor,
                                            alpha: float = 20.0,
                                            gamma: float = 15.0,
                                            extremeness_weight: float = 3.0,
                                            sparsity_low: float = 0.10,
                                            sparsity_high: float = 0.70) -> torch.Tensor:
        """
        Wide-range entropy-based reward modulation for achieving 30-90% keep ratio.

        This is the KEY FUNCTION for the thesis goal of wide adaptation range.
        Instead of targeting a fixed sparsity, it maps entropy to a WIDE range:
          - Easy images (entropy=0) -> target sparsity=0.70 (keep=30%)
          - Hard images (entropy=1) -> target sparsity=0.10 (keep=90%)

        Args:
            base_reward: (B,) - Base accuracy/efficiency reward
            entropy: (B,) - Normalized pixel entropy [0, 1] (complexity)
            sparsity: (B,) - Current sparsity level [0, 1]
            alpha: Alignment reward strength (default 20.0, increased from 5.0)
            gamma: Correlation bonus strength (default 15.0, increased from 2.0)
            extremeness_weight: Bonus for bold decisions (30% or 90%)
            sparsity_low: Minimum sparsity target (for hard images)
            sparsity_high: Maximum sparsity target (for easy images)

        Returns:
            modulated_reward: (B,) - Wide-range entropy-modulated reward

        Logic:
            1. Per-image target: entropy [0,1] -> sparsity [sparsity_high, sparsity_low]
            2. Alignment reward: how close is actual to target?
            3. Correlation bonus: rewards input-dependent behavior
            4. Extremeness bonus: rewards bold decisions (NOT 50%)
        """
        # ================================================================
        # 1. PER-IMAGE TARGET BASED ON ENTROPY
        # ================================================================
        # Linear mapping: easy (entropy=0) -> high sparsity, hard (entropy=1) -> low sparsity
        # target_sparsity = sparsity_high - (sparsity_high - sparsity_low) * entropy
        target_sparsity = sparsity_high - (sparsity_high - sparsity_low) * entropy

        # ================================================================
        # 2. ALIGNMENT REWARD: how close is actual sparsity to per-image target?
        # ================================================================
        alignment = 1.0 - torch.abs(sparsity - target_sparsity)
        alignment_reward = alpha * alignment

        # ================================================================
        # 3. CORRELATION BONUS: rewards input-dependent behavior
        # ================================================================
        # Formula: (1 - entropy) * sparsity + entropy * (1 - sparsity)
        # This gives +1 when:
        #   - Easy images (low entropy) have high sparsity
        #   - Hard images (high entropy) have low sparsity
        correlation_bonus = (1.0 - entropy) * sparsity + entropy * (1.0 - sparsity)
        correlation_reward = gamma * correlation_bonus

        # ================================================================
        # 4. EXTREMENESS BONUS: reward bold decisions
        # ================================================================
        # We want the agent to make bold decisions, not stay at 50%
        # extremeness = max(sparsity, 1-sparsity), ranges from 0.5 to 1.0
        keep_ratio = 1.0 - sparsity
        extremeness = torch.max(keep_ratio, 1.0 - keep_ratio)  # [0.5, 1.0]
        # Scale from [0.5, 1.0] to [0, 1]
        range_bonus = extremeness_weight * (extremeness - 0.5) * 2.0

        # ================================================================
        # 5. SOFT BOUNDARY PENALTY
        # ================================================================
        # Penalize going outside the valid sparsity range
        boundary_penalty = torch.zeros_like(sparsity)
        too_conservative = sparsity < sparsity_low
        too_aggressive = sparsity > sparsity_high
        boundary_penalty = boundary_penalty + too_conservative.float() * (sparsity_low - sparsity) * 10.0
        boundary_penalty = boundary_penalty + too_aggressive.float() * (sparsity - sparsity_high) * 10.0

        # ================================================================
        # COMBINE ALL REWARDS
        # ================================================================
        modulated_reward = (
            base_reward +
            alignment_reward +
            correlation_reward +
            range_bonus -
            boundary_penalty
        )

        return modulated_reward

    def get_entropy_curriculum_weights(self, 
                                     entropy_values: torch.Tensor,
                                     phase: str = 'medium') -> torch.Tensor:
        """
        Generate curriculum learning weights based on entropy.
        
        Args:
            entropy_values: (B,) - Normalized entropy values [0, 1]
            phase: 'easy' | 'medium' | 'hard' | 'mixed'
            
        Returns:
            weights: (B,) - Sample weights for training
        """
        if phase == 'easy':
            # Focus on low entropy (easy) samples
            weights = 1.0 - entropy_values
        elif phase == 'hard':
            # Focus on high entropy (hard) samples  
            weights = entropy_values
        elif phase == 'medium':
            # Focus on medium entropy samples
            weights = 1.0 - torch.abs(entropy_values - 0.5) * 2.0
        else:  # mixed
            # Equal weights
            weights = torch.ones_like(entropy_values)
        
        # Normalize weights
        weights = weights / (weights.sum() + 1e-8) * len(weights)

        return weights

    def compute_histogram_entropy(self, images: torch.Tensor) -> torch.Tensor:
        """
        Compute pixel intensity histogram entropy for texture/randomness detection.

        Converts to grayscale, bins into 64-bin histogram, computes Shannon entropy,
        and normalizes to [0, 1]. Captures texture randomness that Sobel edge density misses.

        Args:
            images: (B, C, H, W) raw image tensor

        Returns:
            entropy: (B,) normalized histogram entropy [0, 1]
        """
        # Unnormalize from ImageNet normalization back to [0, 1]
        # Images arrive ImageNet-normalized (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
        # which maps pixel values to ~[-2.1, +2.7]. Clamping that to [0,1] crushes the
        # distribution into two spikes, producing meaningless histogram entropy.
        if images.dim() == 4 and images.shape[1] == 3:
            mean = torch.tensor([0.485, 0.456, 0.406], device=images.device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=images.device).view(1, 3, 1, 1)
            unnorm = images * std + mean  # back to [0, 1]
            gray = 0.2126 * unnorm[:, 0] + 0.7152 * unnorm[:, 1] + 0.0722 * unnorm[:, 2]
        elif images.dim() == 4:
            gray = images.mean(dim=1)
        else:
            return torch.zeros(images.shape[0], device=images.device)

        B = gray.shape[0]
        num_bins = 64
        max_entropy = np.log(num_bins)  # log(64) ≈ 4.16

        # Flatten spatial dims: (B, H*W)
        flat = gray.reshape(B, -1)

        # Clamp to [0, 1] for safe binning
        flat = torch.clamp(flat, 0.0, 1.0)

        # Hard histogram via bucketize (non-differentiable but fast)
        bin_edges = torch.linspace(0.0, 1.0, num_bins + 1, device=images.device)
        # Assign each pixel to a bin index
        bin_idx = torch.bucketize(flat, bin_edges[1:-1])  # (B, H*W), values in [0, num_bins-1]

        # Count per bin using scatter
        counts = torch.zeros(B, num_bins, device=images.device)
        counts.scatter_add_(1, bin_idx, torch.ones_like(flat))

        # Normalize to probabilities
        probs = counts / counts.sum(dim=1, keepdim=True).clamp(min=1e-8)

        # Shannon entropy: H = -Σ p_i * log(p_i)
        log_probs = torch.log(probs + 1e-10)
        entropy = -torch.sum(probs * log_probs, dim=1)  # (B,)

        # Normalize to [0, 1]
        entropy = entropy / max_entropy
        entropy = torch.clamp(entropy, 0.0, 1.0)

        return entropy

    def compute_composite_complexity(self, images: torch.Tensor, temperature: float = 1.5,
                                     w_edge: float = 0.40, w_hist: float = 0.35,
                                     w_fft: float = 0.25) -> torch.Tensor:
        """
        Composite complexity metric combining three orthogonal signals.

        Addresses the pixel entropy bottleneck where Sobel edge density alone has
        a narrow distribution on natural images (std≈0.047). By combining edge density,
        histogram entropy, and FFT high-frequency ratio, the composite metric captures
        different dimensions of image complexity for wider spread.

        Args:
            images: (B, C, H, W) raw image tensor
            temperature: Temperature for edge density computation
            w_edge: Weight for edge density signal (default 0.40)
            w_hist: Weight for histogram entropy signal (default 0.35)
            w_fft: Weight for FFT high-freq ratio signal (default 0.25)

        Returns:
            complexity: (B,) normalized composite complexity [0, 1]
        """
        # Signal 1: Edge density (existing Sobel method)
        edge_density = self.compute_pixel_entropy(images, temperature)

        # Signal 2: Histogram entropy (new)
        hist_entropy = self.compute_histogram_entropy(images)

        # Signal 3: FFT high-frequency ratio (reuse logic from compute_multiscale_complexity)
        if images.dim() == 4 and images.shape[1] == 3:
            gray = 0.299 * images[:, 0] + 0.587 * images[:, 1] + 0.114 * images[:, 2]
        elif images.dim() == 4:
            gray = images.mean(dim=1)
        else:
            # Fallback: just use edge + histogram
            complexity = (w_edge * edge_density + w_hist * hist_entropy) / (w_edge + w_hist)
            return torch.clamp(complexity, 0.0, 1.0)

        fft = torch.fft.fft2(gray)
        magnitude = torch.abs(fft)

        H, W = magnitude.shape[-2:]
        center_mask = torch.zeros_like(magnitude)
        center_mask[:, H // 4:3 * H // 4, W // 4:3 * W // 4] = 1.0

        low_energy = (magnitude * center_mask).sum(dim=[1, 2])
        total_energy = magnitude.sum(dim=[1, 2])

        fft_ratio = 1.0 - (low_energy / (total_energy + 1e-8))
        fft_ratio = torch.clamp(fft_ratio, 0.0, 1.0)

        # Weighted combination
        complexity = w_edge * edge_density + w_hist * hist_entropy + w_fft * fft_ratio

        # Normalize to [0, 1]
        complexity = torch.clamp(complexity, 0.0, 1.0)

        return complexity

    def compute_multiscale_complexity(self, images: torch.Tensor, temperature: float = 1.5) -> torch.Tensor:
        """
        Combine pixel entropy + spectral (FFT) complexity for enhanced input-awareness.

        This provides a more robust complexity signal by combining:
        1. Spatial complexity (edge density via Sobel)
        2. Spectral complexity (high-frequency energy via FFT)

        Args:
            images: (B, C, H, W) raw image tensor
            temperature: Sharpness of easy/hard distinction

        Returns:
            complexity: (B,) normalized multi-scale complexity [0, 1]
        """
        # Signal 1: Spatial complexity (existing method)
        pixel_ent = self.compute_pixel_entropy(images, temperature)

        # Signal 2: Spectral complexity via FFT
        # Convert to grayscale using ITU-R BT.709 weights
        if images.dim() == 4 and images.shape[1] == 3:
            gray = 0.299 * images[:, 0] + 0.587 * images[:, 1] + 0.114 * images[:, 2]
        elif images.dim() == 4:
            gray = images.mean(dim=1)
        else:
            return pixel_ent  # Fallback to spatial only

        # Compute 2D FFT
        fft = torch.fft.fft2(gray)
        magnitude = torch.abs(fft)

        # High-frequency energy ratio
        # Center = low frequency, edges = high frequency
        H, W = magnitude.shape[-2:]
        center_mask = torch.zeros_like(magnitude)
        center_mask[:, H//4:3*H//4, W//4:3*W//4] = 1.0

        low_energy = (magnitude * center_mask).sum(dim=[1, 2])
        total_energy = magnitude.sum(dim=[1, 2])

        # Spectral complexity = ratio of high-frequency energy
        # High value = more high-frequency content = more complex
        spectral = 1.0 - (low_energy / (total_energy + 1e-8))
        spectral = torch.clamp(spectral, 0, 1)

        # Fusion: 70% spatial, 30% spectral (spatial is more reliable)
        complexity = 0.7 * pixel_ent + 0.3 * spectral

        return complexity


def compute_ece(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 15) -> float:
    """
    Compute Expected Calibration Error (ECE).

    ECE measures how well the predicted probabilities match actual accuracy.
    Lower ECE = better calibrated model.

    Args:
        probs: (N, C) predicted probabilities after softmax
        labels: (N,) ground truth labels
        n_bins: Number of confidence bins (default 15)

    Returns:
        ece: Expected Calibration Error [0, 1]
    """
    confidences, predictions = probs.max(dim=1)
    accuracies = predictions.eq(labels)

    ece = torch.zeros(1, device=probs.device)

    bin_boundaries = torch.linspace(0, 1, n_bins + 1, device=probs.device)

    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        prop_in_bin = in_bin.float().mean()

        if prop_in_bin > 0:
            avg_confidence = confidences[in_bin].mean()
            avg_accuracy = accuracies[in_bin].float().mean()
            ece += torch.abs(avg_accuracy - avg_confidence) * prop_in_bin

    return ece.item()


def calibrate_temperature(logits: torch.Tensor,
                         labels: torch.Tensor,
                         method: str = 'grid_search',
                         target_ece: float = 0.10,
                         verbose: bool = True) -> Dict:
    """
    Find optimal temperature for softmax calibration.

    Temperature scaling is a simple post-hoc calibration method that divides
    logits by a scalar T before softmax. T > 1 softens predictions (less confident),
    T < 1 sharpens them (more confident).

    Args:
        logits: (N, C) raw model outputs (before softmax)
        labels: (N,) ground truth labels
        method: 'grid_search' or 'nll_minimize'
        target_ece: Target ECE threshold (default 0.10)
        verbose: Print progress

    Returns:
        Dict containing:
            - optimal_temperature: Best temperature found
            - ece_before: ECE with T=1.0
            - ece_after: ECE with optimal T
            - calibration_improved: Whether ECE improved
            - meets_target: Whether ECE < target_ece
    """
    # Compute baseline ECE (T=1.0)
    probs_base = F.softmax(logits, dim=-1)
    ece_before = compute_ece(probs_base, labels)

    if verbose:
        print(f"[Calibration] Baseline ECE (T=1.0): {ece_before:.4f}")

    if method == 'grid_search':
        # Grid search over temperature values
        temperatures = np.concatenate([
            np.arange(0.1, 1.0, 0.1),
            np.arange(1.0, 3.0, 0.1),
            np.arange(3.0, 10.0, 0.5)
        ])

        best_temp = 1.0
        best_ece = ece_before

        for temp in temperatures:
            probs = F.softmax(logits / temp, dim=-1)
            ece = compute_ece(probs, labels)

            if ece < best_ece:
                best_ece = ece
                best_temp = temp

        optimal_temp = best_temp
        ece_after = best_ece

    elif method == 'nll_minimize':
        # Minimize negative log-likelihood to find optimal temperature
        from scipy.optimize import minimize_scalar

        def nll_loss(temp):
            if temp <= 0:
                return float('inf')
            scaled_logits = logits / temp
            log_probs = F.log_softmax(scaled_logits, dim=-1)
            nll = F.nll_loss(log_probs, labels).item()
            return nll

        result = minimize_scalar(nll_loss, bounds=(0.1, 10.0), method='bounded')
        optimal_temp = result.x

        probs_opt = F.softmax(logits / optimal_temp, dim=-1)
        ece_after = compute_ece(probs_opt, labels)
    else:
        raise ValueError(f"Unknown method: {method}")

    if verbose:
        print(f"[Calibration] Optimal temperature: {optimal_temp:.3f}")
        print(f"[Calibration] ECE after calibration: {ece_after:.4f}")
        print(f"[Calibration] ECE improvement: {ece_before - ece_after:.4f}")
        if ece_after < target_ece:
            print(f"[Calibration] PASS: Meets target ECE < {target_ece}")
        else:
            print(f"[Calibration] FAIL: Does not meet target ECE < {target_ece}")

    return {
        'optimal_temperature': optimal_temp,
        'ece_before': ece_before,
        'ece_after': ece_after,
        'calibration_improved': ece_after < ece_before,
        'meets_target': ece_after < target_ece
    }


def calibrate_temperature_on_dataset(model: torch.nn.Module,
                                     dataloader: torch.utils.data.DataLoader,
                                     device: torch.device,
                                     method: str = 'grid_search',
                                     target_ece: float = 0.10,
                                     max_samples: int = 2000) -> Dict:
    """
    Calibrate temperature using a validation dataset.

    This is a convenience function that collects logits from a model
    and then calls calibrate_temperature().

    Args:
        model: Trained model (must output logits)
        dataloader: Validation dataloader
        device: Device to run inference on
        method: 'grid_search' or 'nll_minimize'
        target_ece: Target ECE threshold
        max_samples: Maximum samples to use for calibration

    Returns:
        Same as calibrate_temperature()
    """
    model.eval()
    all_logits = []
    all_labels = []
    n_samples = 0

    print(f"[Calibration] Collecting logits from validation set...")

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            # Get model outputs
            outputs = model(images)

            # Handle different output formats
            if isinstance(outputs, dict):
                logits = outputs.get('logits', outputs.get('output'))
            elif isinstance(outputs, tuple):
                logits = outputs[0]
            else:
                logits = outputs

            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())

            n_samples += len(labels)
            if n_samples >= max_samples:
                break

    all_logits = torch.cat(all_logits, dim=0)[:max_samples]
    all_labels = torch.cat(all_labels, dim=0)[:max_samples]

    print(f"[Calibration] Collected {len(all_labels)} samples")

    return calibrate_temperature(all_logits, all_labels, method, target_ece)


class EntropyCache:
    """
    Pre-computed entropy cache for eliminating per-forward Sobel computation.

    Computes entropy for an entire dataset once and saves as a .pt file.
    During inference, the cached entropy tensor is indexed by sample position,
    eliminating the ~1.7ms Sobel computation per forward pass.

    Usage:
        # Pre-compute and save
        cache = EntropyCache.precompute(dataloader, entropy_processor, method='pixel')
        cache.save('data/imagenette_entropy_cache.pt')

        # Load and use during inference
        cache = EntropyCache.load('data/imagenette_entropy_cache.pt')
        entropy = cache[batch_indices]  # (B,)
    """

    def __init__(self, entropy_values: torch.Tensor, method: str = 'pixel',
                 temperature: float = 1.0, dataset_name: str = ''):
        self.entropy_values = entropy_values  # (N,) for N dataset samples
        self.method = method
        self.temperature = temperature
        self.dataset_name = dataset_name

    def __len__(self):
        return len(self.entropy_values)

    def __getitem__(self, idx):
        return self.entropy_values[idx]

    def save(self, path: str):
        """Save cache to disk."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        torch.save({
            'entropy_values': self.entropy_values,
            'method': self.method,
            'temperature': self.temperature,
            'dataset_name': self.dataset_name,
            'num_samples': len(self.entropy_values),
        }, path)
        print(f"[EntropyCache] Saved {len(self)} entries to {path}")

    @classmethod
    def load(cls, path: str) -> 'EntropyCache':
        """Load cache from disk."""
        data = torch.load(path, map_location='cpu', weights_only=True)
        cache = cls(
            entropy_values=data['entropy_values'],
            method=data.get('method', 'pixel'),
            temperature=data.get('temperature', 1.0),
            dataset_name=data.get('dataset_name', ''),
        )
        print(f"[EntropyCache] Loaded {len(cache)} entries from {path} "
              f"(method={cache.method}, temp={cache.temperature})")
        return cache

    @classmethod
    def precompute(cls, dataloader, entropy_processor: 'EnhancedShannonEntropy',
                   method: str = 'pixel', temperature: float = 1.0,
                   device: str = 'cpu', dataset_name: str = '') -> 'EntropyCache':
        """
        Pre-compute entropy for all samples in a dataloader.

        Args:
            dataloader: PyTorch DataLoader (should NOT shuffle for consistent indexing)
            entropy_processor: EnhancedShannonEntropy instance
            method: 'pixel', 'composite', or 'multiscale'
            temperature: Temperature for entropy computation
            device: Device for computation
            dataset_name: Name for metadata

        Returns:
            EntropyCache with pre-computed values
        """
        all_entropies = []

        print(f"[EntropyCache] Pre-computing {method} entropy (temp={temperature})...")
        for batch_idx, (images, _) in enumerate(dataloader):
            images = images.to(device)
            with torch.no_grad():
                if method == 'composite':
                    entropy = entropy_processor.compute_composite_complexity(images, temperature=temperature)
                elif method == 'multiscale':
                    entropy = entropy_processor.compute_multiscale_complexity(images, temperature=temperature)
                else:
                    entropy = entropy_processor.compute_pixel_entropy(images, temperature=temperature)
            all_entropies.append(entropy.cpu())

            if (batch_idx + 1) % 50 == 0:
                print(f"  Processed {(batch_idx + 1) * images.shape[0]} samples...")

        entropy_values = torch.cat(all_entropies, dim=0)
        print(f"[EntropyCache] Done: {len(entropy_values)} samples, "
              f"range=[{entropy_values.min():.4f}, {entropy_values.max():.4f}], "
              f"mean={entropy_values.mean():.4f}")

        return cls(entropy_values, method, temperature, dataset_name)


def report_input_awareness(entropy, sparsity=None, keep_ratio=None):
    """
    Report input-awareness correlation with consistent terminology.

    This helper function provides a standardized way to report the correlation
    between image complexity (entropy) and pruning behavior.

    IMPORTANT TERMINOLOGY:
    - entropy vs keep_ratio: POSITIVE correlation is good (complex images keep more tokens)
    - entropy vs sparsity: NEGATIVE correlation is good (complex images have lower sparsity)

    Args:
        entropy: array-like of normalized entropy values [0, 1]
        sparsity: array-like of sparsity values [0, 1] (optional)
        keep_ratio: array-like of keep ratio values [0, 1] (optional)
    """
    if keep_ratio is not None:
        r = np.corrcoef(entropy, keep_ratio)[0, 1]
        print(f"Input-Awareness: r(entropy, keep_ratio) = {r:+.4f}")
        print(f"  (Equivalent to r(entropy, sparsity) = {-r:+.4f})")
        if r > 0.5:
            print(f"  Interpretation: Strong input-awareness ✓")
        elif r > 0.3:
            print(f"  Interpretation: Moderate input-awareness")
        else:
            print(f"  Interpretation: Weak input-awareness ✗")
    elif sparsity is not None:
        r = np.corrcoef(entropy, sparsity)[0, 1]
        print(f"Input-Awareness: r(entropy, sparsity) = {r:+.4f}")
        print(f"  (Equivalent to r(entropy, keep_ratio) = {-r:+.4f})")
        if r < -0.5:
            print(f"  Interpretation: Strong input-awareness ✓")
        elif r < -0.3:
            print(f"  Interpretation: Moderate input-awareness")
        else:
            print(f"  Interpretation: Weak input-awareness ✗")
    else:
        print("Error: Must provide either sparsity or keep_ratio")
