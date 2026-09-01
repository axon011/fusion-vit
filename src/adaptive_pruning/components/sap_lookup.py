"""
Static Adaptive Pruning (SAP) Lookup Table

Provides O(1) mapping from image complexity (pixel entropy) to optimal
keep_ratio, replacing the expensive MAPPO agent at inference time.

Storage cost: K x 4 bytes = 40 bytes for K=10 buckets.
"""
import json
import torch
import numpy as np
from typing import Dict, List, Optional, Tuple


class SAPLookup:
    """
    Lookup table mapping pixel entropy buckets to token keep ratios.

    The table is generated offline from a trained RL4EViT model by:
    1. Computing pixel entropy for each training image
    2. Running the RL agent to get optimal keep_ratio
    3. Averaging keep_ratios within K uniform entropy buckets

    At inference time, a single array index replaces the entire MAPPO forward pass.
    """

    def __init__(self, num_buckets: int = 10, min_keep: float = 0.3, max_keep: float = 0.9):
        """
        Args:
            num_buckets: Number of uniform entropy buckets (K)
            min_keep: Minimum allowed keep ratio (safety floor)
            max_keep: Maximum allowed keep ratio (safety ceiling)
        """
        self.num_buckets = num_buckets
        self.min_keep = min_keep
        self.max_keep = max_keep

        # Uniform bucket boundaries in [0, 1]
        self.entropy_bounds = np.linspace(0.0, 1.0, num_buckets + 1).tolist()

        # Default: linear interpolation from aggressive to conservative
        self.keep_ratios = np.linspace(min_keep, max_keep, num_buckets).tolist()

        # Optional per-layer configs
        self.layer_configs: Dict[str, List[float]] = {}

        # Metadata from generation
        self.metadata: Dict = {}

        # Enhanced: quantile-based bucketing
        self.use_quantile_buckets: bool = False
        self.quantile_boundaries: Optional[List[float]] = None

    def get_bucket(self, entropy: torch.Tensor) -> torch.Tensor:
        """
        Map entropy values to bucket indices.

        Args:
            entropy: (B,) pixel entropy values in [0, 1]

        Returns:
            bucket_idx: (B,) integer bucket indices in [0, K-1]
        """
        # Use quantile-based bucketing if available (better coverage)
        if self.use_quantile_buckets and self.quantile_boundaries is not None:
            # boundaries has K+1 values: [b0, b1, ..., bK]
            # bucket i covers [b_i, b_{i+1})
            # Use all boundaries except the last for searchsorted
            bounds = torch.tensor(self.quantile_boundaries[1:], device=entropy.device, dtype=entropy.dtype)
            # searchsorted gives the index of first bound > entropy
            # This directly gives the bucket index (0 to K-1)
            bucket_idx = torch.searchsorted(bounds.contiguous(), entropy.contiguous())
            bucket_idx = torch.clamp(bucket_idx, 0, self.num_buckets - 1)
            return bucket_idx

        # Default: uniform bucketing
        entropy = torch.clamp(entropy, 0.0, 1.0 - 1e-6)
        bucket_idx = (entropy * self.num_buckets).long()
        bucket_idx = torch.clamp(bucket_idx, 0, self.num_buckets - 1)
        return bucket_idx

    def get_ratio(self, entropy: torch.Tensor, layer: Optional[int] = None) -> torch.Tensor:
        """
        Look up keep ratio for given entropy values. O(1) per sample.

        Args:
            entropy: (B,) pixel entropy values in [0, 1]
            layer: Optional layer index for layer-specific ratios

        Returns:
            keep_ratio: (B,) keep ratios in [min_keep, max_keep]
        """
        bucket_idx = self.get_bucket(entropy)

        # Select appropriate ratio table
        if layer is not None and str(layer) in self.layer_configs:
            ratios = self.layer_configs[str(layer)]
        else:
            ratios = self.keep_ratios

        ratio_tensor = torch.tensor(ratios, device=entropy.device, dtype=entropy.dtype)
        keep_ratio = ratio_tensor[bucket_idx]

        return keep_ratio

    def set_from_data(self, entropies: np.ndarray, keep_ratios: np.ndarray,
                      layer: Optional[int] = None) -> Dict[str, int]:
        """
        Populate lookup table from collected entropy-ratio pairs.

        Args:
            entropies: (N,) pixel entropy values
            keep_ratios: (N,) corresponding keep ratios from RL agent
            layer: If provided, sets layer-specific config

        Returns:
            stats: Dict with bucket counts and coverage info
        """
        bucket_ratios = [[] for _ in range(self.num_buckets)]

        for e, r in zip(entropies, keep_ratios):
            idx = min(int(e * self.num_buckets), self.num_buckets - 1)
            idx = max(idx, 0)
            bucket_ratios[idx].append(r)

        # Compute mean per bucket with fallback
        computed_ratios = []
        counts = []
        for i, bucket in enumerate(bucket_ratios):
            counts.append(len(bucket))
            if len(bucket) > 0:
                computed_ratios.append(float(np.mean(bucket)))
            else:
                # Interpolate from neighbors or use default
                computed_ratios.append(self.keep_ratios[i])

        # Fill empty buckets by linear interpolation
        computed_ratios = self._interpolate_empty(computed_ratios, counts)

        # Clamp to safety bounds
        computed_ratios = [max(self.min_keep, min(self.max_keep, r)) for r in computed_ratios]

        if layer is not None:
            self.layer_configs[str(layer)] = computed_ratios
        else:
            self.keep_ratios = computed_ratios

        return {
            'bucket_counts': counts,
            'total_samples': int(len(entropies)),
            'empty_buckets': sum(1 for c in counts if c == 0),
            'min_bucket_size': min(counts),
            'max_bucket_size': max(counts),
        }

    def _interpolate_empty(self, ratios: List[float], counts: List[int]) -> List[float]:
        """Fill empty buckets by linear interpolation from neighbors."""
        result = ratios.copy()

        for i in range(len(result)):
            if counts[i] == 0:
                # Find nearest non-empty neighbors
                left_val, right_val = None, None
                for j in range(i - 1, -1, -1):
                    if counts[j] > 0:
                        left_val = result[j]
                        break
                for j in range(i + 1, len(result)):
                    if counts[j] > 0:
                        right_val = result[j]
                        break

                if left_val is not None and right_val is not None:
                    result[i] = (left_val + right_val) / 2
                elif left_val is not None:
                    result[i] = left_val
                elif right_val is not None:
                    result[i] = right_val
                # else: keep default

        return result

    def save(self, path: str) -> None:
        """Save lookup table to JSON."""
        data = {
            'method': 'sap_enhanced' if self.use_quantile_buckets else 'sap',
            'num_buckets': self.num_buckets,
            'entropy_bounds': self.entropy_bounds,
            'keep_ratios': self.keep_ratios,
            'layer_configs': self.layer_configs,
            'min_keep': self.min_keep,
            'max_keep': self.max_keep,
            'metadata': self.metadata,
            'use_quantile_buckets': self.use_quantile_buckets,
            'quantile_boundaries': self.quantile_boundaries,
        }
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: str) -> 'SAPLookup':
        """Load lookup table from JSON."""
        with open(path, 'r') as f:
            data = json.load(f)

        lookup = cls(
            num_buckets=data['num_buckets'],
            min_keep=data.get('min_keep', 0.3),
            max_keep=data.get('max_keep', 0.9),
        )
        lookup.entropy_bounds = data['entropy_bounds']
        lookup.keep_ratios = data['keep_ratios']
        lookup.layer_configs = data.get('layer_configs', {})
        lookup.metadata = data.get('metadata', {})

        # Enhanced: load quantile bucketing if available
        lookup.use_quantile_buckets = data.get('use_quantile_buckets', False)
        lookup.quantile_boundaries = data.get('quantile_boundaries', None)

        return lookup

    def summary(self) -> str:
        """Human-readable summary of the lookup table."""
        lines = [
            f"SAP Lookup Table (K={self.num_buckets})",
            f"  Keep ratio range: [{min(self.keep_ratios):.3f}, {max(self.keep_ratios):.3f}]",
            f"  Mean keep ratio:  {np.mean(self.keep_ratios):.3f}",
            f"  Mean sparsity:    {1 - np.mean(self.keep_ratios):.3f}",
            f"  Layer configs:    {len(self.layer_configs)} layers",
        ]

        lines.append("  Bucket map:")
        for i, ratio in enumerate(self.keep_ratios):
            lo = self.entropy_bounds[i]
            hi = self.entropy_bounds[i + 1]
            sparsity = 1.0 - ratio
            lines.append(f"    [{lo:.1f}, {hi:.1f}) -> keep={ratio:.3f}  prune={sparsity:.3f}")

        if self.metadata:
            lines.append(f"  Source: {self.metadata.get('source_checkpoint', 'unknown')}")
            lines.append(f"  Samples: {self.metadata.get('num_samples', 'unknown')}")

        return '\n'.join(lines)
