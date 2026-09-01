import torch
import torch.nn as nn

class ViTFlopsCounter:
    """
    Estimates FLOPs for a Vision Transformer with dynamic token numbers.
    """
    def __init__(self, model_name='vit_tiny_patch16_224', input_size=224):
        # Base config for ViT-Tiny
        if 'tiny' in model_name:
            self.embed_dim = 192
            self.num_heads = 3
            self.mlp_ratio = 4.0
            self.depth = 12
            self.patch_size = 16
        elif 'small' in model_name:
            self.embed_dim = 384
            self.num_heads = 6
            self.mlp_ratio = 4.0
            self.depth = 12
            self.patch_size = 16
        elif 'base' in model_name:
            self.embed_dim = 768
            self.num_heads = 12
            self.mlp_ratio = 4.0
            self.depth = 12
            self.patch_size = 16
        elif 'large' in model_name:
            self.embed_dim = 1024
            self.num_heads = 16
            self.mlp_ratio = 4.0
            self.depth = 24
            self.patch_size = 16
        else:
            # Default to Tiny
            self.embed_dim = 192
            self.num_heads = 3
            self.mlp_ratio = 4.0
            self.depth = 12
            self.patch_size = 16
            
        self.num_patches = (input_size // self.patch_size) ** 2
        # +1 for CLS token
        self.initial_tokens = self.num_patches + 1
        
        # Calculate single block FLOPs for ONE token
        # This is a simplification. 
        # Attention: 4*C^2 (qkv+proj) + 2*C (attn) * N (this part depends on N)
        # We'll use a standard approximation:
        # FLOPs = 12 * N * C^2 + 2 * N^2 * C (Attention + MLP)
        
        self.base_flops = self._calculate_total_flops([self.initial_tokens] * self.depth)
        
    def _calculate_block_flops(self, num_tokens):
        # MSA
        # QKV: 3 * N * C * C
        # Attn: N * N * C (roughly, ignoring heads division for simplicity of ratio) -> actually N^2 * C
        # Proj: N * C * C
        # Total MSA: 4 * N * C^2 + 2 * N^2 * C
        
        # MLP
        # Fc1: N * C * (4C)
        # Fc2: N * (4C) * C
        # Total MLP: 8 * N * C^2
        
        # Total Block: 12 * N * C^2 + 2 * N^2 * C
        
        msa_flops = 4 * num_tokens * (self.embed_dim ** 2) + 2 * (num_tokens ** 2) * self.embed_dim
        mlp_flops = 8 * num_tokens * (self.embed_dim ** 2)
        
        return msa_flops + mlp_flops

    def _calculate_total_flops(self, token_counts_per_block):
        total = 0
        for n in token_counts_per_block:
            total += self._calculate_block_flops(n)
        return total

    def estimate_savings(self, kept_token_counts):
        """
        Args:
            kept_token_counts: List of integers, number of tokens kept at each block.
                               If len < depth, assumes last count persists.
        Returns:
            ratio: float (0.0 to 1.0), fraction of FLOPs used compared to baseline.
        """
        # Expand counts to full depth
        full_counts = []
        current_count = self.initial_tokens
        
        # Map sparse counts (e.g. from layers 3, 6, 9) to full layers
        # Assumes counts provided are the counts *after* the pruning layer
        # Example: if pruning at 3, 6, 9. 
        # Layers 0-2: initial
        # Layers 3-5: kept_token_counts[0]
        # Layers 6-8: kept_token_counts[1]
        # Layers 9-11: kept_token_counts[2]
        
        # However, RL4EViT usually provides the list of masks or decisions.
        # Let's assume input is a mapping or we reconstruct it.
        # Simpler interface: passing the specific count active at each layer.
        
        if len(kept_token_counts) != self.depth:
            # Handle standard case: [count_after_prune1, count_after_prune2, ...]
            # We need to know WHICH layers they correspond to.
            # For now, let's assume the user passes the full list of 12 counts
            # OR we assume the standard [3, 6, 9] pruning schedule.
            
            # Default schedule assumption
            prune_schedule = [2, 5, 8] # 0-indexed indices of layers that prune
            
            # Reconstruct
            expanded = []
            current_idx = 0
            current_n = self.initial_tokens
            
            for layer_idx in range(self.depth):
                # If this layer was a pruning layer, update current_n
                # But wait, kept_token_counts usually comes from the trajectory
                pass 
                
            # Let's stick to the simplest interface: User provides list of N for all 12 blocks
            raise ValueError("Please provide token counts for all layers to be precise.")
        
        actual_flops = self._calculate_total_flops(kept_token_counts)
        return actual_flops / self.base_flops
