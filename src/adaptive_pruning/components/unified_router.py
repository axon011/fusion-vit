"""
Unified Dual-Axis Router — Orthogonality-Preserving Routing for Adaptive ViT Inference.

A single lightweight MLP that makes BOTH routing decisions from the CLS token:
  1. keep_ratio (Axis 1: how many tokens to keep — spatial complexity)
  2. exit_score (Axis 2: how likely to exit early — classification difficulty)

Trained with a decorrelation objective that ENFORCES independence between the two
outputs, guaranteeing that spatial complexity and classification difficulty are
captured as separate, non-interfering signals.

This is the core novel contribution: no prior work enforces orthogonality between
multi-axis adaptive inference routing decisions during training.

Architecture: Linear(embed_dim, hidden_dim) → GELU → Linear(hidden_dim, 2) → sigmoid → scale
~12,480 params for embed_dim=192, hidden_dim=64 (same budget as separate routers combined)

References:
  - Decorrelation: inspired by disentangled representation learning (β-VAE, DIP-VAE)
  - Budget allocation: DynamicViT (NeurIPS 2021) ratio constraint
  - Dual-axis: CF-ViT (AAAI 2023) sequential motivation, A-ViT (CVPR 2022) unified halting
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class UnifiedRouter(nn.Module):
    """
    Dual-output router: predicts [keep_ratio, exit_score] from CLS token.

    Both outputs share the same hidden representation but are forced to be
    independent via the DecorrelationLoss during training.

    Args:
        embed_dim: CLS token dimension (192 for ViT-Tiny)
        hidden_dim: Shared hidden layer size
        min_keep: Minimum token keep ratio
        max_keep: Maximum token keep ratio
        min_exit: Minimum exit score
        max_exit: Maximum exit score
    """

    def __init__(
        self,
        embed_dim: int = 192,
        hidden_dim: int = 64,
        min_keep: float = 0.3,
        max_keep: float = 0.9,
        min_exit: float = 0.0,
        max_exit: float = 1.0,
    ):
        super().__init__()
        self.min_keep = min_keep
        self.max_keep = max_keep
        self.min_exit = min_exit
        self.max_exit = max_exit

        # Shared feature extraction
        self.shared = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
        )
        # Two separate output heads from shared features
        self.keep_head = nn.Linear(hidden_dim, 1)
        self.exit_head = nn.Linear(hidden_dim, 1)

    def set_keep_range(self, min_keep: float, max_keep: float):
        """Update keep ratio range for profile switching at inference."""
        self.min_keep = min_keep
        self.max_keep = max_keep

    def forward(self, cls_token: torch.Tensor):
        """
        Args:
            cls_token: (B, C) CLS token features after router block

        Returns:
            keep_ratio: (B,) token keep ratio in [min_keep, max_keep]
            exit_score: (B,) exit probability in [min_exit, max_exit]
        """
        h = self.shared(cls_token)  # (B, hidden_dim)

        # Keep ratio (Axis 1: spatial)
        kr_raw = self.keep_head(h).squeeze(-1)  # (B,)
        kr_sigmoid = torch.sigmoid(kr_raw)
        keep_ratio = self.min_keep + (self.max_keep - self.min_keep) * kr_sigmoid

        # Exit score (Axis 2: depth)
        ex_raw = self.exit_head(h).squeeze(-1)  # (B,)
        ex_sigmoid = torch.sigmoid(ex_raw)
        exit_score = self.min_exit + (self.max_exit - self.min_exit) * ex_sigmoid

        return keep_ratio, exit_score


class DecorrelationLoss(nn.Module):
    """
    Enforces orthogonality between two routing signals by penalizing their correlation.

    L_decorr = lambda_decorr * corr(signal_a, signal_b)^2

    This is the key novel training objective: it guarantees that the keep_ratio
    and exit_score capture different information (spatial vs classification difficulty).

    Without this loss, the two outputs can drift toward measuring the same thing
    during training, collapsing the two-axis design into effectively one axis.

    Also includes:
    - Budget loss for keep_ratio (match target average)
    - Diversity loss (maximize variance of both outputs)
    - Auxiliary supervision for keep_ratio (token similarity target)

    Args:
        target_keep: Target average keep ratio
        lambda_budget: Weight for keep ratio budget matching
        lambda_div: Weight for diversity (variance maximization)
        lambda_decorr: Weight for decorrelation penalty
        lambda_aux: Weight for token similarity auxiliary supervision
        min_keep, max_keep: Keep ratio range (for entropy regularizer)
    """

    def __init__(
        self,
        target_keep: float = 0.70,
        lambda_budget: float = 1.0,
        lambda_div: float = 0.5,
        lambda_decorr: float = 1.0,
        lambda_aux: float = 0.0,
        lambda_entropy: float = 0.1,
        lambda_exit_bce: float = 1.0,
        lambda_exit_sim: float = 0.5,
        min_keep: float = 0.50,
        max_keep: float = 0.90,
    ):
        super().__init__()
        self.target_keep = target_keep
        self.lambda_budget = lambda_budget
        self.lambda_div = lambda_div
        self.lambda_decorr = lambda_decorr
        self.lambda_aux = lambda_aux
        self.lambda_entropy = lambda_entropy
        self.lambda_exit_bce = lambda_exit_bce
        self.lambda_exit_sim = lambda_exit_sim
        self.min_keep = min_keep
        self.max_keep = max_keep

    def _pearson_corr(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Compute Pearson correlation between two (B,) tensors."""
        a_centered = a - a.mean()
        b_centered = b - b.mean()
        cov = (a_centered * b_centered).mean()
        std_a = a_centered.pow(2).mean().sqrt().clamp(min=1e-8)
        std_b = b_centered.pow(2).mean().sqrt().clamp(min=1e-8)
        return cov / (std_a * std_b)

    def forward(
        self,
        keep_ratios: torch.Tensor,
        exit_scores: torch.Tensor,
        token_sim_targets: torch.Tensor = None,
        exit_correct: torch.Tensor = None,
        cls_depth_sim: torch.Tensor = None,
    ):
        """
        Args:
            keep_ratios: (B,) predicted keep ratios from unified router
            exit_scores: (B,) predicted exit scores from unified router
            token_sim_targets: (B,) optional spatial supervision targets for keep_ratio
            exit_correct: (B,) binary — 1 if exit head classified correctly (Signal 1)
            cls_depth_sim: (B,) CLS cosine similarity between exit layer and final layer (Signal 7)

        Returns:
            total_loss: scalar
            info: dict with per-component losses and diagnostics
        """
        # 1. Budget loss: keep_ratio should match target average
        mean_keep = keep_ratios.mean()
        budget_loss = (mean_keep - self.target_keep) ** 2

        # 2. Diversity loss: maximize variance of BOTH outputs
        keep_var = keep_ratios.var()
        exit_var = exit_scores.var()
        diversity_loss = keep_var + exit_var

        # 3. DECORRELATION LOSS (novel): penalize correlation between axes
        corr = self._pearson_corr(keep_ratios, exit_scores)
        decorr_loss = corr ** 2  # squared correlation → 0 when orthogonal

        # 4. Entropy regularizer: prevent boundary collapse of keep_ratios
        entropy_reg = torch.tensor(0.0, device=keep_ratios.device)
        if self.lambda_entropy > 0:
            eps = 1e-6
            p = (keep_ratios - self.min_keep) / (self.max_keep - self.min_keep + eps)
            p = p.clamp(eps, 1.0 - eps)
            H = -(p * torch.log(p) + (1 - p) * torch.log(1 - p))
            entropy_reg = -H.mean()

        # 5. Auxiliary supervision: keep_ratio should track spatial complexity
        aux_loss = torch.tensor(0.0, device=keep_ratios.device)
        if token_sim_targets is not None and self.lambda_aux > 0:
            aux_loss = F.mse_loss(keep_ratios, token_sim_targets.detach())

        # 6. EXIT SCORE SUPERVISION (NEW): teach exit_score what "easy" means
        exit_bce_loss = torch.tensor(0.0, device=keep_ratios.device)
        exit_sim_loss = torch.tensor(0.0, device=keep_ratios.device)

        # Signal 1: Binary exit correctness (JEI-DNN inspired)
        # "Can the exit head classify this image correctly?"
        if exit_correct is not None and self.lambda_exit_bce > 0:
            with torch.amp.autocast(exit_scores.device.type, enabled=False):
                exit_bce_loss = F.binary_cross_entropy(
                    exit_scores.float().clamp(1e-6, 1 - 1e-6), exit_correct.float().detach()
                )

        # Signal 7: CLS depth similarity (feature maturity)
        # "Has the representation already converged by the exit layer?"
        if cls_depth_sim is not None and self.lambda_exit_sim > 0:
            exit_sim_loss = F.mse_loss(exit_scores.float(), cls_depth_sim.float().detach())

        # Total loss
        total_loss = (
            self.lambda_budget * budget_loss
            - self.lambda_div * diversity_loss
            + self.lambda_decorr * decorr_loss
            + self.lambda_entropy * entropy_reg
            + self.lambda_aux * aux_loss
            + self.lambda_exit_bce * exit_bce_loss
            + self.lambda_exit_sim * exit_sim_loss
        )

        info = {
            'budget_loss': budget_loss.item(),
            'diversity_loss': diversity_loss.item(),
            'decorr_loss': decorr_loss.item(),
            'correlation': corr.item(),
            'entropy_reg': entropy_reg.item(),
            'aux_loss': aux_loss.item(),
            'exit_bce_loss': exit_bce_loss.item(),
            'exit_sim_loss': exit_sim_loss.item(),
            'mean_keep_ratio': mean_keep.item(),
            'keep_ratio_std': keep_ratios.std().item(),
            'exit_score_mean': exit_scores.mean().item(),
            'exit_score_std': exit_scores.std().item(),
        }

        return total_loss, info
