"""
Token Pruning Router — Learned MLP that predicts per-image keep_ratio from CLS token.

Part of MoDTP-ViT (Phase 6b): Axis 1 of the mixture-of-depths framework.
The router reads the CLS token after block 2 and outputs a keep_ratio in [min_keep, max_keep].

Architecture: Linear(embed_dim, hidden_dim) → GELU → Linear(hidden_dim, 1) → sigmoid → scale
~12,353 params for embed_dim=192, hidden_dim=64
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TokenPruningRouter(nn.Module):
    """
    Learned router that predicts per-image token keep ratio from CLS token.

    Args:
        embed_dim: Dimension of CLS token embedding (192 for ViT-Tiny)
        hidden_dim: Hidden layer size (64 default)
        min_keep: Minimum keep ratio output
        max_keep: Maximum keep ratio output
    """

    def __init__(
        self,
        embed_dim: int = 192,
        hidden_dim: int = 64,
        min_keep: float = 0.3,
        max_keep: float = 0.9,
    ):
        super().__init__()
        self.min_keep = min_keep
        self.max_keep = max_keep

        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def set_keep_range(self, min_keep: float, max_keep: float):
        """Update keep ratio range for profile switching at inference."""
        self.min_keep = min_keep
        self.max_keep = max_keep

    def forward(self, cls_token: torch.Tensor) -> torch.Tensor:
        """
        Args:
            cls_token: (B, C) CLS token features after router block

        Returns:
            keep_ratios: (B,) predicted keep ratio per image in [min_keep, max_keep]
        """
        raw = self.mlp(cls_token).squeeze(-1)  # (B,)
        sigmoid = torch.sigmoid(raw)  # (B,) in [0, 1]
        keep_ratios = self.min_keep + (self.max_keep - self.min_keep) * sigmoid
        return keep_ratios


class BudgetDiversityLoss(nn.Module):
    """
    Loss that encourages the router to:
    1. Match a target average keep ratio (budget loss)
    2. Produce diverse per-image keep ratios (diversity loss)
    3. Avoid boundary collapse via entropy regularizer

    L_total = lambda_budget * MSE(mean(keep_ratios), target)
            - lambda_div * Var(keep_ratios)
            + lambda_entropy * (-H(p))   [penalizes keep_ratios at boundaries]
            + lambda_aux * MSE(keep_ratios, token_sim_targets)  [Phase 6d: aux supervision]

    Args:
        target_ratio: Target average keep ratio (e.g. 0.70)
        lambda_budget: Weight for budget matching loss
        lambda_div: Weight for diversity (variance maximization) loss
        lambda_entropy: Weight for entropy regularizer (pushes away from boundaries)
        lambda_aux: Weight for token similarity auxiliary supervision (Phase 6d)
        min_keep: Minimum keep ratio (for normalizing entropy)
        max_keep: Maximum keep ratio (for normalizing entropy)
    """

    def __init__(
        self,
        target_ratio: float = 0.70,
        lambda_budget: float = 1.0,
        lambda_div: float = 0.5,
        lambda_entropy: float = 0.1,
        lambda_aux: float = 0.0,
        min_keep: float = 0.50,
        max_keep: float = 0.90,
    ):
        super().__init__()
        self.target_ratio = target_ratio
        self.lambda_budget = lambda_budget
        self.lambda_div = lambda_div
        self.lambda_entropy = lambda_entropy
        self.lambda_aux = lambda_aux
        self.min_keep = min_keep
        self.max_keep = max_keep

    def forward(self, keep_ratios: torch.Tensor, token_sim_targets: torch.Tensor = None):
        """
        Args:
            keep_ratios: (B,) predicted keep ratios from router
            token_sim_targets: (B,) optional token-similarity-derived keep ratio targets
                               for auxiliary supervision (Phase 6d)

        Returns:
            total_loss: scalar loss
            info: dict with diagnostics
        """
        mean_ratio = keep_ratios.mean()
        budget_loss = (mean_ratio - self.target_ratio) ** 2
        diversity_loss = keep_ratios.var()

        # Clamp diversity term to prevent NaN when lambda_div is large
        div_term = (self.lambda_div * diversity_loss).clamp(max=5.0)
        total_loss = self.lambda_budget * budget_loss - div_term

        # Entropy regularizer: penalize keep_ratios at min/max boundaries
        entropy_reg = torch.tensor(0.0, device=keep_ratios.device)
        if self.lambda_entropy > 0:
            eps = 1e-6
            p = (keep_ratios - self.min_keep) / (self.max_keep - self.min_keep + eps)
            p = p.clamp(eps, 1.0 - eps)  # numerical stability
            H = -(p * torch.log(p) + (1 - p) * torch.log(1 - p))  # binary entropy
            entropy_reg = -H.mean()  # negative entropy → minimize to maximize entropy
            total_loss = total_loss + self.lambda_entropy * entropy_reg

        # Auxiliary supervision: MSE(keep_ratios, token_sim_targets) (Phase 6d)
        aux_loss = torch.tensor(0.0, device=keep_ratios.device)
        if token_sim_targets is not None and self.lambda_aux > 0:
            aux_loss = F.mse_loss(keep_ratios, token_sim_targets.detach())
            total_loss = total_loss + self.lambda_aux * aux_loss

        info = {
            'budget_loss': budget_loss.item(),
            'diversity_loss': diversity_loss.item(),
            'entropy_reg': entropy_reg.item(),
            'aux_loss': aux_loss.item(),
            'mean_keep_ratio': mean_ratio.item(),
            'keep_ratio_std': keep_ratios.std().item(),
        }
        return total_loss, info
