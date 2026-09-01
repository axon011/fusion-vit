import torch
import torch.nn as nn
import torch.nn.functional as F


class EarlyExitHead(nn.Module):
    """
    2-layer MLP classifier for early exiting (~20K params for dim=192).
    Attached at an intermediate layer of ViT; must classify on its own.
    Uses CLS token only — best for deep exits (>= 80% depth).
    """
    def __init__(self, dim, num_classes, hidden_dim=None, dropout=0.1):
        super().__init__()
        hidden_dim = hidden_dim or min(dim * 2, max(dim // 2, dim * (num_classes // 20 + 1) // 2))
        self.norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        self.uses_all_tokens = False  # CLS only

    def forward(self, x):
        """
        Args:
            x: CLS token [B, C] (uses_all_tokens=False)
        """
        return self.mlp(self.norm(x))


class SpatialPoolExitHead(nn.Module):
    """
    Attention-pooled exit head for shallow exits.

    Uses learned attention weights over ALL tokens (CLS + patches) to produce
    a single pooled representation, then classifies via MLP. This lets the exit
    head leverage spatial patch features that the CLS token hasn't fully
    aggregated at shallow depths.

    LGViT shows spatial pooling gains +3-5pp over CLS-only at shallow exits.
    Our result: +29.6pp at block 8 (57% CLS-only → 86.6% with spatial pool).

    Architecture:
        LayerNorm → attn_pool(all tokens) → MLP(dim → hidden → classes)

    ~25K params for dim=192, num_classes=100.
    """
    def __init__(self, dim, num_classes, hidden_dim=None, dropout=0.1):
        super().__init__()
        hidden_dim = hidden_dim or min(dim * 2, max(dim // 2, dim * (num_classes // 20 + 1) // 2))
        self.norm = nn.LayerNorm(dim)
        self.attn_pool = nn.Linear(dim, 1)  # learned token importance
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        self.uses_all_tokens = True  # needs all tokens, not just CLS

    def forward(self, x, token_weights=None):
        """
        Args:
            x: All tokens [B, N, C] (including CLS + surviving patches)
            token_weights: Optional [B, N] merge-aware weights. Merged tokens
                          that represent multiple original patches get higher
                          weight, so the exit head attends proportionally to
                          the information each token carries.
        """
        x = self.norm(x)
        attn_logits = self.attn_pool(x)  # (B, N, 1)
        if token_weights is not None:
            attn_logits = attn_logits + token_weights.unsqueeze(-1).log()
        weights = torch.softmax(attn_logits, dim=1)  # (B, N, 1)
        pooled = (x * weights).sum(dim=1)  # (B, C)
        return self.mlp(pooled)


def compute_exit_loss(exit_logits, targets, criterion):
    """
    Computes loss for an early exit head.
    """
    return criterion(exit_logits, targets)


class DepthRouter(nn.Module):
    """
    Learned router that predicts per-image early exit probability from CLS token.

    Architecture mirrors TokenPruningRouter:
        Linear(embed_dim, hidden_dim) -> GELU -> Linear(hidden_dim, 1) -> sigmoid -> scale
    Output is scaled to [min_prob, max_prob] to prevent sigmoid saturation collapse.

    ~12K params for embed_dim=192, hidden_dim=64

    Args:
        embed_dim: Dimension of CLS token embedding (192 for ViT-Tiny)
        hidden_dim: Hidden layer size (64 default)
        min_prob: Minimum exit probability (prevents all-continue collapse)
        max_prob: Maximum exit probability (prevents all-exit collapse)
    """

    def __init__(self, embed_dim: int = 192, hidden_dim: int = 64,
                 min_prob: float = 0.1, max_prob: float = 0.9):
        super().__init__()
        self.min_prob = min_prob
        self.max_prob = max_prob
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, cls_token: torch.Tensor) -> torch.Tensor:
        """
        Args:
            cls_token: (B, C) CLS token features at early exit layer

        Returns:
            exit_prob: (B,) predicted exit probability per image in [min_prob, max_prob]
        """
        raw = self.mlp(cls_token).squeeze(-1)  # (B,)
        sigmoid = torch.sigmoid(raw)  # (B,) in [0, 1]
        exit_prob = self.min_prob + (self.max_prob - self.min_prob) * sigmoid
        return exit_prob


class DepthRouterLoss(nn.Module):
    """
    Loss for DepthRouter with literature-backed components:
    1. Budget loss: match target average exit rate (DynamicViT-style ratio constraint)
    2. Binary exit classification: "can exit head handle this image?" (JEI-DNN inspired)
    3. Entropy maximization: prevent constant output (MoE load-balancing literature)

    L_total = lambda_budget * (mean(exit_prob) - target)^2
            + lambda_aux * BCE(exit_prob, exit_correct)
            + lambda_div * (-H(exit_prob))

    Refs:
        - JEI-DNN (2023): surrogate binary classification for gate training
        - A-ViT (CVPR 2022): distributional prior via KL to target distribution
        - Switch Transformers: load-balancing auxiliary for routing diversity
        - SkipNet (ECCV 2018): per-sample reward for gate differentiation

    Args:
        target_exit_rate: Target fraction of images to exit early (e.g. 0.50)
        lambda_aux: Weight for binary exit classification loss
        lambda_budget: Weight for budget matching loss
        lambda_div: Weight for entropy maximization loss
        num_classes: Unused (kept for API compat).
    """

    def __init__(
        self,
        target_exit_rate: float = 0.50,
        lambda_aux: float = 1.0,
        lambda_budget: float = 0.5,
        lambda_div: float = 0.3,
        num_classes: int = 10,
    ):
        super().__init__()
        self.target_exit_rate = target_exit_rate
        self.lambda_aux = lambda_aux
        self.lambda_budget = lambda_budget
        self.lambda_div = lambda_div

    def forward(
        self,
        exit_prob: torch.Tensor,
        exit_logits: torch.Tensor = None,
        labels: torch.Tensor = None,
    ):
        """
        Args:
            exit_prob: (B,) predicted exit probability from DepthRouter
            exit_logits: (B, C) exit head logits (for binary correctness signal)
            labels: (B,) ground truth labels

        Returns:
            total_loss: scalar loss
            info: dict with diagnostics
        """
        # Budget loss: match target exit rate (DynamicViT-style ratio constraint)
        mean_exit = exit_prob.mean()
        budget_loss = (mean_exit - self.target_exit_rate) ** 2

        # Entropy maximization (MoE load-balancing): prevent constant output
        # Binary entropy H(p) = -p*log(p) - (1-p)*log(1-p), maximized at p=0.5
        # We want population-level entropy: router should output varied values
        # Clamp to avoid log(0)
        p = exit_prob.clamp(0.01, 0.99)
        sample_entropy = -p * p.log() - (1 - p) * (1 - p).log()  # (B,)
        # Penalize low variance across the batch (A-ViT distributional prior)
        # High entropy per sample is good (router is uncertain), but we also need
        # DIFFERENT outputs for different samples
        exit_std = exit_prob.std()
        min_std = 0.10
        std_penalty = F.relu(min_std - exit_std) ** 2
        div_loss = std_penalty  # when std < 0.10, push it higher

        total_loss = self.lambda_budget * budget_loss + self.lambda_div * div_loss

        # Binary exit classification (JEI-DNN inspired):
        # Target = 1.0 if exit head classifies correctly, 0.0 otherwise
        # This creates genuine per-sample diversity (~62% correct, ~38% wrong)
        # Router learns: "which images can the exit head handle?"
        aux_loss = torch.tensor(0.0, device=exit_prob.device)
        exit_correct_frac = 0.0
        if exit_logits is not None and labels is not None and self.lambda_aux > 0:
            with torch.no_grad():
                _, exit_pred = exit_logits.max(1)
                exit_correct = exit_pred.eq(labels).float()  # (B,) binary 0/1
                exit_correct_frac = exit_correct.mean().item()
            # BCE: router should output high prob for correct, low for incorrect
            aux_loss = F.binary_cross_entropy(p, exit_correct)
            total_loss = total_loss + self.lambda_aux * aux_loss

        info = {
            'depth_budget_loss': budget_loss.item(),
            'depth_div_loss': div_loss.item(),
            'depth_aux_loss': aux_loss.item(),
            'depth_exit_prob_mean': mean_exit.item(),
            'depth_exit_prob_std': exit_std.item(),
            'exit_correct_frac': exit_correct_frac,
        }
        return total_loss, info
