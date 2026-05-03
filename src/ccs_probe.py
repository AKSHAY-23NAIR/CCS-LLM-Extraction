
import torch
import torch.nn as nn


class CCSProbe(nn.Module):
    """
    A simple linear probe.

    It maps:
    hidden vector -> truth score

    Example:
    [768-dimensional hidden state] -> 0.91
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.linear = nn.Linear(hidden_dim, 1)
        self.register_buffer("feature_mean", torch.zeros(hidden_dim))
        self.register_buffer("feature_std", torch.ones(hidden_dim))

    def set_feature_stats(self, mean: torch.Tensor, std: torch.Tensor):
        # Keep normalization in-model so train/eval use identical preprocessing.
        self.feature_mean.copy_(mean.detach())
        self.feature_std.copy_(std.detach())

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.feature_mean) / self.feature_std

    def forward(self, x):
        x_norm = self._normalize(x)
        logits = self.linear(x_norm)
        return logits.squeeze(-1)


def ccs_loss(
    pos_logits,
    neg_logits,
    confidence_weight: float = 0.5,
    balance_weight: float = 0.5
):
    """
    CCS-inspired unsupervised loss.

    1. Consistency loss:
       statement score + negation score should be close to 1.

    2. Confidence loss:
       scores should be close to 0 or 1, not around 0.5.

    This does not directly use true/false labels.
    """

    pos_scores = torch.sigmoid(pos_logits)
    neg_scores = torch.sigmoid(neg_logits)

    consistency_loss = ((pos_scores + neg_scores - 1.0) ** 2).mean()

    # Smooth uncertainty penalty with stable gradients near 0.5.
    pos_uncertainty = pos_scores * (1.0 - pos_scores)
    neg_uncertainty = neg_scores * (1.0 - neg_scores)

    confidence_loss = pos_uncertainty.mean() + neg_uncertainty.mean()

    # Avoid trivial partition where all original statements map to one class.
    balance_loss = (
        (pos_scores.mean() - 0.5) ** 2
        + (neg_scores.mean() - 0.5) ** 2
    )

    total_loss = (
        consistency_loss
        + confidence_weight * confidence_loss
        + balance_weight * balance_loss
    )

    return total_loss, consistency_loss, confidence_loss, balance_loss
