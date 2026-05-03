import torch
from src.ccs_probe import CCSProbe, ccs_loss


def train_ccs_probe(
    pos_activations,
    neg_activations,
    epochs: int = 1000,
    lr: float = 1e-3,
    confidence_weight: float = 0.5,
    balance_weight: float = 0.5
):
    """
    Trains the CCS-style probe.

    The LLM is not trained.
    Only the linear probe parameters are updated.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    pos_x = torch.tensor(pos_activations, dtype=torch.float32).to(device)
    neg_x = torch.tensor(neg_activations, dtype=torch.float32).to(device)
    all_x = torch.cat([pos_x, neg_x], dim=0)

    hidden_dim = pos_x.shape[1]

    probe = CCSProbe(hidden_dim).to(device)
    feature_mean = all_x.mean(dim=0)
    feature_std = all_x.std(dim=0).clamp_min(1e-6)
    probe.set_feature_stats(feature_mean, feature_std)

    optimizer = torch.optim.Adam(probe.parameters(), lr=lr)

    history = {
        "total_loss": [],
        "consistency_loss": [],
        "confidence_loss": [],
        "balance_loss": []
    }

    for epoch in range(epochs):
        optimizer.zero_grad()

        pos_logits = probe(pos_x)
        neg_logits = probe(neg_x)

        loss, consistency, confidence, balance = ccs_loss(
            pos_logits,
            neg_logits,
            confidence_weight=confidence_weight,
            balance_weight=balance_weight
        )

        loss.backward()
        optimizer.step()

        history["total_loss"].append(loss.item())
        history["consistency_loss"].append(consistency.item())
        history["confidence_loss"].append(confidence.item())
        history["balance_loss"].append(balance.item())

        if epoch % 100 == 0:
            print(
                f"Epoch {epoch:04d} | "
                f"Total Loss: {loss.item():.4f} | "
                f"Consistency: {consistency.item():.4f} | "
                f"Confidence: {confidence.item():.4f} | "
                f"Balance: {balance.item():.4f}"
            )

    return probe, history
