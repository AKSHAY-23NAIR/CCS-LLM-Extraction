import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def score_probe(probe, activations):
    device = next(probe.parameters()).device
    x = torch.tensor(activations, dtype=torch.float32).to(device)
    with torch.no_grad():
        logits = probe(x)
        scores = torch.sigmoid(logits).cpu().numpy()
    return scores


def calibrate_orientation(val_statement_scores, val_negation_scores, val_labels):
    margin = val_statement_scores - val_negation_scores
    orientation_a_truth = 1.0 / (1.0 + np.exp(-5.0 * margin))
    orientation_b_truth = 1.0 - orientation_a_truth

    preds_a = (orientation_a_truth >= 0.5).astype(int)
    preds_b = (orientation_b_truth >= 0.5).astype(int)

    acc_a = accuracy_score(val_labels, preds_a)
    acc_b = accuracy_score(val_labels, preds_b)

    if acc_b > acc_a:
        return "low_score_true", acc_b
    return "high_score_true", acc_a


def apply_orientation(statement_scores, negation_scores, orientation):
    margin = statement_scores - negation_scores
    base_truth = 1.0 / (1.0 + np.exp(-5.0 * margin))
    if orientation == "low_score_true":
        calibrated_truth = 1.0 - base_truth
    else:
        calibrated_truth = base_truth
    predictions = (calibrated_truth >= 0.5).astype(int)
    return margin, calibrated_truth, predictions


def evaluate_predictions(labels, predictions):
    acc = accuracy_score(labels, predictions)
    report = classification_report(labels, predictions, digits=3, zero_division=0)
    cm = confusion_matrix(labels, predictions)
    return acc, report, cm
