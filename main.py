import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.activation_extractor import extract_hidden_states
from src.dataset import load_facts
from src.evaluate import (
    apply_orientation,
    calibrate_orientation,
    evaluate_predictions,
    score_probe,
)
from src.model_loader import load_model
from src.train import train_ccs_probe
from src.utils import ensure_dir, plot_loss, save_json


def run_ccs_for_layer(df, tokenizer, model, device, layer, prompt_template):
    print(f"\nExtracting activations for layer {layer} (statements)...")
    pos_activations = extract_hidden_states(
        texts=df["statement"].tolist(),
        tokenizer=tokenizer,
        model=model,
        device=device,
        layer=layer,
        prompt_template=prompt_template,
    )

    print(f"Extracting activations for layer {layer} (negations)...")
    neg_activations = extract_hidden_states(
        texts=df["negated_statement"].tolist(),
        tokenizer=tokenizer,
        model=model,
        device=device,
        layer=layer,
        prompt_template=prompt_template,
    )

    return pos_activations, neg_activations


def main():
    data_path = "data/facts.csv"
    output_dir = "outputs"
    model_name = os.getenv("MODEL_NAME", "EleutherAI/pythia-410m")
    prompt_template = os.getenv(
        "PROMPT_TEMPLATE",
        "Question: Is the following statement true or false?\n"
        "Statement: {text}\n"
        "Answer:",
    )
    layers_env = os.getenv("LAYERS", "-1,-2,-4,-6")
    layers = [int(x.strip()) for x in layers_env.split(",") if x.strip()]
    epochs = int(os.getenv("EPOCHS", "1000"))
    max_examples = int(os.getenv("MAX_EXAMPLES", "0"))
    seed = 42

    ensure_dir(output_dir)
    np.random.seed(seed)

    print("Loading dataset...")
    df = load_facts(data_path).reset_index(drop=True)
    if max_examples > 0:
        per_class = max_examples // 2
        sampled = []
        for label in [0, 1]:
            part = df[df["label"] == label]
            sampled.append(part.sample(min(len(part), per_class), random_state=seed))
        df = pd.concat(sampled, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    print(f"Loaded {len(df)} examples.")

    train_df, temp_df = train_test_split(
        df, test_size=0.4, stratify=df["label"], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, stratify=temp_df["label"], random_state=seed
    )
    print(
        f"Split sizes -> train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}"
    )

    print("\nLoading language model...")
    print(f"Model: {model_name}")
    tokenizer, model, device = load_model(model_name)
    print(f"Using device: {device}")

    layer_results = []
    best = None
    best_history = None
    best_artifacts = None

    for layer in layers:
        print(f"\n=== Layer Sweep: {layer} ===")
        pos_all, neg_all = run_ccs_for_layer(
            df=df,
            tokenizer=tokenizer,
            model=model,
            device=device,
            layer=layer,
            prompt_template=prompt_template,
        )

        train_idx = train_df.index.values
        val_idx = val_df.index.values
        test_idx = test_df.index.values

        print("Training CCS probe (unsupervised on train pairs)...")
        probe, history = train_ccs_probe(
            pos_activations=pos_all[train_idx],
            neg_activations=neg_all[train_idx],
            epochs=epochs,
            lr=1e-3,
            confidence_weight=0.5,
            balance_weight=0.5,
        )

        val_statement_scores = score_probe(probe, pos_all[val_idx])
        val_negation_scores = score_probe(probe, neg_all[val_idx])
        orientation, val_acc = calibrate_orientation(
            val_statement_scores, val_negation_scores, val_df["label"].values
        )

        test_statement_scores = score_probe(probe, pos_all[test_idx])
        test_negation_scores = score_probe(probe, neg_all[test_idx])
        test_margin, test_truth, test_preds = apply_orientation(
            test_statement_scores, test_negation_scores, orientation
        )
        test_acc, _, _ = evaluate_predictions(test_df["label"].values, test_preds)

        layer_results.append(
            {
                "layer": layer,
                "val_accuracy": float(val_acc),
                "test_accuracy": float(test_acc),
                "orientation": orientation,
            }
        )
        print(
            f"Layer {layer} | val_acc={val_acc:.3f} | test_acc={test_acc:.3f} | orientation={orientation}"
        )

        if best is None or val_acc > best["val_accuracy"]:
            best = layer_results[-1]
            best_history = history
            best_artifacts = {
                "pos_all": pos_all,
                "neg_all": neg_all,
                "probe": probe,
                "val_idx": val_idx,
                "test_idx": test_idx,
            }

    print("\n=== Selected Layer ===")
    print(best)

    pos_all = best_artifacts["pos_all"]
    neg_all = best_artifacts["neg_all"]
    probe = best_artifacts["probe"]
    val_idx = best_artifacts["val_idx"]
    test_idx = best_artifacts["test_idx"]

    val_statement_scores = score_probe(probe, pos_all[val_idx])
    val_negation_scores = score_probe(probe, neg_all[val_idx])
    orientation, val_acc = calibrate_orientation(
        val_statement_scores, val_negation_scores, val_df["label"].values
    )

    test_statement_scores = score_probe(probe, pos_all[test_idx])
    test_negation_scores = score_probe(probe, neg_all[test_idx])
    test_margin, calibrated_truth, test_preds = apply_orientation(
        test_statement_scores, test_negation_scores, orientation
    )
    test_acc, report, cm = evaluate_predictions(test_df["label"].values, test_preds)

    random_preds = np.random.randint(0, 2, size=len(test_df))
    random_acc = accuracy_score(test_df["label"].values, random_preds)

    majority_class = int(train_df["label"].mode()[0])
    majority_preds = np.full(len(test_df), majority_class)
    majority_acc = accuracy_score(test_df["label"].values, majority_preds)

    logreg = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, random_state=seed)),
        ]
    )
    logreg.fit(pos_all[train_df.index.values], train_df["label"].values)
    logreg_preds = logreg.predict(pos_all[test_idx])
    logreg_acc = accuracy_score(test_df["label"].values, logreg_preds)

    result_df = test_df.copy().reset_index(drop=True)
    result_df["statement_score_raw"] = test_statement_scores
    result_df["negation_score_raw"] = test_negation_scores
    result_df["margin_score"] = test_margin
    result_df["calibrated_truth_score"] = calibrated_truth
    result_df["prediction"] = test_preds
    result_df["correct"] = (result_df["prediction"] == result_df["label"]).astype(int)

    # Preserve expected semantics: truth scores are probabilities in [0, 1].
    result_df["calibrated_truth_score"] = result_df["calibrated_truth_score"].clip(0.0, 1.0)

    print("\nValidation/Test Evaluation")
    print("=" * 60)
    print(f"Orientation selected on validation: {orientation}")
    print(f"Validation Accuracy: {val_acc:.3f}")
    print(f"Test Accuracy (CCS): {test_acc:.3f}")
    print("\nClassification Report (test):")
    print(report)
    print("\nConfusion Matrix (test):")
    print(cm)

    print("\nBaselines (test):")
    print(f"Random baseline: {random_acc:.3f}")
    print(f"Majority baseline: {majority_acc:.3f}")
    print(f"Supervised logistic regression: {logreg_acc:.3f}")
    print(f"CCS beats random baseline: {test_acc > random_acc}")

    wrong_df = result_df[result_df["correct"] == 0].head(10)
    print("\nSample wrong predictions (up to 10):")
    if len(wrong_df) == 0:
        print("No mistakes in sampled rows.")
    else:
        print(
            wrong_df[
                [
                    "statement",
                    "negated_statement",
                    "label",
                    "statement_score_raw",
                    "negation_score_raw",
                    "calibrated_truth_score",
                    "prediction",
                ]
            ]
        )

    results_path = f"{output_dir}/ccs_results.csv"
    result_df.to_csv(results_path, index=False)

    metrics = {
        "model": model_name,
        "num_examples_total": int(len(df)),
        "split_sizes": {
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "selected_layer": int(best["layer"]),
        "layer_sweep": layer_results,
        "orientation": orientation,
        "validation_accuracy": float(val_acc),
        "test_accuracy_ccs": float(test_acc),
        "baselines": {
            "random": float(random_acc),
            "majority": float(majority_acc),
            "supervised_logreg": float(logreg_acc),
        },
        "ccs_beats_random": bool(test_acc > random_acc),
        "experiment_status": (
            "success" if (test_acc > random_acc and test_acc >= majority_acc) else "failed"
        ),
    }

    save_json(metrics, f"{output_dir}/metrics.json")
    plot_loss(best_history, f"{output_dir}/training_loss.png")

    print("\nSaved outputs:")
    print(f"- {results_path}")
    print(f"- {output_dir}/metrics.json")
    print(f"- {output_dir}/training_loss.png")


if __name__ == "__main__":
    main()
