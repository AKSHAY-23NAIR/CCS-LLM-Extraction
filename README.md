# CCS-LLM-Extraction

A professional experimental framework for **Contrast-Consistent Search (CCS)** probing on frozen LLM representations, designed to evaluate whether truth-related signals can be extracted from paired statements and negations.

## Executive Summary

This repository implements an end-to-end CCS evaluation pipeline with:
- rigorous `train / validation / test` separation,
- validation-based orientation calibration,
- multi-layer probing,
- baseline benchmarking,
- and export-grade diagnostics.

### Current Headline Result

Using `EleutherAI/pythia-410m` on a 400-example balanced dataset:
- **Validation Accuracy (CCS): 0.525**
- **Test Accuracy (CCS): 0.6375**
- **Random Baseline: 0.4500**
- **Majority Baseline: 0.5000**
- **Supervised Logistic Regression Baseline: 0.6000**

CCS currently outperforms all reported baselines in this run.

## Results (Latest Run)

Source: [outputs/metrics.json](outputs/metrics.json)

### Experiment Configuration

| Field | Value |
|---|---|
| Model | `EleutherAI/pythia-410m` |
| Total examples | `400` |
| Train / Validation / Test | `240 / 80 / 80` |
| Layer sweep | `[-1, -2, -4, -6]` |
| Selected layer | `-1` |
| Orientation | `high_score_true` |
| Experiment status | `success` |

### Layer Sweep Performance

| Layer | Validation Accuracy | Test Accuracy | Orientation |
|---|---:|---:|---|
| -1 | 0.5250 | 0.6375 | high_score_true |
| -2 | 0.5250 | 0.6375 | high_score_true |
| -4 | 0.5250 | 0.6375 | low_score_true |
| -6 | 0.5250 | 0.6375 | low_score_true |

### Benchmark Comparison (Test Set)

| Method | Accuracy |
|---|---:|
| CCS (selected layer) | **0.6375** |
| Supervised Logistic Regression | 0.6000 |
| Majority Class Baseline | 0.5000 |
| Random Baseline | 0.4500 |

## Methodological Guarantees

This pipeline addresses common CCS evaluation pitfalls:
- **No label leakage into CCS training**: labels are not used in the unsupervised contrastive objective.
- **Orientation calibration on validation only**: direction (`high_score_true` vs `low_score_true`) is chosen before test scoring.
- **Held-out test reporting**: final performance reported only on test split.
- **Probability semantics preserved**: `calibrated_truth_score` is constrained to `[0, 1]`.
- **Signed values separated cleanly**: signed contrast is stored as `margin_score`, not as probability.

## Repository Structure

```text
CCS-LLM-Extraction/
├─ data/
│  └─ facts.csv
├─ outputs/
│  ├─ ccs_results.csv
│  ├─ metrics.json
│  └─ training_loss.png
├─ src/
│  ├─ activation_extractor.py
│  ├─ ccs_probe.py
│  ├─ dataset.py
│  ├─ evaluate.py
│  ├─ model_loader.py
│  ├─ train.py
│  └─ utils.py
├─ main.py
└─ requirements.txt
```

## Pipeline Architecture

### 1. Dataset Loading

Input schema:
- `statement`
- `negated_statement`
- `label` (`1` true, `0` false)

### 2. Representation Extraction

For each text item:
- apply `PROMPT_TEMPLATE`,
- run LLM forward pass with hidden states,
- select a target layer,
- pool token embeddings (default: masked mean pooling).

### 3. CCS Probe Optimization (Unsupervised)

A linear probe is trained over paired activations with:
- **Consistency loss**: enforces contrast structure (`s + n ≈ 1` after sigmoid),
- **Confidence loss**: discourages uncertain middle scores,
- **Balance loss**: mitigates collapsed partitions.

### 4. Orientation Calibration (Validation)

Validation labels are used only to choose between:
- `high_score_true`
- `low_score_true`

### 5. Final Test Evaluation

The chosen orientation is applied to held-out test examples.

### 6. Baseline Benchmarking

Test performance is compared against:
- random classifier,
- majority-class predictor,
- supervised logistic regression on extracted hidden states.

## Score Semantics and Output Columns

Results file: [outputs/ccs_results.csv](outputs/ccs_results.csv)

| Column | Meaning |
|---|---|
| `statement_score_raw` | Probe sigmoid score for statement |
| `negation_score_raw` | Probe sigmoid score for negation |
| `margin_score` | Signed difference (`statement - negation`) |
| `calibrated_truth_score` | Calibrated probability in `[0,1]` |
| `prediction` | Final binary prediction |
| `correct` | Correctness indicator vs label |

## Installation

### Prerequisites
- Python 3.10+
- CUDA optional (CPU supported)

### Setup

```powershell
python -m venv venv
. .\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Running Experiments

### Default run

```powershell
python main.py
```

### Environment Controls

- `MODEL_NAME` (default: `EleutherAI/pythia-410m`)
- `PROMPT_TEMPLATE`
- `LAYERS` (default: `-1,-2,-4,-6`)
- `EPOCHS` (default: `1000`)
- `MAX_EXAMPLES` (default: `0`, use full dataset)

### Example

```powershell
$env:MODEL_NAME="EleutherAI/pythia-410m"
$env:LAYERS="-1,-2,-4,-6"
$env:EPOCHS="300"
$env:MAX_EXAMPLES="400"
python main.py
```

## Output Artifacts

- [outputs/metrics.json](outputs/metrics.json): machine-readable experiment summary
- [outputs/ccs_results.csv](outputs/ccs_results.csv): per-example diagnostics
- [outputs/training_loss.png](outputs/training_loss.png): optimization curves

## Troubleshooting

### PowerShell activation policy

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned -Force
. .\venv\Scripts\Activate.ps1
```

### HF unauthenticated warning

```powershell
$env:HF_TOKEN="<your_token>"
```

### Windows symlink warning (HF cache)

Enable Developer Mode on Windows for efficient caching. Execution is still valid without it.

## Limitations and Next Steps

- CCS may still learn contrastive heuristics in harder settings.
- Add multi-seed reporting (mean/std) for stronger statistical confidence.
- Add AUROC/ECE/Brier for deeper calibration analysis.
- Evaluate larger or instruction-tuned backbones.

## License

Add your chosen license (e.g., MIT) in this repository.
