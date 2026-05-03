import os
import json
import matplotlib.pyplot as plt


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_json(data, path: str):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


def plot_loss(history, output_path: str):
    """
    Saves a training loss plot.
    """
    plt.figure(figsize=(8, 5))
    plt.plot(history["total_loss"], label="Total Loss")
    plt.plot(history["consistency_loss"], label="Consistency Loss")
    plt.plot(history["confidence_loss"], label="Confidence Loss")
    if "balance_loss" in history:
        plt.plot(history["balance_loss"], label="Balance Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("CCS Probe Training Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
