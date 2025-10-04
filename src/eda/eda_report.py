import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datasets import load_dataset

ART_DIR = os.path.join("artifacts")
PLOTS = os.path.join(ART_DIR, "plots")
META_JSON = os.path.join(ART_DIR, "eda_meta.json")

os.makedirs(PLOTS, exist_ok=True)

def label_distribution(ds):
    labels = ds["train"].features["labels"].feature.names
    counts = np.zeros(len(labels), dtype=int)
    for split in ["train", "validation", "test"]:
        for row in ds[split]["labels"]:
            for idx in row:
                counts[idx] += 1
    return labels, counts

def cooccurrence_matrix(ds, L):
    M = np.zeros((L, L), dtype=int)
    for row in ds["train"]["labels"]:
        for i in row:
            for j in row:
                M[i, j] += 1
    return M

def main():
    ds = load_dataset("go_emotions")
    labels, counts = label_distribution(ds)

    # Label frequency plot
    order = np.argsort(-counts)
    plt.figure(figsize=(12, 5))
    plt.bar([labels[i] for i in order], counts[order])
    plt.xticks(rotation=60, ha="right")
    plt.title("GoEmotions label frequency (train+val+test)")
    plt.tight_layout()
    out1 = os.path.join(PLOTS, "label_frequency.png")
    plt.savefig(out1, dpi=150)
    plt.close()

    # Co-occurrence heatmap (train)
    M = cooccurrence_matrix(ds, len(labels))
    plt.figure(figsize=(8, 7))
    plt.imshow(np.log1p(M), cmap="viridis")
    plt.colorbar(label="log(1+count)")
    plt.xticks(ticks=range(len(labels)), labels=labels, rotation=90)
    plt.yticks(ticks=range(len(labels)), labels=labels)
    plt.title("Label co-occurrence (train)")
    plt.tight_layout()
    out2 = os.path.join(PLOTS, "label_cooccurrence.png")
    plt.savefig(out2, dpi=150)
    plt.close()

    meta = {
        "num_labels": len(labels),
        "labels": labels,
        "top5_labels": [labels[i] for i in order[:5]],
        "artifacts": {"label_frequency": out1, "cooccurrence": out2}
    }
    with open(META_JSON, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved EDA plots to {PLOTS} and meta to {META_JSON}")

if __name__ == "__main__":
    main()
