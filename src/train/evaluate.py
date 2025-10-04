# src/train/evaluate.py
import os, json, math
import numpy as np
import torch
from typing import Dict, List, Tuple
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    hamming_loss, accuracy_score, roc_auc_score,
    classification_report
)
import matplotlib.pyplot as plt

from labels import GOEMOTIONS_LABELS  # <-- you said this works when run from project root

MODEL_DIR = os.path.join("models", "final_emotion_model")
ART_DIR   = "artifacts"
PLOTS_DIR = os.path.join(ART_DIR, "plots")
BATCH     = 32
MAX_LEN   = 128

os.makedirs(ART_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))

def load_thresholds(model_dir: str) -> Dict[str, float]:
    path = os.path.join(model_dir, "thresholds.json")
    if not os.path.exists(path):
        # sensible fallbacks if thresholds weren’t computed yet
        return {lab: 0.5 for lab in GOEMOTIONS_LABELS}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def batched(iterable, n=32):
    for i in range(0, len(iterable), n):
        yield iterable[i:i+n]

def evaluate() -> Dict:
    # 1) Data & model
    ds = load_dataset("go_emotions")
    test = ds["test"]
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    thresholds = load_thresholds(MODEL_DIR)
    thr_vec = np.array([thresholds[l] for l in GOEMOTIONS_LABELS], dtype=np.float32)

    # 2) Collect logits/probs and true labels
    y_true = []
    probs  = []

    texts = test["text"]
    true_lists = test["labels"]  # list of lists of indices

    num_labels = len(GOEMOTIONS_LABELS)
    for chunk in batched(list(zip(texts, true_lists)), BATCH):
        batch_texts = [t for t, _ in chunk]
        enc = tok(batch_texts, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}

        with torch.no_grad():
            out = model(**enc)
            logits = out.logits.detach().cpu().numpy()

        probs.append(sigmoid(logits))

        # convert index lists -> multi-hot
        for _, idxs in chunk:
            vec = np.zeros(num_labels, dtype=np.float32)
            for i in idxs:
                if 0 <= i < num_labels: vec[i] = 1.0
            y_true.append(vec)

    probs  = np.concatenate(probs, axis=0)              # (N, L)
    y_true = np.stack(y_true, axis=0)                   # (N, L)

    # 3) Threshold to get predictions
    y_pred = (probs >= thr_vec[None, :]).astype(np.int32)

    # 4) Headline multi-label metrics
    metrics = {
        "micro_precision": float(precision_score(y_true, y_pred, average="micro", zero_division=0)),
        "micro_recall":    float(recall_score(y_true, y_pred, average="micro", zero_division=0)),
        "micro_f1":        float(f1_score(y_true, y_pred, average="micro", zero_division=0)),

        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall":    float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1":        float(f1_score(y_true, y_pred, average="macro", zero_division=0)),

        # subset accuracy = exact match of all labels (very strict for multilabel)
        "subset_accuracy": float(accuracy_score(y_true, y_pred)),
        "hamming_loss":    float(hamming_loss(y_true, y_pred)),
    }

    # 5) Per-label report
    per_label = classification_report(
        y_true, y_pred, target_names=GOEMOTIONS_LABELS, zero_division=0, output_dict=True
    )
    # strip the averages that classification_report includes
    per_label_clean = {lab: per_label[lab] for lab in GOEMOTIONS_LABELS}
    metrics["per_label_report"] = per_label_clean

    # 6) AUROC (micro + per label where definable)
    try:
        metrics["auc_micro"] = float(roc_auc_score(y_true, probs, average="micro"))
    except Exception:
        metrics["auc_micro"] = None

    auc_per_label = {}
    for i, name in enumerate(GOEMOTIONS_LABELS):
        yt = y_true[:, i]
        yp = probs[:, i]
        # AUROC requires both classes present
        if len(np.unique(yt)) == 2:
            try:
                auc_per_label[name] = float(roc_auc_score(yt, yp))
            except Exception:
                auc_per_label[name] = None
        else:
            auc_per_label[name] = None
    metrics["auc_per_label"] = auc_per_label

    # 7) Save per-class F1 plot
    f1s = [per_label_clean[name]["f1-score"] for name in GOEMOTIONS_LABELS]
    plt.figure(figsize=(14, 6))
    order = np.argsort(f1s)[::-1]
    names_sorted = [GOEMOTIONS_LABELS[i] for i in order]
    f1_sorted = [f1s[i] for i in order]
    plt.bar(range(len(f1_sorted)), f1_sorted)
    plt.xticks(range(len(f1_sorted)), names_sorted, rotation=75, ha="right")
    plt.title("Per-class F1 (test)")
    plt.tight_layout()
    out_plot = os.path.join(PLOTS_DIR, "per_class_f1.png")
    plt.savefig(out_plot, dpi=180)
    plt.close()

    # 8) Save metrics.json
    out_json = os.path.join(ART_DIR, "metrics.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Wrote metrics → {out_json}")
    print(f"Wrote plot    → {out_plot}")

    return metrics

if __name__ == "__main__":
    evaluate()
