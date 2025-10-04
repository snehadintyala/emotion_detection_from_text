import os, json, numpy as np, torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import precision_recall_curve
from labels import GOEMOTIONS_LABELS


MODEL_DIR = os.path.join("models", "final_emotion_model")
OUT_PATH = os.path.join(MODEL_DIR, "thresholds.json")
MAX_LEN = 128

def main():
    assert os.path.isdir(MODEL_DIR), "Run train.py first."
    ds = load_dataset("go_emotions")["validation"]

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    probs_list, y_list = [], []
    for ex in ds:
        enc = tok(ex["text"], truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**enc).logits
            probs = torch.sigmoid(logits).cpu().numpy()[0]
        y = np.zeros(len(GOEMOTIONS_LABELS), dtype=int)
        for idx in ex["labels"]:
            y[idx] = 1
        probs_list.append(probs)
        y_list.append(y)

    P = np.vstack(probs_list)
    Y = np.vstack(y_list)

    thresholds = {}
    for i, lab in enumerate(GOEMOTIONS_LABELS):
        y_true = Y[:, i]
        y_score = P[:, i]
        if y_true.sum() == 0:
            thresholds[lab] = 0.5
            continue
        prec, rec, thr = precision_recall_curve(y_true, y_score)
        f1 = (2 * prec * rec) / (prec + rec + 1e-12)
        if len(thr) == 0:
            t = 0.5
        else:
            best = int(np.nanargmax(f1))
            t = float(thr[min(best, len(thr)-1)])
        thresholds[lab] = t

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(thresholds, f, indent=2)
    print(f"Saved thresholds → {OUT_PATH}")

if __name__ == "__main__":
    main()
