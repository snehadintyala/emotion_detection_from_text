# src/app/utils/predictor.py
import json
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# ---------- Paths that work regardless of where you run ----------
THIS_FILE = Path(__file__).resolve()            # .../src/app/utils/predictor.py
ROOT      = THIS_FILE.parents[3]   # go one level higher (out of src/)
MODEL_DIR = ROOT / "models" / "final_emotion_model"
THR_PATH  = MODEL_DIR / "thresholds.json"


# ---------- Fallback labels (27 emotions + neutral) ----------
FALLBACK_LABELS: List[str] = [
    "admiration", "amusement", "anger", "annoyance", "approval",
    "caring", "confusion", "curiosity", "desire", "disappointment",
    "disapproval", "disgust", "embarrassment", "excitement", "fear",
    "gratitude", "grief", "joy", "love", "nervousness",
    "optimism", "pride", "realization", "relief", "remorse",
    "sadness", "surprise", "neutral"
]


class EmotionPredictor:
    """
    Loads the locally fine-tuned DistilBERT model from models/final_emotion_model/,
    applies per-label thresholds, and returns multi-label predictions.
    """

    def __init__(self) -> None:
        # ---- ensure model artifacts exist ----
        if not MODEL_DIR.exists():
            raise FileNotFoundError(
                f"Model directory not found: {MODEL_DIR}\n"
                f"Train first (python src/train/train.py) and re-run."
            )

        model_path = str(MODEL_DIR)

        # ---- tokenizer + model (LOCAL) ----
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model     = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.model.eval()

        # ---- labels: prefer id2label saved in config; fallback to static list ----
        id2label = getattr(self.model.config, "id2label", None)
        if isinstance(id2label, dict) and len(id2label) > 0:
            # ensure correct ordering by index 0..N-1
            self.labels: List[str] = [id2label[i] for i in range(len(id2label))]
        else:
            self.labels = FALLBACK_LABELS

        # ---- thresholds ----
        if THR_PATH.exists():
            with open(THR_PATH, "r", encoding="utf-8") as f:
                thr_map = json.load(f)
            # build vector aligned to label order
            self.thresholds = np.array([float(thr_map.get(lbl, 0.5)) for lbl in self.labels], dtype=float)
        else:
            self.thresholds = np.full(len(self.labels), 0.5, dtype=float)

        # ---- device ----
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    @torch.no_grad()
    def predict(self, text: str, max_len: int = 128, top_k: int = 8) -> List[Dict]:
        """
        Returns a list of {label, score} for emotions whose probability >= per-label threshold.
        If none cross thresholds, returns the top_k by score to keep UI informative.
        """
        enc = self.tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=max_len,
            return_tensors="pt",
        ).to(self.device)

        logits = self.model(**enc).logits.squeeze(0)   # (num_labels,)
        probs  = torch.sigmoid(logits).float().cpu().numpy()  # -> (num_labels,)

        # rank all labels by probability
        order: np.ndarray = probs.argsort()[::-1]
        ranked: List[Tuple[str, float]] = [(self.labels[i], float(probs[i])) for i in order]

        # select labels that cross their thresholds
        selected = []
        for i in order:
            label = self.labels[i]
            score = float(probs[i])
            thr   = float(self.thresholds[i]) if i < len(self.thresholds) else 0.5
            if score >= thr:
                selected.append({"label": label, "score": round(score, 4)})

        # if nothing crosses thresholds, return top_k to avoid empty UI
        if not selected:
            fallback = [{"label": lbl, "score": round(sc, 4)} for (lbl, sc) in ranked[:max(top_k, 1)]]
            return fallback

        return selected

    @torch.no_grad()
    def predict_with_all_scores(self, text: str, max_len: int = 128) -> Dict[str, float]:
        """
        Optional helper: returns a dict of ALL label scores (no thresholding), for debug/expandable panel.
        """
        enc = self.tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=max_len,
            return_tensors="pt",
        ).to(self.device)

        logits = self.model(**enc).logits.squeeze(0)
        probs  = torch.sigmoid(logits).float().cpu().numpy()

        return {label: float(probs[i]) for i, label in enumerate(self.labels)}
