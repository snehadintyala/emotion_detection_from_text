# src/train/train.py
import os
import json
import numpy as np
import torch
import torch.nn as nn

from datasets import load_dataset, Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
)

# IMPORTANT: this matches how you've been running training from project root
from labels import GOEMOTIONS_LABELS  # do NOT change to relative import

# ----------------------------
# Config (tweak here)
# ----------------------------
MODEL_ID      = "distilbert-base-uncased"
OUT_DIR       = os.path.join("models", "final_emotion_model")
MAX_LEN       = 128
BATCH         = 16
EPOCHS        = 3
LR            = 2e-5
SEED          = 42

# Oversampling: duplicate rows containing any of these labels
RARE_LABELS   = {"nervousness", "relief", "grief", "pride", "excitement"}
OVERSAMPLE_K  = 3   # duplicate rare rows this many extra times (total ~k+1)
ENABLE_OVERSAMPLING = True

# If you've saved an augmented dataset (optional), put it here:
# (If present, we'll load it instead of pulling fresh from hub)
AUG_DATASET_DIR = "artifacts/goemotions_augmented"  # optional; leave as-is if you don't have it


# ----------------------------
# Utils
# ----------------------------
def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def dataset_to_multihot(batch):
    L = len(GOEMOTIONS_LABELS)
    mh = np.zeros((len(batch["labels"]), L), dtype=np.float32)
    for i, idxs in enumerate(batch["labels"]):
        for j in idxs:
            if 0 <= j < L:
                mh[i, j] = 1.0
    batch["labels"] = mh
    return batch

def compute_pos_weight_from_train(train_multi_hot: np.ndarray) -> np.ndarray:
    # pos_weight = neg/pos (used by BCEWithLogitsLoss)
    pos = train_multi_hot.sum(axis=0) + 1e-6
    n   = train_multi_hot.shape[0]
    neg = (n - pos) + 1e-6
    pw  = (neg / pos).astype(np.float32)
    # Clip to avoid exploding gradients
    pw  = np.clip(pw, 1.0, 10.0)
    return pw

def oversample_train_split(train: Dataset) -> Dataset:
    """
    Duplicate examples that contain any label in RARE_LABELS by OVERSAMPLE_K times.
    Returns a new HuggingFace Dataset with rows appended.
    """
    if not ENABLE_OVERSAMPLING or OVERSAMPLE_K <= 0:
        return train

    label2id = {l: i for i, l in enumerate(GOEMOTIONS_LABELS)}
    rare_ids = {label2id[l] for l in RARE_LABELS if l in label2id}

    texts, labels = list(train["text"]), list(train["labels"])
    extra_texts, extra_labels = [], []

    for text, idxs in zip(train["text"], train["labels"]):
        if any(i in rare_ids for i in idxs):
            for _ in range(OVERSAMPLE_K):
                extra_texts.append(text)
                extra_labels.append(idxs)

    if not extra_texts:
        return train

    merged = Dataset.from_dict({
        "text":   texts + extra_texts,
        "labels": labels + extra_labels,
    })
    return merged


# ----------------------------
# Custom Trainer with class weights
# ----------------------------
class WeightedBCETrainer(Trainer):
    def __init__(self, *args, pos_weight: np.ndarray = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._pos_weight = None
        if pos_weight is not None:
            self._pos_weight = torch.tensor(pos_weight, dtype=torch.float32)

    # >>> add **kwargs to handle newer Trainer calls
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")                     # float32 multi-hot (B, L)
        outputs = model(**{k: v for k, v in inputs.items() if k != "labels"})
        logits = outputs.logits                           # (B, L)

        if labels is None:
            loss = outputs.loss
        else:
            if self._pos_weight is not None:
                criterion = nn.BCEWithLogitsLoss(pos_weight=self._pos_weight.to(logits.device))
            else:
                criterion = nn.BCEWithLogitsLoss()
            loss = criterion(logits, labels.to(logits.dtype))

        return (loss, outputs) if return_outputs else loss



# ----------------------------
# Main
# ----------------------------
def main():
    set_seed(SEED)
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1) Load dataset
    if os.path.exists(AUG_DATASET_DIR):
        # If you created an augmented dataset earlier, you can load it like:
        from datasets import load_from_disk
        ds = load_from_disk(AUG_DATASET_DIR)
        # Expect keys "train", "validation", "test"
    else:
        ds = load_dataset("go_emotions")

    # 2) Oversample the training split (duplicates rare-label rows)
    ds_train = oversample_train_split(ds["train"])
    ds["train"] = ds_train  # keep ds as a DatasetDict


    # 3) Tokenizer & encode
    tok = AutoTokenizer.from_pretrained(MODEL_ID)

    def tokenize(batch):
        return tok(batch["text"], truncation=True, max_length=MAX_LEN)

    ds = ds.map(tokenize, batched=True, remove_columns=["text", "id"] if "id" in ds["train"].column_names else ["text"])

    # 4) Multi-hot labels (for all splits)
    ds = ds.map(dataset_to_multihot, batched=True)

    # 5) Data collator
    collator = DataCollatorWithPadding(tok)

    # 6) Model
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        num_labels=len(GOEMOTIONS_LABELS),
        problem_type="multi_label_classification",
    )
    id2label = {i: l for i, l in enumerate(GOEMOTIONS_LABELS)}
    label2id = {l: i for i, l in enumerate(GOEMOTIONS_LABELS)}
    model.config.id2label = id2label
    model.config.label2id = label2id

    # 7) Compute pos_weight from (oversampled) training labels
    #    Pull the already-mapped multi-hot labels from the HF dataset
    train_labels = np.stack(ds["train"]["labels"], axis=0).astype(np.float32)
    pos_weight   = compute_pos_weight_from_train(train_labels)

    # 8) Training args (compatible with transformers 4.56.x)
    try:
    # Some 4.56.x installs still accept save/eval strategy with "no"
        args = TrainingArguments(
            output_dir=os.path.join("artifacts", "runs"),
            per_device_train_batch_size=BATCH,
            per_device_eval_batch_size=BATCH,
            learning_rate=LR,
            num_train_epochs=EPOCHS,
            logging_steps=100,
            seed=SEED,
            report_to="none",
            save_strategy="no",       # may be rejected in some builds
            evaluation_strategy="no", # may be rejected in some builds
        )
    except TypeError:
    # Fallback: remove strategy args entirely
        args = TrainingArguments(
            output_dir=os.path.join("artifacts", "runs"),
            per_device_train_batch_size=BATCH,
            per_device_eval_batch_size=BATCH,
            learning_rate=LR,
            num_train_epochs=EPOCHS,
            logging_steps=100,
            seed=SEED,
            report_to="none",
        # no save/eval strategy args
        )

    # 9) Train
    trainer = WeightedBCETrainer(
        model=model,
        args=args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        tokenizer=tok,
        data_collator=collator,
        pos_weight=pos_weight,
    )

    trainer.train()

    # 10) Save
    model.save_pretrained(OUT_DIR)
    tok.save_pretrained(OUT_DIR)
    model.config.save_pretrained(OUT_DIR)
    print(f"Saved fine-tuned model → {OUT_DIR}")


if __name__ == "__main__":
    main()
