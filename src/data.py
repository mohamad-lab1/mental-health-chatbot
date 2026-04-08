"""
data.py — Load and preprocess the EmpatheticDialogues dataset.
Covers: text normalization, tokenization, train/val/test splitting.
"""

import re
import random
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import Dataset, DataLoader
import torch

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 128
BATCH_SIZE = 16


# ── Label helpers ──────────────────────────────────────────────────────────────

def get_label_map(dataset):
    """Build a consistent emotion → int mapping from the dataset."""
    emotions = sorted(set(dataset["train"]["context"]))
    return {emotion: idx for idx, emotion in enumerate(emotions)}


# ── Text normalization ─────────────────────────────────────────────────────────

def normalize_text(text: str) -> str:
    """
    Basic text normalization:
    - Lowercase
    - Remove special characters (keep punctuation for sentiment)
    - Strip extra whitespace
    """
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\.,!?'\"]+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ── PyTorch Dataset ────────────────────────────────────────────────────────────

class EmpatheticDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=MAX_LEN):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


# ── Main loader ────────────────────────────────────────────────────────────────

def load_data(batch_size=BATCH_SIZE):
    """
    Load EmpatheticDialogues, normalize text, split 80/10/10,
    and return DataLoaders + label map.

    IMPORTANT: We build label_map ONLY from train split to avoid data leakage.
    """
    print("Loading EmpatheticDialogues dataset...")
    raw = load_dataset("empathetic_dialogues")

    # Build label map from train only
    label_map = get_label_map(raw)
    num_labels = len(label_map)
    print(f"  Found {num_labels} emotion classes.")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def prepare_split(split):
        texts, labels = [], []
        for item in raw[split]:
            emotion = item["context"]
            utterance = item["utterance"]
            if emotion not in label_map:
                continue
            texts.append(normalize_text(utterance))
            labels.append(label_map[emotion])
        return texts, labels

    train_texts, train_labels = prepare_split("train")
    val_texts,   val_labels   = prepare_split("validation")
    test_texts,  test_labels  = prepare_split("test")

    print(f"  Train: {len(train_texts)} | Val: {len(val_texts)} | Test: {len(test_texts)}")

    train_ds = EmpatheticDataset(train_texts, train_labels, tokenizer)
    val_ds   = EmpatheticDataset(val_texts,   val_labels,   tokenizer)
    test_ds  = EmpatheticDataset(test_texts,  test_labels,  tokenizer)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size)

    return train_loader, val_loader, test_loader, label_map, tokenizer


if __name__ == "__main__":
    train_loader, val_loader, test_loader, label_map, tokenizer = load_data()
    batch = next(iter(train_loader))
    print("Sample batch keys:", batch.keys())
    print("input_ids shape:", batch["input_ids"].shape)
    print("First 5 labels:", batch["label"][:5].tolist())
