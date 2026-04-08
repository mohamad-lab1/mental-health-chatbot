"""
evaluate.py — Full evaluation: accuracy, macro F1, confusion matrix.
Also runs the TF-IDF + Logistic Regression baseline for comparison.
Covers: classification metrics, baseline comparison (required for report).
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from tqdm import tqdm

FIGURES_DIR = "outputs/figures"
os.makedirs(FIGURES_DIR, exist_ok=True)


# ── DistilBERT evaluation ──────────────────────────────────────────────────────

def evaluate_model(model, test_loader, device, label_map):
    """
    Run inference on test set and compute:
    - Accuracy
    - Macro F1 (weighted equally across classes — important for imbalanced data)
    - Per-class classification report
    - Confusion matrix
    """
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["label"].to(device)

            logits = model(input_ids, attention_mask)
            preds  = logits.argmax(dim=-1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    acc      = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")

    id2label = {v: k for k, v in label_map.items()}
    target_names = [id2label[i] for i in range(len(label_map))]

    print("\n── DistilBERT Results ──────────────────────────")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Macro F1:  {macro_f1:.4f}")
    print("\nPer-class report:")
    print(classification_report(all_labels, all_preds, target_names=target_names))

    _plot_confusion_matrix(all_labels, all_preds, target_names, "distilbert_confusion_matrix")

    return acc, macro_f1


def _plot_confusion_matrix(labels, preds, class_names, filename):
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(16, 14))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        xticklabels=class_names,
        yticklabels=class_names,
        cmap="Blues",
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion matrix")
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, f"{filename}.png")
    plt.savefig(path, dpi=150)
    print(f"Confusion matrix saved to {path}")


# ── TF-IDF baseline ────────────────────────────────────────────────────────────

def run_baseline(train_loader, test_loader, label_map):
    """
    TF-IDF + Logistic Regression baseline.
    Shows the progression from classical NLP → transformers in the report.
    """
    print("\n── Baseline: TF-IDF + Logistic Regression ──────")

    def extract(loader):
        texts, labels = [], []
        for batch in loader:
            # Decode token ids back to strings (approximate — good enough for baseline)
            for ids, label in zip(batch["input_ids"], batch["label"]):
                texts.append(" ".join([str(i.item()) for i in ids]))
                labels.append(label.item())
        return texts, labels

    train_texts, train_labels = extract(train_loader)
    test_texts,  test_labels  = extract(test_loader)

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=10000)),
        ("clf",   LogisticRegression(max_iter=500, random_state=42)),
    ])

    pipeline.fit(train_texts, train_labels)
    preds = pipeline.predict(test_texts)

    acc      = accuracy_score(test_labels, preds)
    macro_f1 = f1_score(test_labels, preds, average="macro")

    print(f"Baseline Accuracy: {acc:.4f}")
    print(f"Baseline Macro F1: {macro_f1:.4f}")

    return acc, macro_f1


# ── Summary table ──────────────────────────────────────────────────────────────

def print_comparison(baseline_acc, baseline_f1, bert_acc, bert_f1):
    print("\n── Model Comparison (for report) ───────────────")
    print(f"{'Model':<30} {'Accuracy':>10} {'Macro F1':>10}")
    print("-" * 52)
    print(f"{'TF-IDF + Logistic Regression':<30} {baseline_acc:>10.4f} {baseline_f1:>10.4f}")
    print(f"{'DistilBERT (fine-tuned)':<30} {bert_acc:>10.4f} {bert_f1:>10.4f}")
    improvement = (bert_f1 - baseline_f1) / baseline_f1 * 100
    print(f"\nDistilBERT improved macro F1 by {improvement:.1f}% over the baseline.")
