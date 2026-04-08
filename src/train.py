"""
train.py — Training loop for the mental health chatbot classifier.
Covers: gradient descent, backpropagation, AdamW optimizer, loss curves.
Colab-ready: saves checkpoints to outputs/models/
"""

import os
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from tqdm import tqdm

LEARNING_RATE = 2e-5
EPOCHS = 4
CHECKPOINT_DIR = "outputs/models"
FIGURES_DIR = "outputs/figures"

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)


# ── One epoch ─────────────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, criterion, device):
    """
    One full pass over the training data.
    - optimizer.zero_grad()   : clear old gradients
    - loss.backward()         : backpropagation — compute gradients
    - optimizer.step()        : gradient descent — update weights
    """
    model.train()
    total_loss, correct, total = 0, 0, 0

    for batch in tqdm(loader, desc="Training", leave=False):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["label"].to(device)

        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)
        loss   = criterion(logits, labels)

        loss.backward()       # backpropagation
        optimizer.step()      # gradient descent step

        total_loss += loss.item()
        preds = logits.argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)

    return total_loss / len(loader), correct / total


def eval_epoch(model, loader, criterion, device):
    """Evaluate on validation set — no gradient computation."""
    model.eval()
    total_loss, correct, total = 0, 0, 0

    with torch.no_grad():
        for batch in tqdm(loader, desc="Validating", leave=False):
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["label"].to(device)

            logits = model(input_ids, attention_mask)
            loss   = criterion(logits, labels)

            total_loss += loss.item()
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)

    return total_loss / len(loader), correct / total


# ── Loss curve plot ────────────────────────────────────────────────────────────

def plot_loss_curves(train_losses, val_losses, train_accs, val_accs):
    """Save loss and accuracy curves — required for the report."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(train_losses, label="Train loss", marker="o")
    ax1.plot(val_losses,   label="Val loss",   marker="o")
    ax1.set_title("Loss curve")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-entropy loss")
    ax1.legend()

    ax2.plot(train_accs, label="Train accuracy", marker="o")
    ax2.plot(val_accs,   label="Val accuracy",   marker="o")
    ax2.set_title("Accuracy curve")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "loss_curves.png")
    plt.savefig(path, dpi=150)
    print(f"Loss curves saved to {path}")


# ── Main train function ────────────────────────────────────────────────────────

def train(model, train_loader, val_loader, device, epochs=EPOCHS):
    """
    Full training loop with:
    - CrossEntropyLoss (standard for multi-class classification)
    - AdamW optimizer (Adam + weight decay, standard for transformers)
    - Best model checkpoint saving
    - Loss curve generation
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    train_losses, val_losses = [], []
    train_accs,   val_accs   = [], []
    best_val_acc = 0.0

    for epoch in range(1, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}")

        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss,   val_acc   = eval_epoch(model, val_loader, criterion, device)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(f"  Train loss: {train_loss:.4f} | Train acc: {train_acc:.4f}")
        print(f"  Val   loss: {val_loss:.4f} | Val   acc: {val_acc:.4f}")

        # Save best checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            checkpoint_path = os.path.join(CHECKPOINT_DIR, "best_model.pt")
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  New best model saved (val acc: {val_acc:.4f})")

    plot_loss_curves(train_losses, val_losses, train_accs, val_accs)
    print(f"\nTraining complete. Best val accuracy: {best_val_acc:.4f}")
    return model
