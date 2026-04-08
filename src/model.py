"""
model.py — DistilBERT fine-tuned for emotion/intent classification.
Architecture: DistilBERT encoder → dropout → linear classifier head.
Covers: transformer architecture, attention mechanisms (via DistilBERT internals).
"""

import torch
import torch.nn as nn
from transformers import AutoModel

MODEL_NAME = "distilbert-base-uncased"


class MentalHealthClassifier(nn.Module):
    """
    DistilBERT-based sequence classifier.

    Architecture:
        Input tokens
            ↓
        DistilBERT (6 transformer layers, each with multi-head self-attention)
            ↓
        [CLS] token representation  (hidden_size = 768)
            ↓
        Dropout (regularization, reduces overfitting)
            ↓
        Linear layer  (768 → num_labels)
            ↓
        Logits (raw scores per class)

    During training: CrossEntropyLoss + backpropagation + AdamW optimizer
    During inference: softmax → predicted emotion class
    """

    def __init__(self, num_labels: int, dropout: float = 0.3):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(MODEL_NAME)
        hidden_size = self.encoder.config.hidden_size  # 768

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids, attention_mask):
        """
        Forward pass through the network.

        Args:
            input_ids:      (batch, seq_len) — tokenized input
            attention_mask: (batch, seq_len) — 1 for real tokens, 0 for padding

        Returns:
            logits: (batch, num_labels)
        """
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        # Take the [CLS] token (index 0) as the sentence representation
        cls_output = outputs.last_hidden_state[:, 0, :]
        dropped = self.dropout(cls_output)
        logits = self.classifier(dropped)
        return logits


def build_model(num_labels: int, device: torch.device) -> MentalHealthClassifier:
    """Instantiate the model and move it to the target device."""
    model = MentalHealthClassifier(num_labels=num_labels)
    model = model.to(device)
    print(f"Model loaded: {MODEL_NAME} → {num_labels} classes on {device}")
    return model


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(num_labels=32, device=device)
    print(model)

    # Quick shape check
    dummy_ids  = torch.randint(0, 1000, (2, 128)).to(device)
    dummy_mask = torch.ones(2, 128, dtype=torch.long).to(device)
    logits = model(dummy_ids, dummy_mask)
    print("Output logits shape:", logits.shape)  # expect (2, 32)
