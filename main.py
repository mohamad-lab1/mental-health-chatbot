"""
main.py — Entry point for the mental health chatbot project.
Runs the full pipeline: data loading → baseline → training → evaluation.

Usage:
    python main.py --mode train       # train the model
    python main.py --mode evaluate    # evaluate a saved checkpoint
    python main.py --mode baseline    # run only the TF-IDF baseline
    python main.py --mode all         # run everything (default)
"""

import argparse
import torch

from src.data import load_data
from src.model import build_model
from src.train import train
from src.evaluate import evaluate_model, run_baseline, print_comparison

SEED = 42
torch.manual_seed(SEED)

CHECKPOINT_PATH = "outputs/models/best_model.pt"


def get_device():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    return device


def main(mode: str):
    device = get_device()

    print("\n[1/4] Loading data...")
    train_loader, val_loader, test_loader, label_map, tokenizer = load_data()
    num_labels = len(label_map)

    baseline_acc, baseline_f1 = None, None
    bert_acc, bert_f1         = None, None

    if mode in ("baseline", "all"):
        print("\n[2/4] Running TF-IDF baseline...")
        baseline_acc, baseline_f1 = run_baseline(train_loader, test_loader, label_map)

    if mode in ("train", "all"):
        print("\n[3/4] Training DistilBERT...")
        model = build_model(num_labels, device)
        model = train(model, train_loader, val_loader, device)

    if mode in ("evaluate", "all"):
        print("\n[4/4] Evaluating on test set...")
        model = build_model(num_labels, device)
        model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
        bert_acc, bert_f1 = evaluate_model(model, test_loader, device, label_map)

    if baseline_acc is not None and bert_acc is not None:
        print_comparison(baseline_acc, baseline_f1, bert_acc, bert_f1)

    print("\nDone. Check outputs/ for saved model, figures, and metrics.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mental Health Chatbot Pipeline")
    parser.add_argument(
        "--mode",
        choices=["train", "evaluate", "baseline", "all"],
        default="all",
        help="Which part of the pipeline to run.",
    )
    args = parser.parse_args()
    main(args.mode)
