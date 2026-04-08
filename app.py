"""
app.py — Gradio demo for the Mental Health Support Chatbot.
Run with: python app.py
This is what you record for the 2-minute video demo.
"""

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from src.model import MentalHealthClassifier
from src.respond import get_response, get_confidence_label
from src.data import normalize_text

try:
    import gradio as gr
except ImportError:
    raise ImportError("Run: pip install gradio")

CHECKPOINT_PATH = "outputs/models/best_model.pt"
MODEL_NAME      = "distilbert-base-uncased"
MAX_LEN         = 128

# ── Load model once at startup ─────────────────────────────────────────────────

# Label map — must match what was used during training
# Update this if your dataset has different labels
LABEL_MAP = {
    "afraid": 0, "angry": 1, "annoyed": 2, "anticipating": 3,
    "anxious": 4, "apprehensive": 5, "ashamed": 6, "caring": 7,
    "confident": 8, "content": 9, "devastated": 10, "disappointed": 11,
    "disgusted": 12, "embarrassed": 13, "excited": 14, "faithful": 15,
    "furious": 16, "grateful": 17, "guilty": 18, "hopeful": 19,
    "impressed": 20, "jealous": 21, "joyful": 22, "lonely": 23,
    "nostalgic": 24, "prepared": 25, "proud": 26, "sad": 27,
    "sentimental": 28, "surprised": 29, "terrified": 30, "trusting": 31,
}
ID2LABEL = {v: k for k, v in LABEL_MAP.items()}
NUM_LABELS = len(LABEL_MAP)

device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model     = MentalHealthClassifier(num_labels=NUM_LABELS)

try:
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    print(f"Loaded checkpoint from {CHECKPOINT_PATH}")
except FileNotFoundError:
    print(f"[WARNING] No checkpoint found at {CHECKPOINT_PATH}.")
    print("Run 'python main.py --mode train' first, then relaunch app.py.")

model = model.to(device)
model.eval()


# ── Inference ──────────────────────────────────────────────────────────────────

def predict(text: str):
    """Run inference and return (emotion, confidence, top-3 emotions)."""
    text = normalize_text(text)
    encoding = tokenizer(
        text,
        max_length=MAX_LEN,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    input_ids      = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():
        logits = model(input_ids, attention_mask)
        probs  = F.softmax(logits, dim=-1).squeeze(0)

    top3 = torch.topk(probs, k=3)
    top3_emotions = [
        (ID2LABEL[idx.item()], round(prob.item() * 100, 1))
        for idx, prob in zip(top3.indices, top3.values)
    ]

    top_emotion    = top3_emotions[0][0]
    top_confidence = top3_emotions[0][1] / 100.0

    return top_emotion, top_confidence, top3_emotions


# ── Gradio handler ─────────────────────────────────────────────────────────────

def chat(message: str, history):
    if not message.strip():
        return history, history

    emotion, confidence, top3 = predict(message)
    response = get_response(emotion)
    conf_label = get_confidence_label(confidence)

    # Build the chatbot reply with a subtle emotion tag
    top3_str = " · ".join([f"{e} ({p}%)" for e, p in top3])
    bot_reply = (
        f"{response}\n\n"
        f"---\n"
        f"*Detected intent: **{emotion}** ({confidence*100:.0f}% confidence — {conf_label})*\n"
        f"*Top-3: {top3_str}*"
    )

    history.append((message, bot_reply))
    return history, history


# ── Build Gradio UI ────────────────────────────────────────────────────────────

with gr.Blocks(title="Mental Health Support Chatbot") as demo:
    gr.Markdown("""
    # Mental Health Support Chatbot
    Share how you're feeling and the chatbot will respond with empathy.
    Powered by a fine-tuned DistilBERT model trained on the EmpatheticDialogues dataset.

    > **Note:** This is a university course project and is not a substitute for professional mental health support.
    """)

    chatbot = gr.Chatbot(label="Conversation", height=420)
    state   = gr.State([])

    with gr.Row():
        msg = gr.Textbox(
            placeholder="How are you feeling today? Type here...",
            label="Your message",
            scale=4,
        )
        send = gr.Button("Send", scale=1)

    gr.Examples(
        examples=[
            ["I've been feeling really overwhelmed lately and I can't sleep."],
            ["I just got promoted at work! I'm so excited!"],
            ["My best friend moved away and I feel so alone."],
            ["I'm terrified about my exam results tomorrow."],
            ["I feel so guilty about what happened yesterday."],
        ],
        inputs=msg,
    )

    send.click(chat, inputs=[msg, state], outputs=[chatbot, state])
    msg.submit(chat, inputs=[msg, state], outputs=[chatbot, state])

if __name__ == "__main__":
    demo.launch(share=True)  # share=True gives a public URL — great for the demo video
