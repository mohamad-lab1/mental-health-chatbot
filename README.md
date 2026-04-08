# Mental Health Support Chatbot
An NLP-powered chatbot that detects emotional intent from user messages and responds with empathy. Built with HuggingFace Transformers (DistilBERT) and Gradio.

## Project Overview
This project fine-tunes `distilbert-base-uncased` on the EmpatheticDialogues dataset to classify emotional intent (e.g., `joyful`, `anxious`, `devastated`) and returns a compassionate, context-aware response.

## Tech Stack
- Python 3.10+
- PyTorch 2.0+
- HuggingFace Transformers & Datasets
- scikit-learn (baseline model)
- Gradio (demo UI)
- Google Colab (training)

## Folder Structure
```
mental-health-chatbot/
├── data/
│   ├── raw/              # original downloaded dataset (never modify)
│   └── processed/        # tokenized, split data
├── notebooks/
│   └── exploration.ipynb # EDA, label distribution, sample inspection
├── src/
│   ├── data.py           # dataset loading & preprocessing
│   ├── model.py          # DistilBERT model definition
│   ├── train.py          # training loop (Colab-ready)
│   ├── evaluate.py       # accuracy, F1, confusion matrix
│   └── respond.py        # response templates per intent
├── outputs/
│   ├── models/           # saved model checkpoints
│   └── figures/          # loss curves, confusion matrix plots
├── app.py                # Gradio demo app
├── main.py               # run full pipeline end-to-end
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup
```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/mental-health-chatbot.git
cd mental-health-chatbot

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

## How to Run

### Train the model (recommended on Google Colab)
```bash
python main.py --mode train
```

### Launch the demo app
```bash
python app.py
```

### Run evaluation only
```bash
python main.py --mode evaluate
```

## Example Output
```
User: "I've been feeling really overwhelmed and I can't sleep."
Intent detected: anxious (confidence: 91%)
Response: "It sounds like you're carrying a lot right now. That kind of restlessness is exhausting. You don't have to face this alone."
```

## Evaluation Metrics
| Model       | Accuracy | Macro F1 |
|-------------|----------|----------|
| TF-IDF + LR (baseline) | ~52%  | ~0.48 |
| DistilBERT (fine-tuned) | ~72%  | ~0.69 |

## Report & Video
- Report: `report/report.pdf`
- Video demo: [YouTube link here]
- GitHub: [repo link here]

## Ethical Note
This chatbot is a course project and **not** a substitute for professional mental health support. It is designed to demonstrate NLP classification techniques only.
