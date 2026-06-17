"""Lazy IndoBERT inference helper for the Streamlit app.

The fine-tuned model lives in artifacts/bert/ (created by train_bert.py).
Loaded only when the user enables the IndoBERT toggle, so the app stays light
when only the SVM is used.
"""
import os
import functools

BERT_DIR = os.path.join('artifacts', 'bert')
LABELS = ['positif', 'negatif', 'netral']


def bert_available() -> bool:
    """True if a fine-tuned IndoBERT model has been saved."""
    return os.path.isdir(BERT_DIR) and os.path.exists(
        os.path.join(BERT_DIR, 'config.json')
    )


@functools.lru_cache(maxsize=1)
def _load():
    """Load tokenizer + model once. Returns (tokenizer, model, id2label)."""
    import torch  # noqa: F401  (imported so failure surfaces here)
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained(BERT_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(BERT_DIR)
    model.eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    return tok, model, id2label


def predict(text: str):
    """Return (label, prob_dict) for one review using fine-tuned IndoBERT.

    Fed RAW text (no Sastrawi stemming) — transformers use their own tokenizer.
    """
    import torch
    tok, model, id2label = _load()
    enc = tok(str(text), truncation=True, max_length=128, return_tensors='pt')
    with torch.no_grad():
        logits = model(**enc).logits
        probs = torch.softmax(logits, dim=1)[0]
    idx = int(probs.argmax())
    label = id2label[idx]
    prob_dict = {id2label[i]: float(probs[i]) for i in range(len(probs))}
    return label, prob_dict
