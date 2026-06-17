"""Fine-tune IndoBERT on the balanced Tokopedia reviews and save the model + metrics.

Run: python train_bert.py
Produces:
  artifacts/bert/           (fine-tuned model + tokenizer)
  artifacts/bert_metrics.json   (accuracy/precision/recall/f1 + confusion matrix)

CPU-only friendly: small batch, 3 epochs over ~2,394 reviews (~20-45 min on CPU).
Uses the SAME balanced split logic as train_model.py so the comparison is fair.
NOTE: IndoBERT is fed RAW review text (no Sastrawi stemming) — transformers have their
own subword tokenizer and benefit from the original text, unlike TF-IDF.
"""
import os
import json
import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)
from datasets import Dataset
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, DataCollatorWithPadding,
)
from lexicon_label import lexicon_label

CSV = 'tokopedia_product_reviews_2025-1.csv'
ARTIFACT_DIR = 'artifacts'
# 'model' = SmSA pretrained-model labels (default, best), 'lexicon' = InSet, 'stars' = original
LABEL_SOURCE = 'model'
LABELED_CACHE = 'labeled_reviews.csv'  # produced by model_label.py
MAX_PER_CLASS = 2500  # cap per class to keep CPU fine-tuning feasible
BERT_DIR = os.path.join(ARTIFACT_DIR, 'bert')
MODEL_NAME = 'indobenchmark/indobert-base-p1'
LABELS = ['positif', 'negatif', 'netral']
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}
LABEL_MAP = {'positive': 'positif', 'negative': 'negatif', 'neutral': 'netral'}

os.makedirs(BERT_DIR, exist_ok=True)
torch.manual_seed(42)

print("Loading + balancing dataset (same split as train_model.py)...")
raw = pd.read_csv(CSV)
if LABEL_SOURCE == 'model':
    print(f"Using SmSA model labels from {LABELED_CACHE}...")
    labeled = pd.read_csv(LABELED_CACHE)
    assert len(labeled) == len(raw), "labeled_reviews.csv row count != dataset"
    raw['work_label'] = labeled['model_label'].values
elif LABEL_SOURCE == 'lexicon':
    print("Relabeling from review text via InSet lexicon...")
    raw['work_label'] = raw['review_text'].apply(lexicon_label)
else:
    raw['work_label'] = raw['sentiment_label'].map(LABEL_MAP)
pos = raw[raw['work_label'] == 'positif']
neg = raw[raw['work_label'] == 'negatif']
neu = raw[raw['work_label'] == 'netral']
min_size = min(len(pos), len(neg), len(neu), MAX_PER_CLASS)
df = pd.concat([
    pos.sample(n=min_size, random_state=42),
    neg.sample(n=min_size, random_state=42),
    neu.sample(n=min_size, random_state=42),
]).sample(frac=1, random_state=42).reset_index(drop=True)
df['sentiment'] = df['work_label']
df['label'] = df['sentiment'].map(LABEL2ID)
df['text'] = df['review_text'].astype(str)
print(f"Balanced dataset: {len(df)} reviews  (label source: {LABEL_SOURCE}, "
      f"max {MAX_PER_CLASS}/class)")

X_train, X_test = train_test_split(
    df, test_size=0.2, random_state=42, stratify=df['label']
)
print(f"Train: {len(X_train)}  Test: {len(X_test)}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def to_ds(frame):
    ds = Dataset.from_pandas(frame[['text', 'label']], preserve_index=False)
    return ds.map(lambda b: tokenizer(b['text'], truncation=True, max_length=128),
                  batched=True)


train_ds = to_ds(X_train)
test_ds = to_ds(X_test)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID,
)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        'accuracy': accuracy_score(labels, preds),
        'f1': f1_score(labels, preds, average='weighted', zero_division=0),
    }


args = TrainingArguments(
    output_dir=os.path.join(ARTIFACT_DIR, 'bert_ckpt'),
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=16,
    learning_rate=2e-5,
    weight_decay=0.01,
    logging_steps=50,
    eval_strategy='epoch',
    save_strategy='no',
    report_to='none',
    seed=42,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=test_ds,
    processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=compute_metrics,
)

print("Fine-tuning IndoBERT (CPU, be patient ~20-45 min)...")
trainer.train()

print("Evaluating on test set...")
pred_out = trainer.predict(test_ds)
y_pred = np.argmax(pred_out.predictions, axis=1)
y_true = pred_out.label_ids
pred_labels = [ID2LABEL[i] for i in y_pred]
true_labels = [ID2LABEL[i] for i in y_true]

cm = confusion_matrix(true_labels, pred_labels, labels=LABELS)
metrics = {
    'name': 'IndoBERT (fine-tuned)',
    'accuracy': float(accuracy_score(true_labels, pred_labels)),
    'precision': float(precision_score(true_labels, pred_labels, average='weighted', zero_division=0)),
    'recall': float(recall_score(true_labels, pred_labels, average='weighted', zero_division=0)),
    'f1': float(f1_score(true_labels, pred_labels, average='weighted', zero_division=0)),
    'confusion_matrix': cm.tolist(),
    'labels': LABELS,
}
print(f"IndoBERT: acc={metrics['accuracy']:.4f}  f1={metrics['f1']:.4f}")

# Save to a fresh temp dir first, then atomically swap into place. This avoids the
# Windows file-lock error (os error 1224) that occurs if the app has the existing
# model memory-mapped while we try to overwrite it.
print("Saving fine-tuned model...")
import shutil
tmp_dir = BERT_DIR + '_tmp'
if os.path.exists(tmp_dir):
    shutil.rmtree(tmp_dir, ignore_errors=True)
os.makedirs(tmp_dir, exist_ok=True)
trainer.save_model(tmp_dir)
tokenizer.save_pretrained(tmp_dir)

# Swap: remove old, rename temp -> final. If the old dir is locked, tell the user.
try:
    if os.path.exists(BERT_DIR):
        shutil.rmtree(BERT_DIR)
    os.rename(tmp_dir, BERT_DIR)
except OSError as e:
    raise OSError(
        f"Could not replace {BERT_DIR} (is the Streamlit app running and holding the "
        f"model open? Stop it, then run: move {tmp_dir} {BERT_DIR}). Original error: {e}"
    )

# Metrics written only after a successful model save so the two stay consistent.
with open(os.path.join(ARTIFACT_DIR, 'bert_metrics.json'), 'w', encoding='utf-8') as f:
    json.dump(metrics, f, indent=2)
print(f"\n[DONE] Saved to {BERT_DIR} and bert_metrics.json")
