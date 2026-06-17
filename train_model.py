"""Train sentiment models ONCE and save artifacts for the Streamlit app.

Run: python train_model.py
Produces: artifacts/model.pkl, artifacts/products.parquet, artifacts/metrics.json
"""
import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)

from preprocess import preprocess
from lexicon_label import lexicon_label

CSV = 'tokopedia_product_reviews_2025-1.csv'
ARTIFACT_DIR = 'artifacts'
# 'model' = SmSA pretrained-model labels (default, best), 'lexicon' = InSet, 'stars' = original
LABEL_SOURCE = 'model'
LABELED_CACHE = 'labeled_reviews.csv'  # produced by model_label.py
LABELS = ['positif', 'negatif', 'netral']
LABEL_MAP = {'positive': 'positif', 'negative': 'negatif', 'neutral': 'netral'}

os.makedirs(ARTIFACT_DIR, exist_ok=True)

print("Loading dataset...")
raw_df = pd.read_csv(CSV)

# Determine the working label.
if LABEL_SOURCE == 'model':
    print(f"Using SmSA model labels from {LABELED_CACHE}...")
    labeled = pd.read_csv(LABELED_CACHE)
    # Cache is row-aligned with the raw CSV (same order, same length).
    assert len(labeled) == len(raw_df), "labeled_reviews.csv row count != dataset"
    raw_df['work_label'] = labeled['model_label'].values
elif LABEL_SOURCE == 'lexicon':
    print("Relabeling from review text via InSet lexicon...")
    raw_df['work_label'] = raw_df['review_text'].apply(lexicon_label)
else:
    raw_df['work_label'] = raw_df['sentiment_label'].map(LABEL_MAP)

# --- Balance to smallest class ---
pos = raw_df[raw_df['work_label'] == 'positif']
neg = raw_df[raw_df['work_label'] == 'negatif']
neu = raw_df[raw_df['work_label'] == 'netral']
min_size = min(len(pos), len(neg), len(neu))
df = pd.concat([
    pos.sample(n=min_size, random_state=42),
    neg.sample(n=min_size, random_state=42),
    neu.sample(n=min_size, random_state=42),
]).sample(frac=1, random_state=42).reset_index(drop=True)

df['sentiment'] = df['work_label']
print(f"Balanced dataset: {len(df)} reviews  (label source: {LABEL_SOURCE})")
print("Label distribution:", dict(df['sentiment'].value_counts()))

print("Preprocessing (Sastrawi stemming, may take a minute)...")
df['review_clean'] = df['review_text'].apply(preprocess)

X_train, X_test, y_train, y_test = train_test_split(
    df['review_clean'], df['sentiment'],
    test_size=0.2, random_state=42, stratify=df['sentiment']
)


def metrics_for(model, name):
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    cm = confusion_matrix(y_test, pred, labels=LABELS)
    print(f"  {name}: acc={accuracy_score(y_test, pred):.4f} "
          f"f1={f1_score(y_test, pred, average='weighted', zero_division=0):.4f}")
    return {
        'name': name,
        'accuracy': accuracy_score(y_test, pred),
        'precision': precision_score(y_test, pred, average='weighted', zero_division=0),
        'recall': recall_score(y_test, pred, average='weighted', zero_division=0),
        'f1': f1_score(y_test, pred, average='weighted', zero_division=0),
        'confusion_matrix': cm.tolist(),
    }


print("Training models...")
# Naive Bayes baseline
nb_pipe = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
    ('clf', MultinomialNB()),
])
nb_metrics = metrics_for(nb_pipe, 'Naive Bayes')

# Logistic Regression — classic linear baseline with built-in predict_proba
logreg_pipe = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
    ('clf', LogisticRegression(max_iter=1000, random_state=42)),
])
logreg_metrics = metrics_for(logreg_pipe, 'Logistic Regression')

# SVM, calibrated so we get predict_proba for the confidence display
svm_pipe = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
    ('clf', CalibratedClassifierCV(LinearSVC(C=1.0, max_iter=2000, random_state=42), cv=3)),
])
svm_metrics = metrics_for(svm_pipe, 'SVM (LinearSVC, calibrated)')

metrics = {
    'labels': LABELS,
    'n_train': int(X_train.shape[0]),
    'n_test': int(X_test.shape[0]),
    'n_total_balanced': int(len(df)),
    'naive_bayes': nb_metrics,
    'logistic_regression': logreg_metrics,
    'svm': svm_metrics,
    'winner': max(
        [('Naive Bayes', nb_metrics['f1']), ('Logistic Regression', logreg_metrics['f1']),
         ('SVM', svm_metrics['f1'])],
        key=lambda t: t[1],
    )[0],
}
with open(os.path.join(ARTIFACT_DIR, 'metrics.json'), 'w', encoding='utf-8') as f:
    json.dump(metrics, f, indent=2)
print(f"Saved metrics.json (winner: {metrics['winner']})")

# Save the SVM pipeline as THE deployed model
joblib.dump(svm_pipe, os.path.join(ARTIFACT_DIR, 'model.pkl'))
print("Saved model.pkl")

# --- Precompute predicted sentiment for ALL reviews (for the product search tab) ---
print("Preprocessing full dataset for product search (this is the slow part)...")
full = raw_df.copy()
full['review_clean'] = full['review_text'].apply(preprocess)
print("Predicting sentiment for all reviews...")
full['predicted_sentiment'] = svm_pipe.predict(full['review_clean'])

cols = ['product_id', 'product_name', 'shop_id', 'product_url',
        'rating', 'review_text', 'predicted_sentiment']
cols = [c for c in cols if c in full.columns]
full[cols].to_parquet(os.path.join(ARTIFACT_DIR, 'products.parquet'), index=False)
print(f"Saved products.parquet ({len(full)} reviews)")
print("\n[DONE] Artifacts ready. Run: streamlit run app.py")
