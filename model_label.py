"""Relabel reviews using a pretrained Indonesian sentiment model (SmSA-trained).

Replaces the InSet lexicon labeler, which mislabeled neutral nouns ("pengiriman"
had weight -5). This model (mdhugol/indonesia-bert-sentiment-classification) was
fine-tuned on SmSA — a corpus hand-annotated by Indonesian linguists — so it reads
text sentiment correctly ("pengiriman cepat" -> positive).

Run: python model_label.py
Produces: labeled_reviews.csv  (review_text, model_label)  — cached so the slow
BERT labeling of all 65k reviews happens only ONCE.

Reference: mdhugol/indonesia-bert-sentiment-classification (IndoNLU SmSA, Wilie et al. 2020)
"""
import os
import pandas as pd

CSV = 'tokopedia_product_reviews_2025-1.csv'
CACHE = 'labeled_reviews.csv'
MODEL_NAME = 'mdhugol/indonesia-bert-sentiment-classification'
# This model's label ids -> our Indonesian sentiment names.
_ID2SENT = {'LABEL_0': 'positif', 'LABEL_1': 'netral', 'LABEL_2': 'negatif'}


def relabel_all(force: bool = False) -> pd.DataFrame:
    """Label every review with the pretrained model; cache to CACHE. Returns the df."""
    if os.path.exists(CACHE) and not force:
        print(f"Loading cached labels from {CACHE}...")
        return pd.read_csv(CACHE)

    from transformers import pipeline
    print(f"Loading {MODEL_NAME} ...")
    clf = pipeline('sentiment-analysis', model=MODEL_NAME,
                   truncation=True, max_length=128, batch_size=32)

    df = pd.read_csv(CSV)
    texts = df['review_text'].astype(str).tolist()
    print(f"Labeling {len(texts)} reviews (batched, ~50 min on CPU)...")
    preds = clf(texts)
    df['model_label'] = [_ID2SENT.get(p['label'], 'netral') for p in preds]

    out = df[['review_text', 'model_label']].copy()
    out.to_csv(CACHE, index=False)
    print(f"Saved {CACHE} ({len(out)} rows)")
    print("Label distribution:", dict(out['model_label'].value_counts()))
    return out


if __name__ == '__main__':
    relabel_all(force=True)
