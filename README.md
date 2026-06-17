# Sentiment Analysis of Tokopedia Product Reviews

NLP final project (COMP6885001). Classifies Indonesian e-commerce reviews into
positif / negatif / netral. Compares four models — Naive Bayes (baseline),
Logistic Regression, TF-IDF + SVM, and a fine-tuned **IndoBERT** transformer —
served as a Streamlit app.

**Team:** Ariya Saddhana Lius (2802394456), Bertrand Antonius, Richard Owen Lesmana (2802394323)

## Setup

```
pip install -r requirements.txt
```

## Dataset & Labeling

`tokopedia_product_reviews_2025-1.csv` — Tokopedia Product Reviews 2025 (Kaggle).
65,543 reviews, heavily imbalanced (positive ≫ neutral ≈ negative).

**Labeling correction:** the dataset's original labels are derived from star ratings,
which we found misclassify text sentiment (e.g. 271/291 reviews containing "cacat"
[defective] were labeled positive because the buyer still gave 5★). We therefore
re-derive labels from the **review text** using a pretrained Indonesian sentiment model,
`mdhugol/indonesia-bert-sentiment-classification`, fine-tuned on the linguist-annotated
**SmSA** corpus (IndoNLU; Wilie et al., 2020). See `model_label.py` (cached to
`labeled_reviews.csv`). This correctly reads "pengiriman cepat" (fast delivery) as
positive, which both the star labels and a lexicon approach (InSet) failed to do — InSet
assigns nonsense weights to neutral nouns. Models train on a balanced subset of these
labels (NB/SVM: 3,919/class; IndoBERT capped at 2,500/class for CPU feasibility). This is
disclosed as a weak-supervision relabeling step; metrics are reported on the relabeled task.

## Run

```
python train_model.py     # train NB + Logistic Regression + SVM (fast) → artifacts/model.pkl, products.parquet, metrics.json
python train_bert.py       # fine-tune IndoBERT (slow on CPU, ~50-60 min) → artifacts/bert/, bert_metrics.json
streamlit run app.py       # launch the web app
python test_app.py         # sanity checks (also: python test_lexicon.py)
```

`train_bert.py` is optional: the app runs on SVM alone and shows IndoBERT in the
comparison + a toggle only once it has been trained.

## Models & Results (SmSA-relabeled, balanced test set)

| Model | Accuracy | F1 |
|-------|----------|-----|
| Naive Bayes (baseline) | 0.75 | 0.74 |
| Logistic Regression | 0.77 | 0.77 |
| TF-IDF + SVM | 0.77 | 0.77 |
| IndoBERT (fine-tuned) | **0.91** | **0.91** |

IndoBERT wins decisively — it captures context and negation that TF-IDF cannot. With
text-based labels, all sentiment now classifies correctly: "pengiriman cepat" → positive,
"barang cacat"/"pengiriman lambat" → negative (each at 100% confidence) — which the
star-based labels prevented.

## Features

- **Cek Review** — classify a single typed review with a confidence %; toggle SVM vs IndoBERT.
- **Cari Produk** — search a keyword; products ranked by model % positive sentiment.
- **Performa Model** — Naive Bayes vs Logistic Regression vs SVM vs IndoBERT metrics and confusion matrices.
