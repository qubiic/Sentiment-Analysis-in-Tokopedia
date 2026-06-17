"""Streamlit app: Sentiment Analysis of Tokopedia Product Reviews.

Run: streamlit run app.py   (requires artifacts/ from train_model.py)
"""
import os
import json
import joblib
import pandas as pd
import numpy as np
import streamlit as st

from preprocess import preprocess

ARTIFACT_DIR = 'artifacts'
LABELS = ['positif', 'negatif', 'netral']
COLORS = {'positif': '#27ae60', 'negatif': '#e74c3c', 'netral': '#3498db'}
EMOJI = {'positif': '🟢', 'negatif': '🔴', 'netral': '🔵'}

st.set_page_config(page_title="Sentimen Review Tokopedia", page_icon="🛒", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(os.path.join(ARTIFACT_DIR, 'model.pkl'))


@st.cache_data
def load_products():
    return pd.read_parquet(os.path.join(ARTIFACT_DIR, 'products.parquet'))


@st.cache_data
def load_metrics():
    with open(os.path.join(ARTIFACT_DIR, 'metrics.json'), encoding='utf-8') as f:
        return json.load(f)


@st.cache_data
def load_bert_metrics():
    """IndoBERT metrics if train_bert.py has been run, else None."""
    path = os.path.join(ARTIFACT_DIR, 'bert_metrics.json')
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def rank_products(keyword: str, min_reviews: int = 3) -> pd.DataFrame:
    """Return products whose name contains ALL words in `keyword` (any order,
    case-insensitive), ranked by % positive desc."""
    df = load_products()
    names = df['product_name'].fillna('').str.lower()
    words = [w for w in str(keyword).lower().split() if w]
    if not words:
        return df.iloc[0:0].assign(pos_pct=[], n=[])  # empty frame
    mask = pd.Series(True, index=df.index)
    for w in words:
        # regex=False → treat each word as a literal substring (safe for (), +, etc.)
        mask &= names.str.contains(w, regex=False)
    m = df[mask]
    if m.empty:
        return m.assign(pos_pct=[], n=[])  # empty frame
    grp = m.groupby('product_id')
    out = grp.agg(
        product_name=('product_name', 'first'),
        shop_id=('shop_id', 'first'),
        product_url=('product_url', 'first'),
        avg_rating=('rating', 'mean'),
        n=('review_text', 'size'),
        n_pos=('predicted_sentiment', lambda s: (s == 'positif').sum()),
    ).reset_index()
    out['pos_pct'] = (out['n_pos'] / out['n'] * 100).round(1)
    out = out[out['n'] >= min_reviews]
    return out.sort_values('pos_pct', ascending=False).reset_index(drop=True)


def _ensure_artifacts():
    if not os.path.exists(os.path.join(ARTIFACT_DIR, 'model.pkl')):
        st.error("Artifacts belum ada. Jalankan dulu: `python train_model.py`")
        st.stop()


def _show_prediction(label, prob_dict):
    conf = prob_dict[label] * 100
    st.markdown(f"### {EMOJI[label]} **{label.upper()}**  —  keyakinan {conf:.1f}%")
    prob_df = pd.DataFrame(
        {'sentimen': list(prob_dict.keys()), 'probabilitas': list(prob_dict.values())}
    ).set_index('sentimen')
    st.bar_chart(prob_df)


def tab_single_review():
    import bert_infer
    st.subheader("📝 Cek Sentimen Satu Review")
    use_bert = False
    if bert_infer.bert_available():
        use_bert = st.toggle("Gunakan IndoBERT (lebih akurat, sedikit lebih lambat)",
                             value=False)
    text = st.text_area("Tulis atau tempel review:", height=120,
                        placeholder="contoh: barang bagus pengiriman cepat seller ramah")
    if st.button("Analisis", type="primary"):
        if not text or not text.strip():
            st.warning("Silakan masukkan review terlebih dahulu.")
            return
        if use_bert:
            with st.spinner("IndoBERT sedang menganalisis..."):
                label, prob_dict = bert_infer.predict(text)
            st.caption("Model: IndoBERT (fine-tuned)")
        else:
            model = load_model()
            proba = model.predict_proba([preprocess(text)])[0]
            classes = list(model.classes_)
            prob_dict = {classes[i]: float(proba[i]) for i in range(len(classes))}
            label = max(prob_dict, key=prob_dict.get)
            st.caption("Model: SVM (TF-IDF)")
        _show_prediction(label, prob_dict)


def _sentiment_dashboard(sub: pd.DataFrame):
    counts = sub['predicted_sentiment'].value_counts()
    total = len(sub)
    cols = st.columns(3)
    for col, lab in zip(cols, LABELS):
        pct = counts.get(lab, 0) / total * 100 if total else 0
        col.metric(f"{EMOJI[lab]} {lab.capitalize()}", f"{pct:.0f}%",
                   f"{int(counts.get(lab, 0))} review")


def tab_product_search():
    st.subheader("🔍 Cari Produk & Peringkat Sentimen")
    st.caption("Diperingkat berdasarkan % review positif. "
               "Ketik beberapa kata untuk mempersempit (mis. 'sepatu pria').")
    c1, c2 = st.columns([3, 1])
    keyword = c1.text_input("Kata kunci produk:", placeholder="contoh: kaos, telur, mie")
    min_rev = c2.number_input("Min. review", min_value=1, value=3, step=1)
    if not keyword:
        return
    ranked = rank_products(keyword, min_reviews=int(min_rev))
    if ranked.empty:
        st.info(f"Tidak ada produk untuk '{keyword}', coba kata kunci lain.")
        return
    st.write(f"**{len(ranked)} produk** cocok dengan '{keyword}'.")
    show = ranked[['product_name', 'shop_id', 'pos_pct', 'n', 'avg_rating', 'product_url']] \
        .rename(columns={'product_name': 'Produk', 'shop_id': 'ID Toko',
                         'pos_pct': '% Positif', 'n': 'Jml Review',
                         'avg_rating': 'Rating', 'product_url': 'Link'})
    st.dataframe(
        show, use_container_width=True, hide_index=True,
        column_config={"Link": st.column_config.LinkColumn("Link", display_text="🔗")},
    )
    products = load_products()
    pick = st.selectbox("Lihat detail produk:", ranked['product_name'].tolist())
    if pick:
        pid = ranked.loc[ranked['product_name'] == pick, 'product_id'].iloc[0]
        sub = products[products['product_id'] == pid]
        _sentiment_dashboard(sub)
        st.write("**Contoh review:**")
        for _, r in sub.head(5).iterrows():
            st.markdown(f"- {EMOJI[r['predicted_sentiment']]} _{str(r['review_text'])[:160]}_")


def tab_model_performance():
    st.subheader("📊 Performa Model: Naive Bayes vs Logistic Regression vs SVM vs IndoBERT")
    mtr = load_metrics()
    bert = load_bert_metrics()

    rows = [
        {'Model': mtr['naive_bayes']['name'], 'Accuracy': mtr['naive_bayes']['accuracy'],
         'Precision': mtr['naive_bayes']['precision'], 'Recall': mtr['naive_bayes']['recall'],
         'F1': mtr['naive_bayes']['f1']},
    ]
    if 'logistic_regression' in mtr:
        lr = mtr['logistic_regression']
        rows.append({'Model': lr['name'], 'Accuracy': lr['accuracy'],
                     'Precision': lr['precision'], 'Recall': lr['recall'], 'F1': lr['f1']})
    rows.append(
        {'Model': mtr['svm']['name'], 'Accuracy': mtr['svm']['accuracy'],
         'Precision': mtr['svm']['precision'], 'Recall': mtr['svm']['recall'],
         'F1': mtr['svm']['f1']})
    if bert:
        rows.append({'Model': bert['name'], 'Accuracy': bert['accuracy'],
                     'Precision': bert['precision'], 'Recall': bert['recall'],
                     'F1': bert['f1']})
    comp = pd.DataFrame(rows)
    st.dataframe(comp, use_container_width=True, hide_index=True)

    # Overall winner across whatever models are available (by F1)
    winner_row = comp.loc[comp['F1'].idxmax()]
    st.success(f"Pemenang: **{winner_row['Model']}** "
               f"(F1 = {winner_row['F1']:.4f}).")
    st.caption(f"Dilatih pada {mtr['n_total_balanced']} review seimbang "
               f"({mtr['n_train']} train / {mtr['n_test']} test).")
    if not bert:
        st.info("IndoBERT belum dilatih. Jalankan `python train_bert.py` untuk "
                "menambahkannya ke perbandingan.")

    st.markdown("#### Confusion Matrix")
    cms = [('naive_bayes', 'Naive Bayes', mtr)]
    if 'logistic_regression' in mtr:
        cms.append(('logistic_regression', 'Logistic Regression', mtr))
    cms.append(('svm', 'SVM', mtr))
    if bert:
        cms.append((None, 'IndoBERT', bert))
    cols = st.columns(len(cms))
    for col, (key, title, src) in zip(cols, cms):
        data = src[key]['confusion_matrix'] if key else src['confusion_matrix']
        cm = pd.DataFrame(data, index=LABELS, columns=LABELS)
        col.write(f"**{title}**")
        col.dataframe(cm, use_container_width=True)


def main():
    _ensure_artifacts()
    st.title("🛒 Analisis Sentimen Review Produk Tokopedia")
    t1, t2, t3 = st.tabs(["📝 Cek Review", "🔍 Cari Produk", "📊 Performa Model"])
    with t1:
        tab_single_review()
    with t2:
        tab_product_search()
    with t3:
        tab_model_performance()


if __name__ == "__main__":
    main()
