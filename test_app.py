"""Sanity checks for the Streamlit sentiment app. Run: python test_app.py"""
from preprocess import preprocess


def test_preprocess_basic():
    out = preprocess("Produk SANGAT bagus!!! 123")
    assert isinstance(out, str)
    assert out == out.lower()
    assert "123" not in out  # digits stripped
    assert "!" not in out    # punctuation stripped


def test_preprocess_empty_and_weird():
    # Must not raise on empty / emoji / whitespace
    assert isinstance(preprocess(""), str)
    assert isinstance(preprocess("   "), str)
    assert isinstance(preprocess("😂😂😂"), str)
    assert isinstance(preprocess(None), str)  # str(None) handled


def test_demo_reviews_classify_correctly():
    import joblib
    from preprocess import preprocess
    model = joblib.load('artifacts/model.pkl')
    cases = [
        ("produk sangat bagus kualitas terjamin pengiriman cepat", "positif"),
        ("barang rusak tidak sesuai deskripsi sangat kecewa", "negatif"),
        ("penipu barang tidak dikirim uang hilang", "negatif"),
    ]
    for text, expected in cases:
        pred = model.predict([preprocess(text)])[0]
        assert pred == expected, f"{text!r} -> {pred}, expected {expected}"


def test_ranking_returns_sorted():
    from app import rank_products
    ranked = rank_products("telur", min_reviews=3)
    assert len(ranked) > 0, "expected matches for 'telur'"
    pcts = list(ranked['pos_pct'])
    assert pcts == sorted(pcts, reverse=True), "not sorted descending by pos_pct"


def test_multiword_search_matches_all_words():
    """Multi-word search should match products containing ALL words (any order),
    not require the exact phrase. 'sepatu pria' must find shoe products."""
    from app import rank_products
    single = rank_products("sepatu", min_reviews=1)
    multi = rank_products("sepatu pria", min_reviews=1)
    assert len(single) > 0, "expected matches for 'sepatu'"
    assert len(multi) > 0, "'sepatu pria' should match products with both words"
    # every multi-word result must contain both words in its name
    for name in multi['product_name']:
        low = str(name).lower()
        assert 'sepatu' in low and 'pria' in low, f"{name!r} missing a search word"


def test_search_handles_regex_chars():
    """A keyword with regex-special chars must not raise."""
    from app import rank_products
    rank_products("(sepatu)", min_reviews=1)  # should not raise


def test_bert_inference_if_available():
    """If IndoBERT was fine-tuned, its inference path must work and classify clear cases."""
    import bert_infer
    if not bert_infer.bert_available():
        print("      (skipped — IndoBERT not trained yet)")
        return
    label, probs = bert_infer.predict("barang rusak sangat kecewa tidak sesuai")
    assert label in ('positif', 'negatif', 'netral')
    assert abs(sum(probs.values()) - 1.0) < 1e-3, "probabilities should sum to ~1"
    assert label == 'negatif', f"clear negative review -> {label}"


def _run(name, fn):
    try:
        fn()
        print(f"PASS  {name}")
        return True
    except AssertionError as e:
        print(f"FAIL  {name}: {e}")
        return False
    except Exception as e:
        print(f"ERROR {name}: {type(e).__name__}: {e}")
        return False


if __name__ == "__main__":
    tests = [
        ("test_preprocess_basic", test_preprocess_basic),
        ("test_preprocess_empty_and_weird", test_preprocess_empty_and_weird),
        ("test_demo_reviews_classify_correctly", test_demo_reviews_classify_correctly),
        ("test_ranking_returns_sorted", test_ranking_returns_sorted),
        ("test_multiword_search_matches_all_words", test_multiword_search_matches_all_words),
        ("test_search_handles_regex_chars", test_search_handles_regex_chars),
        ("test_bert_inference_if_available", test_bert_inference_if_available),
    ]
    results = [_run(n, f) for n, f in tests]
    print(f"\n{sum(results)}/{len(results)} passed")
    raise SystemExit(0 if all(results) else 1)
