"""Tests for the InSet lexicon labeler. Run: python test_lexicon.py"""
from lexicon_label import lexicon_label, lexicon_score, _LEX


def test_lexicon_loaded():
    assert len(_LEX) > 1000, "lexicon dict should have many words"


def test_clear_negative():
    assert lexicon_label("barang cacat") == "negatif"
    assert lexicon_label("pengiriman lambat") == "negatif"
    assert lexicon_label("barang rusak parah sangat kecewa") == "negatif"
    assert lexicon_label("penipu uang hilang") == "negatif"


def test_clear_positive():
    assert lexicon_label("barang bagus pengiriman cepat") == "positif"
    assert lexicon_label("mantap recommended banget") == "positif"


def test_empty_is_neutral():
    assert lexicon_label("") == "netral"
    assert lexicon_label(None) == "netral"


def test_score_sign():
    assert lexicon_score("barang cacat") < 0
    assert lexicon_score("mantap recommended") > 0


def _run(name, fn):
    try:
        fn(); print(f"PASS  {name}"); return True
    except AssertionError as e:
        print(f"FAIL  {name}: {e}"); return False
    except Exception as e:
        print(f"ERROR {name}: {type(e).__name__}: {e}"); return False


if __name__ == "__main__":
    tests = [
        ("test_lexicon_loaded", test_lexicon_loaded),
        ("test_clear_negative", test_clear_negative),
        ("test_clear_positive", test_clear_positive),
        ("test_empty_is_neutral", test_empty_is_neutral),
        ("test_score_sign", test_score_sign),
    ]
    results = [_run(n, f) for n, f in tests]
    print(f"\n{sum(results)}/{len(results)} passed")
    raise SystemExit(0 if all(results) else 1)
