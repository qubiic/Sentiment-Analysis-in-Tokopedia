"""InSet-based Indonesian sentiment labeler (weak supervision).

Re-derives sentiment from review TEXT instead of star ratings. See
docs/superpowers/specs/2026-06-01-lexicon-relabeling-design.md.

Lexicon: InSet (Koto & Rahmaningtyas, IALP 2017), files lex_pos.tsv / lex_neg.tsv.
Download (if missing):
  https://raw.githubusercontent.com/fajri91/InSet/master/positive.tsv
  https://raw.githubusercontent.com/fajri91/InSet/master/negative.tsv
"""
import os
import pandas as pd

_POS_FILE = 'lex_pos.tsv'
_NEG_FILE = 'lex_neg.tsv'

# Curated e-commerce terms InSet misses or gets wrong; these OVERRIDE InSet values.
_OVERRIDES = {
    # positive
    'bagus': 3, 'cepat': 3, 'mantap': 4, 'murah': 2, 'puas': 3, 'suka': 2,
    'oke': 2, 'ok': 1, 'worth': 3, 'recommended': 3, 'rekomen': 3, 'mantul': 4,
    'ori': 2, 'original': 2, 'ramah': 2, 'amanah': 3,
    # negative
    'kecewa': -3, 'lambat': -3, 'lemot': -3, 'lama': -2, 'palsu': -3, 'kw': -2,
    'penipu': -4, 'tipu': -3, 'rusak': -4, 'cacat': -5, 'pecah': -3, 'sobek': -3,
    'bocor': -3, 'busuk': -4, 'basi': -4, 'jelek': -4, 'parah': -2,
}


def _build_lexicon():
    for f in (_POS_FILE, _NEG_FILE):
        if not os.path.exists(f):
            raise FileNotFoundError(
                f"Missing lexicon file '{f}'. Download InSet positive.tsv/negative.tsv "
                f"to {_POS_FILE}/{_NEG_FILE} (see module docstring for URLs)."
            )
    pos = pd.read_csv(_POS_FILE, sep='\t')
    neg = pd.read_csv(_NEG_FILE, sep='\t')
    posw = dict(zip(pos['word'].astype(str), pos['weight']))
    negw = dict(zip(neg['word'].astype(str), neg['weight']))
    lex = {}
    for w in set(posw) | set(negw):
        p = posw.get(w, 0)
        n = negw.get(w, 0)
        if abs(p) > abs(n):
            lex[w] = p
        elif abs(n) > abs(p):
            lex[w] = n
        # equal magnitude -> ambiguous, skip
    lex.update(_OVERRIDES)  # curated terms win
    return lex


_LEX = _build_lexicon()


def lexicon_score(text) -> int:
    """Sum of lexicon weights over whitespace-split lowercased tokens."""
    return sum(_LEX.get(tok, 0) for tok in str(text).lower().split())


def lexicon_label(text) -> str:
    """Return 'negatif' (score<=-1), 'positif' (>=+1), else 'netral'."""
    s = lexicon_score(text)
    if s <= -1:
        return 'negatif'
    if s >= 1:
        return 'positif'
    return 'netral'
