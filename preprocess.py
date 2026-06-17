"""Shared text preprocessing for Indonesian product reviews.

Used by BOTH train_model.py and app.py so training-time and inference-time
cleaning are guaranteed identical.
"""
import re
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

_stemmer = StemmerFactory().create_stemmer()
_stop_words = set(StopWordRemoverFactory().get_stop_words())


def preprocess(text: str) -> str:
    """Lowercase, strip non-letters, remove stopwords, stem. Always returns a str."""
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = [w for w in text.split() if w not in _stop_words]
    if not tokens:
        return ""
    return _stemmer.stem(' '.join(tokens))
