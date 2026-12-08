import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


def _load_stopwords():
    try:
        return set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        return set(stopwords.words("english"))


stop_words = _load_stopwords()
stemmer = PorterStemmer()


def preprocess(text: str) -> str:
    """Normalize text, remove English stopwords, and apply Porter stemming."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    words = [stemmer.stem(word) for word in text.split() if word not in stop_words]
    return " ".join(words)
