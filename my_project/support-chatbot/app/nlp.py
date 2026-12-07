"""NLP helpers: NLTK preprocessing and embedding backends (Transformers or TF-IDF)."""
import re

import nltk
import numpy as np
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import RegexpTokenizer

from . import config


def _ensure_nltk() -> None:
    for pkg, path in [("stopwords", "corpora/stopwords"), ("wordnet", "corpora/wordnet")]:
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass


_ensure_nltk()
_tokenizer = RegexpTokenizer(r"[a-z0-9']+")
_lemmatizer = WordNetLemmatizer()
try:
    _STOP = set(stopwords.words("english")) - {"not", "no", "how", "what", "where", "when"}
except LookupError:
    _STOP = {"the", "a", "an", "is", "are", "to", "my", "i", "do", "can", "of", "in", "it", "me", "you"}


def preprocess(text: str) -> str:
    """Lowercase, tokenize, drop stopwords, lemmatize."""
    tokens = _tokenizer.tokenize(text.lower())
    out = []
    for t in tokens:
        if t in _STOP:
            continue
        try:
            out.append(_lemmatizer.lemmatize(t))
        except LookupError:
            out.append(t)
    return " ".join(out)


class TfidfEncoder:
    """Lightweight offline fallback."""
    name = "tfidf"

    def __init__(self, corpus):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(ngram_range=(1, 2))
        self.vec.fit([preprocess(c) for c in corpus])

    def encode(self, texts):
        m = self.vec.transform([preprocess(t) for t in texts]).toarray()
        return _normalize(m)


class TransformerEncoder:
    """Sentence embeddings via Hugging Face Transformers (mean pooling)."""
    name = "transformer"

    def __init__(self, model_name=config.MODEL_NAME):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).eval()

    def encode(self, texts):
        torch = self.torch
        batch = self.tok(list(texts), padding=True, truncation=True, max_length=128, return_tensors="pt")
        with torch.no_grad():
            out = self.model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).float()
        pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        return _normalize(pooled.numpy())


def _normalize(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.clip(n, 1e-9, None)


def build_encoder(corpus):
    if config.USE_TRANSFORMER:
        try:
            return TransformerEncoder()
        except Exception as e:  # offline / model missing
            print(f"[chatbot] Transformer unavailable ({e.__class__.__name__}); using TF-IDF fallback.")
    return TfidfEncoder(corpus)


PRONOUN_RE = re.compile(r"\b(it|that|this|those|them|there)\b", re.I)
FOLLOWUP_RE = re.compile(r"^(and|what about|how about|why|how long|how much|when|can i|what if)\b", re.I)
HANDOFF_RE = re.compile(r"\b(agent|human|representative|real person)\b", re.I)
