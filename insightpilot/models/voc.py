"""Voice of Customer: sentiment and topic classification of reviews (emojis, Hinglish, typos),
unsupervised theme discovery, and topic x sentiment / region breakdowns.

Supervised models are trained on a small annotated sample (the realistic setup: an analyst
labels ~1,500 reviews) and evaluated on a disjoint labelled test set. A lexicon baseline
shows what keyword rules miss (sarcasm, Hinglish, emoji-only signals)."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion, make_pipeline

POS = {"great", "fast", "excellent", "love", "happy", "helpful", "quick", "solid", "premium", "value", "good", "accha", "vasool", "👍", "❤️", "😊", "🙏"}
NEG = {"late", "poor", "damaged", "expensive", "overpriced", "cheap", "faded", "rude", "never", "hold", "not", "waiting", "mehenga", "😡", "😒", "broke"}
TOPIC_KW = {"delivery": ["deliver", "courier", "parcel", "package", "late", "din"], "price": ["price", "expensive", "cheap", "value", "mehenga", "paisa", "discount", "overpriced"],
            "support": ["support", "care", "refund", "agent", "complaint", "return", "emails"], "quality": ["quality", "material", "colour", "build", "product", "described", "pictures"]}


def _features():
    return FeatureUnion([("w", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                         ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, sublinear_tf=True))])


class VoCModel:
    def fit(self, texts, sentiment, topic):
        self.sent = make_pipeline(_features(), LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced")).fit(texts, sentiment)
        self.topic = make_pipeline(_features(), LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced")).fit(texts, topic)
        return self

    def predict(self, texts) -> pd.DataFrame:
        return pd.DataFrame({"sentiment": self.sent.predict(texts), "topic": self.topic.predict(texts)})


def lexicon_baseline(texts) -> pd.DataFrame:
    out_s, out_t = [], []
    for t in texts:
        toks = set(re.findall(r"\w+|[^\w\s]", t.lower()))
        score = len(toks & POS) - len(toks & NEG)
        out_s.append("positive" if score > 0 else "negative" if score < 0 else "neutral")
        low = t.lower()
        hits = {k: sum(w in low for w in kws) for k, kws in TOPIC_KW.items()}
        best = max(hits, key=hits.get)
        out_t.append(best if hits[best] else "general")
    return pd.DataFrame({"sentiment": out_s, "topic": out_t})


def train_and_evaluate(reviews: pd.DataFrame, n_labelled: int = 1500, seed: int = 0):
    """Returns (fitted model, metrics). Uses `n_labelled` reviews for training and a disjoint
    2,000 for testing; the rest are treated as unlabelled production data."""
    r = np.random.default_rng(seed)
    idx = r.permutation(len(reviews))
    tr, te = reviews.iloc[idx[:n_labelled]], reviews.iloc[idx[n_labelled:n_labelled + 2000]]
    m = VoCModel().fit(tr.text, tr.sentiment, tr.topic)
    p, b = m.predict(te.text), lexicon_baseline(te.text)
    sarcastic = te.text.str.contains("🙄").to_numpy()
    hinglish = te.text.str.contains(r"bahut|din|itna|mehenga|paisa|accha", regex=True).to_numpy()

    def acc(pred, col, mask=None):
        y = te[col].to_numpy()
        pr = pred[col].to_numpy()
        if mask is not None:
            y, pr = y[mask], pr[mask]
        return round(float(accuracy_score(y, pr)), 4) if len(y) else None

    metrics = {
        "train_labelled": int(len(tr)), "test": int(len(te)),
        "sentiment_accuracy": {"model": acc(p, "sentiment"), "lexicon": acc(b, "sentiment")},
        "sentiment_macro_f1": {"model": round(float(f1_score(te.sentiment, p.sentiment, average="macro")), 4),
                               "lexicon": round(float(f1_score(te.sentiment, b.sentiment, average="macro")), 4)},
        "topic_accuracy": {"model": acc(p, "topic"), "lexicon": acc(b, "topic")},
        "sarcasm_sentiment_accuracy": {"model": acc(p, "sentiment", sarcastic), "lexicon": acc(b, "sentiment", sarcastic), "n": int(sarcastic.sum())},
        "hinglish_sentiment_accuracy": {"model": acc(p, "sentiment", hinglish), "lexicon": acc(b, "sentiment", hinglish), "n": int(hinglish.sum())},
    }
    return m, metrics


def discover_themes(texts, k: int = 6, top: int = 6, seed: int = 0) -> list[dict]:
    """Unsupervised NMF themes: what customers talk about, with no labels at all."""
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, stop_words="english")
    X = vec.fit_transform(texts)
    nmf = NMF(n_components=k, random_state=seed, init="nndsvda", max_iter=400).fit(X)
    terms = np.array(vec.get_feature_names_out())
    W = nmf.transform(X)
    share = np.bincount(W.argmax(1), minlength=k) / X.shape[0]
    return [{"theme": i, "top_terms": terms[np.argsort(-c)[:top]].tolist(), "share": round(float(share[i]), 4)}
            for i, c in enumerate(nmf.components_)]


def topic_sentiment(scored: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    """Share negative and volume per topic (optionally per `by`, e.g. region)."""
    keys = ["topic"] + ([by] if by else [])
    g = scored.groupby(keys)
    t = pd.DataFrame({"reviews": g.size(), "neg_share": g.sentiment.apply(lambda s: (s == "negative").mean())})
    return t.round(4)
