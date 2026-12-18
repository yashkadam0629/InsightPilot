"""Question -> intent. Offline: TF-IDF + logistic regression trained on example phrasings
(the benchmark questions are written separately and never used for training). An LLM router
can replace it (agent/llm.py)."""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline

INTENTS = {
    "churn": ["why are customers churning", "what drives churn", "which complaints make customers leave",
              "reasons for customer attrition", "what causes people to stop buying", "is pricing making customers leave",
              "who is likely to churn", "churn risk analysis", "why do we lose customers", "retention problems root cause"],
    "attribution": ["which marketing channel deserves credit for conversions", "attribution of conversions by channel",
                    "is last click attribution misleading", "which channel drives sales in the customer journey",
                    "multi touch attribution report", "how much credit should search get", "which touchpoint is undervalued",
                    "compare markov and shapley attribution", "true incremental value of each channel"],
    "mmm": ["what is the roi of each media channel", "return on ad spend by channel", "which media works best",
            "marketing mix model results", "is tv advertising worth it", "should we cut display spend",
            "which channel has the lowest return", "media effectiveness analysis"],
    "budget": ["how should we reallocate our media budget", "optimise marketing spend", "where should the next rupee go",
               "budget allocation recommendation", "shift budget between channels", "media plan for next quarter",
               "how to get more sales with the same budget"],
    "forecast": ["forecast sales for next quarter", "predict weekly revenue", "sales projection next 13 weeks",
                 "what will sales be next quarter", "revenue forecast", "demand forecast"],
    "clv": ["how many orders will customers place next six months", "customer lifetime value forecast", "predict future revenue from existing customers",
            "who are our most valuable customers", "expected purchases next half year", "clv of the customer base",
            "how many customers are still active"],
    "voc": ["what are customers saying in reviews", "sentiment analysis of reviews", "top complaint topics",
            "which region has the worst delivery feedback", "voice of customer summary", "what do customers complain about",
            "share of negative reviews", "customer feedback themes"],
    "segments": ["segment our customers", "rfm segmentation", "which customers are at risk", "customer segments and actions", "win back lapsed customers", "target list for reactivation",
                 "who are the champions", "group customers by value", "which segment needs a win back campaign"],
    "lookalike": ["build a lookalike audience", "find prospects similar to our best customers", "audience for acquisition campaign",
                  "target new customers like our top customers", "who should we target in prospecting"],
    "out_of_scope": ["what is the weather today", "tell me a joke", "write a poem", "who won the cricket match",
                     "book a meeting room", "reset my password", "what is the capital of france", "translate this to hindi",
                     "help me with my python code", "what is your name", "order pizza", "how are you"],
    "recommend": ["what products should we recommend to customer", "next best product for a customer", "cross sell recommendations",
                  "personalised product suggestions", "recommend items to user"],
}


class Router:
    def __init__(self):
        X, y = [], []
        for k, v in INTENTS.items():
            X += v
            y += [k] * len(v)
        feats = FeatureUnion([("w", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                              ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True))])
        self.model = make_pipeline(feats, LogisticRegression(max_iter=3000, C=20)).fit(X, y)

    def route(self, question: str) -> tuple[str, float]:
        p = self.model.predict_proba([question])[0]
        i = p.argmax()
        return self.model.classes_[i], float(p[i])


IN_SCOPE = [k for k in INTENTS if k != "out_of_scope"]
