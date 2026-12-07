"""Layanan inferensi sentimen: NLP (tokenize+TF-IDF) -> ANN (MLP)."""
import json

import numpy as np

from config import MODEL_DIR
from nlp import Tfidf, tokenize
from nn import MLP


class SentimentModel:
    def __init__(self):
        meta_p = MODEL_DIR / "meta.json"
        if not meta_p.exists():
            raise FileNotFoundError("Model belum ada. Jalankan dulu:  python train.py")
        self.meta = json.load(open(meta_p))
        self.labels = self.meta["labels"]
        self.vec = Tfidf.from_dict(json.load(open(MODEL_DIR / "vectorizer.json")))
        self.net = MLP.load(MODEL_DIR / "sentiment_mlp.npz")

    def predict(self, text: str) -> dict:
        m = self.meta
        toks = tokenize(text, m["normalize"], m["negation"], m["stem"])
        x = self.vec.transform([toks])
        p = self.net.predict_proba(x)[0]
        i = int(p.argmax())
        return {"label": self.labels[i], "confidence": round(float(p[i]), 4),
                "probs": {l: round(float(v), 4) for l, v in zip(self.labels, p)},
                "known_tokens": int((x > 0).sum())}
