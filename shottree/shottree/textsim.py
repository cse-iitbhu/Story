"""Minimal TF-IDF cosine similarity (no external NLP dependency)."""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import List

import numpy as np

_STOP = set("""a an the and or of to in on at by for with from into over under is are was were be been
being this that these those it its as his her their they he she them him we you i our your there here
while near behind front side left right up down out off""".split())


def tokens(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", (text or "").lower()) if t not in _STOP and len(t) > 1]


def tfidf_cosine(docs: List[str]) -> np.ndarray:
    toks = [tokens(d) for d in docs]
    n = len(docs)
    df = Counter(t for ts in toks for t in set(ts))
    vocab = {t: k for k, t in enumerate(sorted(df))}
    X = np.zeros((n, len(vocab)))
    for i, ts in enumerate(toks):
        for t, c in Counter(ts).items():
            X[i, vocab[t]] = c * (math.log((1 + n) / (1 + df[t])) + 1.0)
    nrm = np.linalg.norm(X, axis=1, keepdims=True)
    X = np.where(nrm > 0, X / np.maximum(nrm, 1e-12), 0.0)
    return X @ X.T
