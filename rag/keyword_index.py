"""Keyword (BM25) search, used next to FAISS for uploaded datasets.

Embeddings capture meaning but can miss exact tokens that matter in
structured data such as CVs: a name, a skill ("Docker", "R"), a degree
("Data Science") or an e-mail address. BM25 scores a chunk by how many of the
question's distinctive words it contains. The pipeline fuses both rankings
with reciprocal rank fusion (see `RAGPipeline.retrieve`).
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

_TOKEN = re.compile(r"[a-z0-9+#]+")
STOPWORDS = frozenset(
    """a an and any are as at be been by can could did do does for from had has have he her his how i if in
    into is it its me my of on or our s she so t that the their them there these they this those to was
    we were what when where which who whom whose why will with would you your all list tell about give
    show find please many much""".split()
)
# A word in more than this share of chunks is not distinctive (e.g. a column
# name repeated in every row) and is ignored.
MAX_DOCUMENT_FREQUENCY = 0.5


def _stem(token: str) -> str:
    # Very light plural folding, applied to both questions and documents.
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class KeywordIndex:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        docs = [tokenize(t) for t in texts]
        self.size = len(docs)
        self.k1, self.b = k1, b
        self.lengths = np.array([len(d) for d in docs], dtype=np.float32)
        self.avg_length = float(self.lengths.mean()) if self.size else 0.0
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, doc in enumerate(docs):
            for term, freq in Counter(doc).items():
                self.postings[term].append((i, freq))

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every chunk for the query (0 = no distinctive word in common)."""
        scores = np.zeros(self.size, dtype=np.float32)
        for term in set(tokenize(query)):
            postings = self.postings.get(term)
            if not postings or len(postings) / self.size > MAX_DOCUMENT_FREQUENCY:
                continue
            n = len(postings)
            idf = math.log(1 + (self.size - n + 0.5) / (n + 0.5))
            for i, freq in postings:
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_length)
                scores[i] += idf * freq * (self.k1 + 1) / (freq + norm)
        return scores
