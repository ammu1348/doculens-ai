"""Hand-written BM25 ranking (the classic keyword-search formula).

BM25 is what search engines used before embeddings. Like TF-IDF it
rewards rare query words, but it adds two ideas TF-IDF here lacks:

1. Saturation (k1): the 10th repeat of a word in a chunk adds much
   less than the 2nd repeat, controlled smoothly instead of by log.
2. Length normalization (b): a long chunk that mentions a word once
   is weaker evidence than a short chunk that mentions it once,
   because long chunks mention almost everything.

Score for one query word in one chunk:

    idf(word) * f * (k1 + 1) / (f + k1 * (1 - b + b * len / avg_len))

where f = times the word appears in the chunk, len = chunk length in
tokens, avg_len = average chunk length. IDF uses the Robertson form
log(1 + (N - df + 0.5) / (df + 0.5)), which stays positive.

BM25 scores are NOT cosine similarities: they are unbounded positive
numbers whose scale depends on the query, so a refusal threshold for
BM25 must be tuned separately from the TF-IDF cosine threshold.
"""

import math
from collections import Counter

from rag import tokenize


class Bm25Index:
    """BM25 over chunk texts, same interface shape as TfidfIndex."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_tokens: list[list[str]] = []
        self.doc_freq: Counter = Counter()
        self.avg_len: float = 0.0
        self.idf: dict[str, float] = {}

    def fit(self, texts: list[str]) -> None:
        self.doc_tokens = [tokenize(t) for t in texts]
        n_docs = len(texts)
        self.doc_freq = Counter()
        for tokens in self.doc_tokens:
            for tok in set(tokens):
                self.doc_freq[tok] += 1
        self.avg_len = (
            sum(len(t) for t in self.doc_tokens) / n_docs if n_docs else 0.0
        )
        self.idf = {
            word: math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for word, df in self.doc_freq.items()
        }

    def all_scores(self, query: str) -> list[float]:
        """BM25 score for EVERY chunk, in chunk order."""
        query_terms = tokenize(query)
        if not query_terms or not self.doc_tokens:
            return [0.0] * len(self.doc_tokens)
        scores = []
        for tokens in self.doc_tokens:
            counts = Counter(tokens)
            length_norm = 1.0 - self.b + self.b * (
                len(tokens) / self.avg_len if self.avg_len else 1.0
            )
            score = 0.0
            for term in query_terms:
                f = counts.get(term, 0)
                if f == 0:
                    continue
                score += self.idf.get(term, 0.0) * (
                    f * (self.k1 + 1.0) / (f + self.k1 * length_norm)
                )
            scores.append(score)
        return scores

    def search(self, query: str, top_k: int = 4) -> list[tuple[int, float]]:
        """Return [(chunk_index, bm25_score), ...] best first, score > 0."""
        scores = self.all_scores(query)
        order = sorted(range(len(scores)), key=lambda i: scores[i],
                       reverse=True)
        return [(i, scores[i]) for i in order[:top_k] if scores[i] > 0]
