"""RAG from scratch: tokenization, chunking, TF-IDF and cosine search.

No LangChain, no LlamaIndex, no vector database, no sklearn.
Everything here is written by hand with only `re`, `math` and `numpy`,
so every step can be explained in an interview.

How it works
------------
1. Tokenize: text -> lowercase words with a regex, common stopwords removed.
2. Chunk: a document is split into overlapping pieces of ~800 characters,
   breaking on sentence boundaries where possible. Each chunk remembers
   the page it came from, so answers can cite page numbers.
3. TF-IDF: every chunk becomes a vector of numbers.
   - TF (term frequency): how often a word appears in this chunk.
     We use 1 + log(count) so repeating a word 10 times does not make
     it 10x more important than appearing once.
   - IDF (inverse document frequency): how rare a word is across all
     chunks. Rare words (e.g. "photosynthesis") matter more than common
     words (e.g. "the"). IDF = log((1 + N) / (1 + df)) + 1.
   - TF-IDF = TF * IDF for every word in the vocabulary.
4. Cosine similarity: vectors are normalized to length 1, so the dot
   product of a question vector and a chunk vector tells us how similar
   they are (1.0 = identical direction, 0.0 = nothing in common).
   The chunks with the highest scores are the retrieved context.
"""

import math
import re
from collections import Counter

import numpy as np

# Small hand-written stopword list: words that appear everywhere and
# carry almost no meaning for search.
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "in", "on", "at", "to", "for", "with", "by", "from", "as",
    "and", "or", "but", "if", "then", "than", "so", "such", "into",
    "it", "its", "this", "that", "these", "those", "i", "you", "he",
    "she", "we", "they", "what", "which", "who", "whom", "when",
    "where", "why", "how", "do", "does", "did", "have", "has", "had",
    "can", "could", "will", "would", "should", "may", "might", "not",
    "no", "yes", "about", "over", "under", "between", "through",
}

# Below this cosine score, retrieval is treated as "not in the
# document" and the app refuses instead of asking the LLM to guess.
# Tuned on the 45-question eval set (backend/evals/): every answerable
# question scored >= ~0.21 for its top chunk, while 7 of the 10
# unanswerable questions scored < 0.12. The remaining near-miss
# unanswerable questions share words with the document (e.g. "first
# land on the Moon") and must be caught by the grounded LLM prompt
# refusing. 0.12 stays safely below the answerable range so real
# paraphrased questions are not refused too eagerly.
RETRIEVAL_REFUSAL_THRESHOLD = 0.12

# Hybrid scores (Phase 6) live on a different scale: embedding cosine
# is rarely near 0 even for unrelated text, so a hybrid score of 0.12
# would almost never refuse. 0.30 is a PROVISIONAL threshold chosen so
# that, at alpha=0.5, a paraphrase with no shared words needs a strong
# embedding match (~0.6) to pass, while an unrelated question (weak
# TF-IDF, middling embedding ~0.45 -> hybrid ~0.22) still refuses.
# It has NOT been tuned on live embedding numbers yet; run the eval
# comparison with an API key (python -m evals.run_evals) and adjust.
HYBRID_REFUSAL_THRESHOLD = 0.30


def is_low_confidence(
    top_score: float | None, threshold: float = RETRIEVAL_REFUSAL_THRESHOLD
) -> bool:
    """True when retrieval is too weak to answer from (refuse)."""
    return top_score is None or top_score < threshold


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_RE = re.compile(r"[^.!?\n]+[.!?]?")
_WHITESPACE_RE = re.compile(r"\s+")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens, stopwords and 1-letter tokens removed."""
    return [
        tok
        for tok in _TOKEN_RE.findall(text.lower())
        if tok not in STOPWORDS and len(tok) > 1
    ]


def _split_sentences(text: str) -> list[str]:
    # Protect decimal numbers (9.8, 3.14) so the sentence splitter does
    # not break them into "9." + "8".
    protected = re.sub(r"(\d)\.(\d)", r"\1<DECIMAL>\2", text)
    sentences = []
    for match in _SENTENCE_RE.findall(protected):
        cleaned = _WHITESPACE_RE.sub(" ", match).strip().replace("<DECIMAL>", ".")
        if cleaned:
            sentences.append(cleaned)
    return sentences


def chunk_pages(
    pages: list[tuple[int, str]],
    chunk_size: int = 800,
    overlap: int = 150,
) -> list[dict]:
    """Split (page_number, page_text) pairs into overlapping chunks.

    Sentences are packed into a chunk until it reaches ~chunk_size
    characters. The next chunk starts with the last ~overlap characters
    worth of sentences from the previous chunk, so an idea that sits on
    a chunk boundary is still fully present in at least one chunk.
    """
    chunks: list[dict] = []

    for page_number, page_text in pages:
        sentences = _split_sentences(page_text)
        if not sentences:
            continue

        current: list[str] = []
        current_len = 0

        def flush() -> None:
            if current:
                chunks.append(
                    {"text": " ".join(current).strip(), "page": page_number}
                )

        for sentence in sentences:
            # A single very long sentence: hard-split it by characters.
            while len(sentence) > chunk_size:
                if current:
                    flush()
                    current.clear()
                    current_len = 0
                chunks.append(
                    {"text": sentence[:chunk_size].strip(), "page": page_number}
                )
                sentence = sentence[chunk_size - overlap :]

            if current and current_len + len(sentence) + 1 > chunk_size:
                flush()
                # Keep trailing sentences as overlap for the next chunk.
                kept: list[str] = []
                kept_len = 0
                for prev in reversed(current):
                    if kept_len + len(prev) + 1 > overlap:
                        break
                    kept.insert(0, prev)
                    kept_len += len(prev) + 1
                current = kept
                current_len = kept_len

            current.append(sentence)
            current_len += len(sentence) + 1

        flush()

    return [c for c in chunks if c["text"]]


class TfidfIndex:
    """Hand-written TF-IDF vectorizer + cosine similarity search."""

    def __init__(self) -> None:
        self.vocabulary: list[str] = []
        self.word_to_index: dict[str, int] = {}
        self.idf: np.ndarray = np.zeros(0)
        self.vectors: np.ndarray = np.zeros((0, 0))  # one row per chunk

    # -- building -----------------------------------------------------

    def fit(self, texts: list[str]) -> None:
        """Learn the vocabulary and IDF weights from chunk texts."""
        tokenized = [tokenize(t) for t in texts]

        vocab = sorted({tok for tokens in tokenized for tok in tokens})
        self.vocabulary = vocab
        self.word_to_index = {word: i for i, word in enumerate(vocab)}

        n_docs = len(texts)
        doc_freq = np.zeros(len(vocab))
        for tokens in tokenized:
            for tok in set(tokens):
                doc_freq[self.word_to_index[tok]] += 1

        # Smoothed IDF: rare words get a high weight, common words low.
        self.idf = np.log((1 + n_docs) / (1 + doc_freq)) + 1.0

        if texts:
            self.vectors = np.vstack(
                [self._vectorize_tokens(tokens) for tokens in tokenized]
            )
        else:
            self.vectors = np.zeros((0, len(vocab)))

    def _vectorize_tokens(self, tokens: list[str]) -> np.ndarray:
        vector = np.zeros(len(self.vocabulary))
        for tok, count in Counter(tokens).items():
            idx = self.word_to_index.get(tok)
            if idx is not None:
                tf = 1.0 + math.log(count)  # sublinear term frequency
                vector[idx] = tf * self.idf[idx]
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm  # unit length -> dot product = cosine
        return vector

    def transform(self, text: str) -> np.ndarray:
        """Turn any text (e.g. a question) into a TF-IDF vector."""
        return self._vectorize_tokens(tokenize(text))

    # -- searching ----------------------------------------------------

    def all_scores(self, query: str) -> list[float]:
        """TF-IDF cosine for EVERY chunk, in chunk order (hybrid input)."""
        if self.vectors.shape[0] == 0 or not self.vocabulary:
            return [0.0] * int(self.vectors.shape[0])
        query_vector = self.transform(query)
        if np.linalg.norm(query_vector) == 0:
            return [0.0] * int(self.vectors.shape[0])
        scores = self.vectors @ query_vector  # cosine, rows are unit length
        return [float(score) for score in scores]

    def search(self, query: str, top_k: int = 4) -> list[tuple[int, float]]:
        """Return [(chunk_index, cosine_score), ...] best first.

        Only chunks with a positive score (at least one shared,
        meaningful word) are returned.
        """
        scores = self.all_scores(query)
        if not scores:
            return []
        order = np.argsort(-np.array(scores))
        results = []
        for idx in order[:top_k]:
            score = scores[int(idx)]
            if score > 0:
                results.append((int(idx), score))
        return results

    # -- persistence helpers ------------------------------------------

    def to_dict(self) -> dict:
        return {
            "vocabulary": self.vocabulary,
            "idf": self.idf.tolist(),
            "vectors": self.vectors.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TfidfIndex":
        index = cls()
        index.vocabulary = data.get("vocabulary", [])
        index.word_to_index = {w: i for i, w in enumerate(index.vocabulary)}
        index.idf = np.array(data.get("idf", []), dtype=float)
        vectors = data.get("vectors", [])
        index.vectors = (
            np.array(vectors, dtype=float)
            if vectors
            else np.zeros((0, len(index.vocabulary)))
        )
        return index
