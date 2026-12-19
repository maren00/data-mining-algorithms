"""Near-duplicate detection with word shingles and MinHash signatures."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator, Sequence

import numpy as np

EMPTY = -1  # signature value of a document without shingles

_URL = re.compile(r"http\S+")
_NOT_ALPHANUMERIC = re.compile(r"[^0-9a-z ]")


def clean_text(text: str) -> str:
    """Normalise a short message so that cosmetic differences disappear.

    Drops a leading repost marker ("RT"), URLs, accents and punctuation,
    lowercases the text and collapses whitespace.
    """
    text = re.sub(r"^\s*RT\b", "", text).lower()
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = _URL.sub("", text)
    text = re.sub(r"\s+", " ", text)
    text = _NOT_ALPHANUMERIC.sub("", text)
    return " ".join(text.split())


def word_shingles(text: str, size: int = 3, min_token_length: int = 2) -> list[str]:
    """Return the word n-grams of a text, ignoring very short tokens."""
    tokens = [t for t in clean_text(text).split() if len(t) >= min_token_length]
    return [" ".join(tokens[i : i + size]) for i in range(len(tokens) - size + 1)]


def jaccard_similarity(a, b) -> float:
    """Size of the intersection over size of the union (0 for two empty sets)."""
    a, b = set(a), set(b)
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def index_shingles(documents: Sequence[Sequence[str]]) -> tuple[list[np.ndarray], int]:
    """Map each distinct shingle to an integer id.

    Returns the array of distinct ids of every document and the vocabulary size.
    This is a sparse form of the (shingle x document) incidence matrix.
    """
    vocabulary: dict[str, int] = {}
    rows = []
    for shingles in documents:
        ids = {vocabulary.setdefault(s, len(vocabulary)) for s in shingles}
        rows.append(np.fromiter(ids, dtype=np.int64, count=len(ids)))
    return rows, len(vocabulary)


def minhash_signatures(
    documents: Sequence[Sequence[str]], num_permutations: int = 100, seed: int | None = None
) -> np.ndarray:
    """Compute a (num_permutations, num_documents) matrix of MinHash signatures.

    Each row uses one random permutation of the shingle vocabulary. The entry
    of a document is the position of its first shingle in that order, so two
    documents agree in a row with probability equal to their Jaccard similarity.
    """
    rows, vocabulary_size = index_shingles(documents)
    rng = np.random.default_rng(seed)
    signatures = np.full((num_permutations, len(rows)), EMPTY, dtype=np.int64)

    non_empty = [i for i, ids in enumerate(rows) if len(ids)]
    if not non_empty:
        return signatures
    flat = np.concatenate([rows[i] for i in non_empty])
    starts = np.cumsum([0] + [len(rows[i]) for i in non_empty[:-1]])

    for k in range(num_permutations):
        rank = rng.permutation(vocabulary_size)
        signatures[k, non_empty] = np.minimum.reduceat(rank[flat], starts)
    return signatures


def estimate_similarity(signatures: np.ndarray, i: int, j: int) -> float:
    """Estimate the Jaccard similarity of two documents from their signatures."""
    a, b = signatures[:, i], signatures[:, j]
    return float(np.mean((a == b) & (a != EMPTY)))


def similar_pairs(signatures: np.ndarray, threshold: float = 0.5) -> Iterator[tuple[int, int, float]]:
    """Yield (i, j, estimate) for every pair whose estimate reaches the threshold.

    All pairs are still compared, but on short integer signatures instead of
    shingle sets. Documents without shingles never match.
    """
    by_document = np.ascontiguousarray(signatures.T)
    for i in range(len(by_document) - 1):
        if by_document[i, 0] == EMPTY:
            continue
        estimates = (by_document[i + 1 :] == by_document[i]).mean(axis=1)
        for offset in np.flatnonzero(estimates >= threshold):
            yield i, i + 1 + int(offset), float(estimates[offset])
