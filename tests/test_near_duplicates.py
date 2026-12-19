import numpy as np
import pytest

from dmalgos.near_duplicates import (
    clean_text, estimate_similarity, jaccard_similarity, minhash_signatures,
    similar_pairs, word_shingles,
)
from dmalgos.synthetic import make_messages


@pytest.mark.parametrize("raw, expected", [
    ("RT Missió  de prova: èxit!", "missio de prova exit"),
    ("See https://example.org/page now", "see now"),
    ("  up 0.3%  today ", "up 03 today"),
    ("first\nsecond", "first second"),
    ("RTVE news", "rtve news"),
])
def test_clean_text(raw, expected):
    assert clean_text(raw) == expected


def test_word_shingles_skip_short_tokens():
    assert word_shingles("masks i gel for all", 2) == ["masks gel", "gel for", "for all"]
    assert word_shingles("too short", 3) == []


def test_jaccard_similarity():
    assert jaccard_similarity([0, 2, 0], [1, 2, 0]) == pytest.approx(2 / 3)
    assert jaccard_similarity([1], [2]) == 0
    assert jaccard_similarity([], []) == 0


def test_estimate_converges_to_jaccard():
    a, b = [str(i) for i in range(60)], [str(i) for i in range(30, 90)]
    signatures = minhash_signatures([a, b], num_permutations=3000, seed=1)
    assert estimate_similarity(signatures, 0, 1) == pytest.approx(1 / 3, abs=0.04)


def test_identical_documents_match_and_empty_ones_do_not():
    signatures = minhash_signatures([["x", "y"], ["y", "x"], [], []], 20, seed=0)
    assert np.array_equal(signatures[:, 0], signatures[:, 1])
    assert [(i, j) for i, j, _ in similar_pairs(signatures, 0.5)] == [(0, 1)]
    assert list(similar_pairs(minhash_signatures([[], []], 5), 0.5)) == []


def test_pairs_agree_with_exact_search():
    messages, _ = make_messages(40, seed=3)
    shingles = [word_shingles(m) for m in messages]
    n = len(messages)
    exact = {(i, j) for i in range(n) for j in range(i + 1, n)
             if jaccard_similarity(shingles[i], shingles[j]) >= 0.7}
    found = {(i, j) for i, j, _ in similar_pairs(minhash_signatures(shingles, 400, seed=0), 0.6)}
    assert exact
    assert len(exact & found) / len(exact) > 0.95
