import gzip
import random

import numpy as np
import pytest

from dmalgos.streams import (
    FlajoletMartin, estimate_top_items, read_words, reservoir_sample, trailing_zeros,
)


def test_short_stream_is_kept_whole():
    assert reservoir_sample(iter("abc"), 5) == (["a", "b", "c"], 3)
    with pytest.raises(ValueError):
        reservoir_sample([], 0)


def test_every_position_is_equally_likely():
    rng = random.Random(0)
    counts = np.zeros(100)
    for _ in range(5000):
        sample, seen = reservoir_sample(range(100), 10, rng)
        assert (len(sample), seen) == (10, 100)
        counts[sample] += 1
    # Expected 500 hits per position, standard deviation about 21.
    assert abs(counts - 500).max() < 100


def test_long_streams_keep_replacing_items():
    sample, _ = reservoir_sample(range(100_000), 100, random.Random(0))
    assert np.mean(np.array(sample) >= 50_000) == pytest.approx(0.5, abs=0.15)


def test_estimate_top_items():
    assert estimate_top_items(["a", "a", "b", "c"], 400, 1) == [("a", 200.0)]


@pytest.mark.parametrize("number, zeros", [(1, 0), (8, 3), (12, 2), (0, 64)])
def test_trailing_zeros(number, zeros):
    assert trailing_zeros(number) == zeros


def test_flajolet_martin_ignores_repetitions():
    once = FlajoletMartin(10, seed=0).update(range(500))
    many = FlajoletMartin(10, seed=0).update(list(range(500)) * 3)
    assert once.estimates == many.estimates


def test_flajolet_martin_order_of_magnitude():
    estimate = FlajoletMartin(40, seed=0).update(range(5000)).estimate()
    assert 5000 / 4 < estimate < 5000 * 4


def test_read_words(tmp_path):
    path = tmp_path / "lines.tsv.gz"
    with gzip.open(path, "wt", encoding="utf-8") as file:
        file.write("a\tb\tc\td\tHello, a WORLD 42\nbroken line\na\tb\tc\td\tagain\n")
    assert list(read_words(path)) == ["hello", "world", "again"]
    assert list(read_words(path, max_words=2)) == ["hello", "world"]
