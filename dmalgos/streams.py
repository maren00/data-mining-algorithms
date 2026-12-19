"""One-pass algorithms for data streams that do not fit in memory."""

from __future__ import annotations

import gzip
import hashlib
import random
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

_WORD = re.compile(r"[a-z]{2,}")


def read_words(path: str | Path, max_words: int | None = None, column: int = 4) -> Iterator[str]:
    """Yield lowercase words from one column of a gzipped tab-separated file."""
    count = 0
    with gzip.open(path, "rt", encoding="utf-8") as file:
        for line in file:
            fields = line.rstrip("\n").split("\t")
            if len(fields) <= column:
                continue
            for word in _WORD.findall(fields[column].lower()):
                if max_words is not None and count >= max_words:
                    return
                count += 1
                yield word


def reservoir_sample(
    stream: Iterable, size: int, rng: random.Random | None = None
) -> tuple[list, int]:
    """Draw a uniform sample of `size` items from a stream of unknown length.

    The first `size` items fill the reservoir. After that, the n-th item enters
    with probability size/n and replaces a random resident. Returns the sample
    and the number of items seen.
    """
    if size < 1:
        raise ValueError("size must be at least 1")
    rng = rng or random.Random()
    reservoir: list = []
    seen = 0
    for seen, item in enumerate(stream, start=1):
        if len(reservoir) < size:
            reservoir.append(item)
        elif rng.random() < size / seen:
            reservoir[rng.randrange(size)] = item
    return reservoir, seen


def estimate_top_items(reservoir: list, seen: int, n: int = 5) -> list[tuple[object, float]]:
    """Scale sample counts up to the whole stream and return the top `n` items."""
    scale = seen / len(reservoir)
    return [(item, count * scale) for item, count in Counter(reservoir).most_common(n)]


def trailing_zeros(number: int, width: int = 64) -> int:
    """Number of zero bits at the end of a `width`-bit integer."""
    return width if number == 0 else (number & -number).bit_length() - 1


class FlajoletMartin:
    """Estimate the number of distinct items with one counter per hash function.

    Each counter keeps R, the longest run of trailing zeros seen in the hashed
    items, and estimates 2^R distinct items. All hash functions are updated in
    a single pass.
    """

    def __init__(self, num_hashes: int = 20, seed: int | None = None):
        rng = random.Random(seed)
        self._salts = [rng.randbytes(16) for _ in range(num_hashes)]
        self.max_zeros = [0] * num_hashes

    def add(self, item) -> None:
        """Process one stream item."""
        data = str(item).encode("utf-8")
        for k, salt in enumerate(self._salts):
            digest = hashlib.blake2b(data, digest_size=8, salt=salt).digest()
            zeros = trailing_zeros(int.from_bytes(digest, "big"))
            if zeros > self.max_zeros[k]:
                self.max_zeros[k] = zeros

    def update(self, stream: Iterable) -> "FlajoletMartin":
        """Process every item of a stream."""
        for item in stream:
            self.add(item)
        return self

    @property
    def estimates(self) -> list[int]:
        """One estimate per hash function."""
        return [2**r for r in self.max_zeros]

    def estimate(self) -> float:
        """Median of the estimates.

        The mean is dominated by the occasional hash function with a very long
        run of zeros, so the median is much more stable.
        """
        return float(np.median(self.estimates))
