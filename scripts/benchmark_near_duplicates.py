"""Compare MinHash with exact Jaccard search on a collection of messages.

The input is a gzipped file with one JSON object per line. Only aggregate
numbers are written: no text, author or identifier leaves the script.

    python scripts/benchmark_near_duplicates.py messages.json.gz --lang ca
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path
from timeit import default_timer as timer

import numpy as np
from scipy.sparse import csr_matrix, triu

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dmalgos.near_duplicates import (  # noqa: E402
    index_shingles, jaccard_similarity, minhash_signatures, similar_pairs, word_shingles,
)


def read_messages(path: str, field: str, lang: str | None, limit: int) -> list[str]:
    messages: list[str] = []
    with gzip.open(path, "rt", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            if lang is None or record.get("lang") == lang:
                messages.append(record[field])
                if len(messages) == limit:
                    break
    return messages


def exact_pairs(shingles: list[list[str]], threshold: float) -> set[tuple[int, int]]:
    """All pairs with Jaccard similarity >= threshold, through a sparse product."""
    rows, vocabulary_size = index_shingles(shingles)
    sizes = np.array([len(ids) for ids in rows])
    matrix = csr_matrix(
        (np.ones(sizes.sum(), dtype=np.int32), np.concatenate(rows), np.append(0, sizes.cumsum())),
        shape=(len(rows), vocabulary_size),
    )
    common = triu(matrix @ matrix.T, k=1).tocoo()
    similarity = common.data / (sizes[common.row] + sizes[common.col] - common.data)
    keep = similarity >= threshold
    return set(zip(common.row[keep].tolist(), common.col[keep].tolist()))


def brute_force_seconds(shingles: list[list[str]]) -> float:
    start = timer()
    for i, first in enumerate(shingles):
        for second in shingles[i + 1 :]:
            jaccard_similarity(first, second)
    return timer() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("path")
    parser.add_argument("--field", default="full_text")
    parser.add_argument("--lang")
    parser.add_argument("--limit", type=int, default=10_000)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--permutations", type=int, nargs="+", default=[5, 20, 100])
    parser.add_argument("--output", default="results/near_duplicates.json")
    args = parser.parse_args()

    messages = read_messages(args.path, args.field, args.lang, args.limit)
    shingles = [word_shingles(m) for m in messages]
    truth = exact_pairs(shingles, args.threshold)
    report = {
        "messages": len(messages),
        "distinct_3_grams": index_shingles(shingles)[1],
        "threshold": args.threshold,
        "exact_pairs": len(truth),
        "messages_with_a_near_duplicate": len({i for pair in truth for i in pair}),
        "brute_force_seconds": {
            n: round(brute_force_seconds(shingles[:n]), 2) for n in (500, 1000, 2000) if n <= len(messages)
        },
        "minhash": [],
    }
    for k in args.permutations:
        start = timer()
        found = {(i, j) for i, j, _ in similar_pairs(minhash_signatures(shingles, k, seed=0), args.threshold)}
        hits = len(found & truth)
        report["minhash"].append({
            "permutations": k,
            "pairs_found": len(found),
            "precision": round(hits / len(found), 4),
            "recall": round(hits / len(truth), 4),
            "seconds": round(timer() - start, 1),
        })
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
