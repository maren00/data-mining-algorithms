"""Association rules between products in shopping baskets."""

from __future__ import annotations

import csv
import gzip
from collections.abc import Collection, Iterable, Iterator, Mapping
from pathlib import Path

import pandas as pd
from apyori import apriori


def read_baskets(path: str | Path) -> Iterator[list[int]]:
    """Yield one list of product ids per line of a gzipped CSV file."""
    with gzip.open(path, "rt", newline="") as file:
        for row in csv.reader(file):
            yield [int(value) for value in row]


def select_departments(
    basket: Iterable[int], department_of: Mapping[int, int], departments: Collection[int]
) -> list[int]:
    """Keep only the products that belong to the given departments."""
    return [product for product in basket if department_of[product] in departments]


def department_baskets(
    baskets: Iterable[Iterable[int]],
    department_of: Mapping[int, int],
    departments: Collection[int],
    limit: int = 5000,
) -> list[list[int]]:
    """Collect the first `limit` non-empty baskets restricted to some departments."""
    selected: list[list[int]] = []
    for basket in baskets:
        if len(selected) >= limit:
            break
        kept = select_departments(basket, department_of, departments)
        if kept:
            selected.append(kept)
    return selected


def mine_rules(
    baskets: Iterable[Iterable],
    min_support: float,
    min_confidence: float = 0.0,
    min_lift: float = 0.0,
    names: Mapping | None = None,
) -> pd.DataFrame:
    """Run Apriori and return the rules as a table sorted by lift.

    `names` optionally maps item ids to readable labels.
    """
    label = (lambda item: names[item]) if names is not None else (lambda item: item)
    rules = []
    for record in apriori(
        baskets, min_support=min_support, min_confidence=min_confidence, min_lift=min_lift
    ):
        for rule in record.ordered_statistics:
            if rule.items_base:
                rules.append(
                    {
                        "antecedent": tuple(sorted(label(i) for i in rule.items_base)),
                        "consequent": tuple(sorted(label(i) for i in rule.items_add)),
                        "support": record.support,
                        "confidence": rule.confidence,
                        "lift": rule.lift,
                    }
                )
    columns = ["antecedent", "consequent", "support", "confidence", "lift"]
    table = pd.DataFrame(rules, columns=columns)
    return table.sort_values(["lift", "confidence"], ascending=False, ignore_index=True)
