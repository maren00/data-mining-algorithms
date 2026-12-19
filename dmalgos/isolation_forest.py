"""Isolation forest built from scratch on NumPy arrays."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_EULER_GAMMA = 0.5772156649015329


@dataclass(frozen=True)
class Leaf:
    """External node that holds `size` points."""

    size: int


@dataclass(frozen=True)
class Split:
    """Internal node: points with `x[feature] <= threshold` go left."""

    feature: int
    threshold: float
    left: "Leaf | Split"
    right: "Leaf | Split"


def build_tree(X: np.ndarray, min_items: int, rng: np.random.Generator) -> Leaf | Split:
    """Partition the data recursively with random axis-parallel cuts.

    A node becomes a leaf when it has at most `min_items` points, or when no
    feature varies any more and the points cannot be separated.
    """
    if len(X) <= min_items:
        return Leaf(len(X))
    low, high = X.min(axis=0), X.max(axis=0)
    candidates = np.flatnonzero(high > low)
    if len(candidates) == 0:
        return Leaf(len(X))

    feature = int(rng.choice(candidates))
    threshold = float(rng.uniform(low[feature], high[feature]))
    goes_left = X[:, feature] <= threshold
    return Split(
        feature,
        threshold,
        build_tree(X[goes_left], min_items, rng),
        build_tree(X[~goes_left], min_items, rng),
    )


def max_depth(node: Leaf | Split) -> int:
    """Number of edges on the longest path from the node to a leaf."""
    if isinstance(node, Leaf):
        return 0
    return 1 + max(max_depth(node.left), max_depth(node.right))


def leaf_depths(node: Leaf | Split, X: np.ndarray) -> np.ndarray:
    """Depth of the leaf reached by every row of `X`."""
    depths = np.zeros(len(X), dtype=float)

    def descend(current, rows, depth):
        if isinstance(current, Leaf):
            depths[rows] = depth
            return
        goes_left = X[rows, current.feature] <= current.threshold
        descend(current.left, rows[goes_left], depth + 1)
        descend(current.right, rows[~goes_left], depth + 1)

    descend(node, np.arange(len(X)), 0)
    return depths


def average_path_length(n: int) -> float:
    """Average depth of an unsuccessful search in a binary search tree of n keys."""
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * (np.log(n - 1) + _EULER_GAMMA) - 2.0 * (n - 1) / n


class IsolationForest:
    """Ensemble of isolation trees; outliers end up in shallow leaves.

    Unlike the original paper, every tree sees the whole dataset and stops at
    `min_items` points per leaf, and leaf sizes do not correct the depth.

    Parameters
    ----------
    num_trees: number of trees.
    min_items: largest leaf that is not split further.
    seed: seed of the random cuts.
    """

    def __init__(self, num_trees: int = 30, min_items: int = 100, seed: int | None = None):
        self.num_trees = num_trees
        self.min_items = min_items
        self.seed = seed

    def fit(self, X) -> "IsolationForest":
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.seed)
        self.num_samples_ = len(X)
        self.trees_ = [build_tree(X, self.min_items, rng) for _ in range(self.num_trees)]
        return self

    def average_depth(self, X) -> np.ndarray:
        """Mean leaf depth of every row over all trees."""
        X = np.asarray(X, dtype=float)
        return np.mean([leaf_depths(tree, X) for tree in self.trees_], axis=0)

    def score(self, X) -> np.ndarray:
        """Outlier score 2^(-depth / c(n)); larger means more anomalous."""
        return 2.0 ** (-self.average_depth(X) / average_path_length(self.num_samples_))
