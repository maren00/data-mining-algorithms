import numpy as np
import pytest

from dmalgos.isolation_forest import (
    IsolationForest, Leaf, average_path_length, build_tree, leaf_depths, max_depth,
)


def leaves(node):
    return [node.size] if isinstance(node, Leaf) else leaves(node.left) + leaves(node.right)


def test_tree_is_a_partition_with_small_leaves():
    X = np.random.default_rng(0).normal(size=(300, 3))
    tree = build_tree(X, 10, np.random.default_rng(1))
    assert sum(leaves(tree)) == 300
    assert max(leaves(tree)) <= 10
    assert leaf_depths(tree, X).max() == max_depth(tree)


def test_identical_points_do_not_recurse_forever():
    assert build_tree(np.ones((50, 2)), 5, np.random.default_rng(0)) == Leaf(50)


def test_average_path_length():
    assert average_path_length(1) == 0
    assert average_path_length(256) == pytest.approx(10.24, abs=0.01)


def test_outliers_get_the_highest_scores():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(size=(500, 2)), [[9, 9], [-10, 8], [8, -9]]])
    forest = IsolationForest(num_trees=50, min_items=5, seed=0).fit(X)
    scores = forest.score(X)
    assert set(np.argsort(scores)[-3:]) == {500, 501, 502}
    assert ((scores > 0) & (scores <= 1)).all()


def test_seed_makes_scores_reproducible():
    X = np.random.default_rng(0).normal(size=(100, 2))
    a, b = (IsolationForest(5, 5, seed=3).fit(X).score(X) for _ in range(2))
    assert np.array_equal(a, b)
