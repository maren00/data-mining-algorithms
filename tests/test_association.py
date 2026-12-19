import gzip

import pytest

from dmalgos.association import department_baskets, mine_rules, read_baskets, select_departments

DEPARTMENTS = {1: 10, 2: 10, 3: 20, 4: 30}


def test_select_departments():
    assert select_departments([1, 3, 4, 2], DEPARTMENTS, {10, 30}) == [1, 4, 2]


def test_department_baskets_skip_empty_and_stop_at_limit():
    baskets = [[3], [1, 3], [2], [1, 2]]
    assert department_baskets(baskets, DEPARTMENTS, {10}, limit=2) == [[1], [2]]


def test_read_baskets(tmp_path):
    path = tmp_path / "baskets.csv.gz"
    with gzip.open(path, "wt") as file:
        file.write("1,2\n3\n")
    assert list(read_baskets(path)) == [[1, 2], [3]]


def test_rule_measures():
    baskets = [["bread", "jam"]] * 3 + [["bread"]] + [["tea"]] * 4
    rules = mine_rules(baskets, min_support=0.2)
    rule = rules[rules["antecedent"] == ("jam",)].iloc[0]
    assert rule["consequent"] == ("bread",)
    assert rule["support"] == pytest.approx(3 / 8)
    assert rule["confidence"] == pytest.approx(1)
    assert rule["lift"] == pytest.approx(2)


def test_names_and_no_rules():
    rules = mine_rules([[1, 2]], 0.5, names={1: "a", 2: "b"})
    assert set(rules["antecedent"]) == {("a",), ("b",)}
    assert mine_rules([[1], [2]], 0.5).empty
