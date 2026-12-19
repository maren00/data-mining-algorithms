import numpy as np
import pandas as pd
import pytest

from dmalgos.recommenders import GenreRecommender, ItemBasedRecommender


@pytest.fixture
def movies():
    return pd.DataFrame({
        "movie_id": [10, 20, 30, 40],
        "title": ["A", "B", "C", "D"],
        "genres": ["Action|Comedy", "Drama", "Action|Comedy", "Action"],
    }, index=[7, 3, 9, 1])


def test_genre_recommender_returns_the_right_titles(movies):
    result = GenreRecommender().fit(movies).recommend(10, n=3)
    assert list(result["movie_id"]) == [30, 40, 20]
    assert list(result["title"]) == ["C", "D", "B"]
    assert result["similarity"].iloc[0] == pytest.approx(1)
    assert result["similarity"].iloc[2] == pytest.approx(0)


@pytest.fixture
def ratings():
    """Movies 1 and 2 share an audience; movie 3 has the opposite taste."""
    rows = []
    for user in range(20):
        taste = 1 + user % 5
        rows += [(user, 1, taste), (user, 2, taste), (user, 3, 6 - taste)]
    rows += [(0, 4, 1), (1, 4, 2)]  # only two ratings: not reliable
    return pd.DataFrame(rows, columns=["user_id", "movie_id", "rating"])


def test_similar_items_need_enough_common_ratings(ratings):
    strict = ItemBasedRecommender(min_common_ratings=10).fit(ratings)
    assert strict.similar_items(1).to_dict() == pytest.approx({2: 1, 3: -1})
    loose = ItemBasedRecommender(min_common_ratings=2).fit(ratings)
    assert loose.similar_items(1)[4] == pytest.approx(1)


def test_recommendations_exclude_rated_movies(ratings):
    model = ItemBasedRecommender(min_common_ratings=10).fit(ratings)
    result = model.recommend(pd.Series({1: 5.0, 4: np.nan}), n=2)
    assert list(result.index) == [2, 4]
    assert result[2] == pytest.approx(5)
    assert 1 not in model.recommend_for_user(5).index
