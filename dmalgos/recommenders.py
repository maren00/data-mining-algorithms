"""Content-based and item-based movie recommenders."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


class GenreRecommender:
    """Recommend movies whose genres resemble those of a given movie.

    Genres are encoded as TF-IDF vectors over single terms and pairs of
    adjacent terms. Vectors have unit norm, so the dot product is the cosine.
    """

    def __init__(self, ngram_range: tuple[int, int] = (1, 2)):
        self.vectorizer = TfidfVectorizer(ngram_range=ngram_range)

    def fit(self, movies: pd.DataFrame) -> "GenreRecommender":
        """Fit on a table with the columns `movie_id`, `title` and `genres`."""
        self.movies_ = movies.reset_index(drop=True)
        self.matrix_ = self.vectorizer.fit_transform(self.movies_["genres"])
        self._row_of = pd.Series(self.movies_.index, index=self.movies_["movie_id"])
        return self

    def similarities(self, movie_id: int) -> np.ndarray:
        """Cosine similarity between one movie and every fitted movie."""
        return linear_kernel(self.matrix_[self._row_of[movie_id]], self.matrix_).ravel()

    def recommend(self, movie_id: int, n: int = 10) -> pd.DataFrame:
        """Return the `n` most similar movies, excluding the movie itself."""
        ranked = self.movies_.assign(similarity=self.similarities(movie_id))
        ranked = ranked[ranked["movie_id"] != movie_id]
        ranked = ranked.sort_values("similarity", ascending=False, kind="stable")
        return ranked[["similarity", "movie_id", "title", "genres"]].head(n).reset_index(drop=True)


class ItemBasedRecommender:
    """Item-based collaborative filtering with Pearson correlations.

    Parameters
    ----------
    min_common_ratings:
        Minimum number of users who must have rated both movies before their
        correlation is trusted. Low values let pairs with a handful of common
        ratings reach correlations close to 1 by chance.
    """

    def __init__(self, min_common_ratings: int = 100):
        self.min_common_ratings = min_common_ratings

    def fit(self, ratings: pd.DataFrame) -> "ItemBasedRecommender":
        """Fit on a table with the columns `user_id`, `movie_id` and `rating`."""
        self.user_movie_ = ratings.pivot_table(index="user_id", columns="movie_id", values="rating")
        self.similarity_ = self.user_movie_.corr(min_periods=self.min_common_ratings)
        return self

    def similar_items(self, movie_id: int, n: int = 10) -> pd.Series:
        """Movies with the highest correlation to the given one."""
        return self.similarity_[movie_id].drop(movie_id).dropna().nlargest(n)

    def relevance(self, profile: pd.Series) -> pd.Series:
        """Score every movie as the sum of its similarities weighted by rating.

        `profile` maps movie ids to the ratings given by one user.
        """
        profile = profile.dropna()
        return self.similarity_[profile.index].mul(profile, axis=1).sum(axis=1)

    def recommend(self, profile: pd.Series, n: int = 10) -> pd.Series:
        """Return the `n` most relevant movies that the user has not rated."""
        profile = profile.dropna()
        return self.relevance(profile).drop(profile.index).nlargest(n)

    def recommend_for_user(self, user_id: int, n: int = 10) -> pd.Series:
        """Recommend for a user who is present in the fitted ratings."""
        return self.recommend(self.user_movie_.loc[user_id], n)
