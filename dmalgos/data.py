"""Location of the datasets and loader for the MovieLens files."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

DATA_DIR = Path(os.environ.get("DMALGOS_DATA", Path(__file__).resolve().parent.parent / "data"))


def load_movielens(folder: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the movies and ratings of the filtered MovieLens 25M files."""
    folder = folder or DATA_DIR / "movielens-25M-filtered"
    movies = pd.read_csv(folder / "movies-2000s.csv", names=["movie_id", "title", "genres"])
    ratings = pd.read_csv(folder / "ratings-2000s.csv", names=["user_id", "movie_id", "rating"])
    movies["year"] = movies["title"].str.extract(r"\((\d{4})\)\s*$")[0].astype("Int64")
    # The ratings file also has older movies; keep those that are in the catalogue.
    return movies, ratings[ratings["movie_id"].isin(movies["movie_id"])]
