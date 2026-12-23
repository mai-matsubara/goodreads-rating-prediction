"""Small synthetic catalogue and ratings. No real Goodreads data is used in the tests."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def books() -> pd.DataFrame:
    n = 40
    return pd.DataFrame(
        {
            "book_id": [f"b{i}" for i in range(n)],
            "title": [f"Book {i}" for i in range(n)],
            "author_id": [f"a{i % 8}" for i in range(n)],
            "publisher": [f"p{i % 4}" for i in range(n)],
            "format": ["paperback", "ebook"] * (n // 2),
            "is_ebook": [0, 1] * (n // 2),
            "num_pages": np.arange(n) + 100.0,
            "publication_year": 2000.0 + np.arange(n) % 14,
            "in_series": [1, 0] * (n // 2),
            "language_code": ["eng"] * n,
            "shelves": [["manga", "read-in-2017"] if i % 2 else ["superheroes"] for i in range(n)],
            "description": ["A synthetic story"] * n,
            "leak_average_rating": np.linspace(2, 5, n),
            "leak_ratings_count": np.arange(n) + 1.0,
        }
    )


@pytest.fixture(scope="session")
def reviews() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    pairs = [(u, b) for u in range(60) for b in range(40)]
    rng.shuffle(pairs)
    pairs = pairs[:1200]
    start = pd.Timestamp("2014-01-01", tz="UTC")
    df = pd.DataFrame(
        {
            "review_id": [f"r{i}" for i in range(len(pairs))],
            "user_id": [f"u{u}" for u, _ in pairs],
            "book_id": [f"b{b}" for _, b in pairs],
            "rating": [
                int(np.clip(np.rint(3 + (u % 3 - 1) + (b % 3 - 1) + rng.normal(0, 0.5)), 1, 5))
                for u, b in pairs
            ],
            "time": start + pd.to_timedelta(np.arange(len(pairs)), unit="D"),
            "review_text": "synthetic text",
            "n_votes": 0,
        }
    )
    return df
