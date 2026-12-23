"""Data loading, cleaning and the temporal split for the Goodreads comics project.

Run as a script to (re)build ``data/processed/``::

    python -m goodreads_ratings.data
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("GOODREADS_DATA_DIR", ROOT / "data"))
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
PREDICTIONS = DATA / "predictions"  # per-row outputs, never committed

REVIEWS_RAW = RAW / "goodreads_reviews_comics_graphic.json.gz"
BOOKS_RAW = RAW / "goodreads_books_comics_graphic.json.gz"

VALID_START = pd.Timestamp("2016-07-01", tz="UTC")
TEST_START = pd.Timestamp("2017-01-01", tz="UTC")
DATE_FMT = "%a %b %d %H:%M:%S %z %Y"

# Generic shelves that say nothing about content (or encode future intent).
GENERIC_SHELVES = {
    "to-read",
    "currently-reading",
    "read",
    "favorites",
    "favourites",
    "owned",
    "books-i-own",
    "to-buy",
    "wish-list",
    "wishlist",
    "default",
    "my-books",
    "library",
    "kindle",
    "ebook",
    "ebooks",
    "owned-books",
    "my-library",
    "did-not-finish",
    "dnf",
    "abandoned",
    "re-read",
}


def _parse_date(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, format=DATE_FMT, errors="coerce", utc=True)


def load_reviews() -> pd.DataFrame:
    """Raw reviews -> cleaned reviews with a ``split`` column."""
    df = pd.read_json(REVIEWS_RAW, lines=True, dtype={"book_id": str})
    n0 = len(df)
    df = df[df["rating"] > 0].copy()  # 0 = shelved without a star rating
    n_rated = len(df)
    df["time"] = _parse_date(df["date_added"])
    df = df.dropna(subset=["time"])
    # A user should review a book once; keep the latest record if duplicated.
    df = df.sort_values("time").drop_duplicates(["user_id", "book_id"], keep="last")
    df["review_text"] = df["review_text"].fillna("").str.strip()
    df["split"] = np.where(
        df["time"] < VALID_START, "train", np.where(df["time"] < TEST_START, "valid", "test")
    )
    cols = [
        "review_id",
        "user_id",
        "book_id",
        "rating",
        "time",
        "review_text",
        "n_votes",
        "n_comments",
        "split",
    ]
    df = df[cols].reset_index(drop=True)
    df.attrs["cleaning"] = {"raw": n0, "rated": n_rated, "final": len(df)}
    return df


def _top_shelves(raw: str, k: int = 8) -> list[str]:
    try:
        shelves = ast.literal_eval(raw) if isinstance(raw, str) else raw
    except (ValueError, SyntaxError):
        return []
    out = [s["name"] for s in shelves if s["name"] not in GENERIC_SHELVES]
    return out[:k]


def _first_author(raw) -> str:
    try:
        authors = ast.literal_eval(raw) if isinstance(raw, str) else raw
        return str(authors[0]["author_id"]) if authors else ""
    except (ValueError, SyntaxError, KeyError, IndexError):
        return ""


def load_books(book_ids: set[str] | None = None) -> pd.DataFrame:
    """Book metadata restricted to fields that are not future-leaking.

    ``average_rating``/``ratings_count``/``text_reviews_count`` are 2017 crawl snapshots
    that aggregate ratings from our validation/test period; they are kept with a
    ``leak_`` prefix only for the leakage audit and never used as model inputs.
    """
    b = pd.read_json(BOOKS_RAW, lines=True, dtype=False)
    b["book_id"] = b["book_id"].astype(str)
    if book_ids is not None:
        b = b[b["book_id"].isin(book_ids)]
    out = pd.DataFrame(
        {
            "book_id": b["book_id"],
            "title": b["title_without_series"],
            "author_id": b["authors"].map(_first_author),
            "publisher": b["publisher"].fillna(""),
            "format": b["format"].str.lower().fillna(""),
            "is_ebook": (b["is_ebook"] == "true").astype(int),
            "num_pages": pd.to_numeric(b["num_pages"], errors="coerce"),
            "publication_year": pd.to_numeric(b["publication_year"], errors="coerce"),
            "in_series": (b["series"].astype(str) != "[]").astype(int),
            "language_code": b["language_code"].fillna(""),
            "shelves": b["popular_shelves"].map(_top_shelves),
            "description": b["description"].fillna(""),
            "leak_average_rating": pd.to_numeric(b["average_rating"], errors="coerce"),
            "leak_ratings_count": pd.to_numeric(b["ratings_count"], errors="coerce"),
        }
    )
    out.loc[(out["publication_year"] < 1800) | (out["publication_year"] > 2018), "publication_year"] = np.nan
    return out.reset_index(drop=True)


def build() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    reviews = load_reviews()
    books = load_books(set(reviews["book_id"]))
    reviews.to_parquet(PROCESSED / "reviews.parquet", index=False)
    books.to_parquet(PROCESSED / "books.parquet", index=False)
    print(reviews.attrs["cleaning"])
    print(reviews["split"].value_counts())
    print(f"books with metadata: {len(books)} / {reviews['book_id'].nunique()}")


def load_processed() -> tuple[pd.DataFrame, pd.DataFrame]:
    return (pd.read_parquet(PROCESSED / "reviews.parquet"), pd.read_parquet(PROCESSED / "books.parquet"))


if __name__ == "__main__":
    build()
