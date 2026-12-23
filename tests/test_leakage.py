"""The features must only see the past."""

import numpy as np
import pandas as pd
import pytest

from goodreads_ratings.features import build_features, clean_shelves, make_training_set
from goodreads_ratings.gbdt import GBDTRater, select_features

CUTOFF = pd.Timestamp("2016-07-01", tz="UTC")


def split(reviews):
    return reviews[reviews.time < CUTOFF], reviews[reviews.time >= CUTOFF]


def test_history_that_overlaps_the_target_is_refused(reviews, books):
    _, target = split(reviews)
    with pytest.raises(AssertionError, match="strictly before"):
        build_features(reviews, target, books)


def test_target_ratings_do_not_change_the_features(reviews, books):
    history, target = split(reviews)
    changed = target.assign(rating=6 - target["rating"], review_text="something else")
    a, b = build_features(history, target, books), build_features(history, changed, books)
    pd.testing.assert_frame_equal(a, b)


def test_training_folds_ignore_everything_after_their_window(reviews, books):
    cutoffs = [pd.Timestamp("2015-07-01", tz="UTC")]
    later = reviews["time"] >= pd.Timestamp("2016-01-01", tz="UTC")
    changed = reviews.assign(rating=np.where(later, 6 - reviews["rating"], reviews["rating"]))
    a, ya, _ = make_training_set(reviews, books, cutoffs, 6, verbose=False)
    b, yb, _ = make_training_set(changed, books, cutoffs, 6, verbose=False)
    pd.testing.assert_frame_equal(a, b)
    np.testing.assert_array_equal(ya, yb)


def test_snapshot_columns_are_dropped_unless_the_audit_asks(reviews, books):
    cols = ["u_mean", "leak_average_rating"]
    assert select_features(cols) == ["u_mean"]
    assert select_features(cols, allow_leak=True) == cols
    history, target = split(reviews)
    X = build_features(history, target, books)
    with pytest.raises(ValueError, match="forbidden"):
        GBDTRater(features=["cf_bias_pred", "leak_average_rating"]).fit(X, target.rating)


def test_shelves_that_name_a_year_are_removed():
    assert clean_shelves(["manga", "read-in-2017", "2016"]) == ["manga"]
    assert clean_shelves(None) == []
