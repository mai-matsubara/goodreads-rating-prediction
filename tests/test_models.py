import numpy as np
import pytest

from goodreads_ratings.baselines import BiasedMF, BiasModel, GlobalMean
from goodreads_ratings.evaluate import (
    metrics,
    paired_bootstrap,
    paired_bootstrap_by_group,
    segment_labels,
)


def test_metrics_clip_to_the_star_range():
    m = metrics([5, 1], [9, -3])
    assert m["MSE"] == 0 and m["Acc@round"] == 1


def test_bias_model_beats_the_mean_on_data_with_biases(reviews):
    train, later = reviews.iloc[:900], reviews.iloc[900:]
    mse = {
        type(m).__name__: metrics(later.rating, m.fit(train).predict(later))["MSE"]
        for m in (GlobalMean(), BiasModel(3, 3))
    }
    assert mse["BiasModel"] < 0.7 * mse["GlobalMean"]


@pytest.mark.parametrize("model", [BiasModel(3, 3), BiasedMF(k=2, n_epochs=3)])
def test_unknown_user_and_book_fall_back_to_the_mean(model, reviews):
    row = reviews.head(1).assign(user_id="nobody", book_id="nothing")
    assert model.fit(reviews).predict(row)[0] == pytest.approx(reviews.rating.mean())


def test_segments(reviews):
    history = reviews.head(1100)
    rows = reviews.tail(1)
    assert segment_labels(history, rows.assign(user_id="new")).iloc[0] == "new user"
    assert segment_labels(history, rows.assign(book_id="new")).iloc[0] == "new book"
    assert segment_labels(history, rows).iloc[0] == "warm"


def test_group_bootstrap_is_wider_when_rows_repeat():
    rng = np.random.default_rng(1)
    gain = np.repeat(rng.normal(0.1, 1, 50), 40)  # 50 readers, 40 identical rows each
    y, ref = np.full(2000, 3.0), np.full(2000, 4.0)
    new = 3 + np.sqrt(np.clip(1 - gain, 0, 4))
    users = np.repeat(np.arange(50), 40)
    rows, readers = paired_bootstrap(y, new, ref), paired_bootstrap_by_group(y, new, ref, users)
    assert readers["delta_MSE"] == pytest.approx(rows["delta_MSE"])
    assert readers["ci_high"] - readers["ci_low"] > 3 * (rows["ci_high"] - rows["ci_low"])
    assert readers["n_groups"] == 50
