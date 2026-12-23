"""LightGBM rating regressor on leak-free pre-consumption features.

Two levels of API:

* ``GBDTRater``: fit/predict on a feature matrix (from ``goodreads_ratings.features``). Early stopping
  uses the LAST rolling-origin fold of the training period (never validation); the model
  is then refit on all folds with the early-stopped number of rounds.
* ``PreConsumptionModel``: end-to-end ``fit(history_df)`` / ``predict(target_df)``.
  It builds the rolling-origin training set from the history, trains ``GBDTRater`` and
  featurises target rows with the full history. For the final test run::

      hist = reviews[reviews.split != "test"]           # train + valid
      model = PreConsumptionModel(books).fit(hist)
      p_test = model.predict(reviews[reviews.split == "test"])
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from .evaluate import SEED
from .features import build_features, default_cutoffs, make_training_set, shelf_vocab

# Feature groups by column prefix (see the features.py docstring).
FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "cf": ("cf_",),
    "user": ("u_",),
    "item": ("i_",),
    "review": ("rev_",),
    "time": ("time_",),
    "meta": ("meta_", "auth_", "pub_"),
    "shelf": ("shelf_", "ux_shelf_"),
    "leak": ("leak_",),
}

DEFAULT_PARAMS = dict(
    objective="regression",
    learning_rate=0.03,
    num_leaves=63,
    min_data_in_leaf=200,
    feature_fraction=0.7,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=10.0,
    max_bin=255,
    verbose=-1,
    seed=SEED,
    num_threads=0,
)


def select_features(columns, drop_groups=(), allow_leak: bool = False) -> list[str]:
    """Columns minus the given groups. ``leak_*`` is always dropped unless allow_leak."""
    drop = set(drop_groups) | (set() if allow_leak else {"leak"})
    prefixes = tuple(p for g in drop for p in FEATURE_GROUPS[g])
    return [c for c in columns if not (prefixes and c.startswith(prefixes))]


class GBDTRater:
    """LightGBM L2 regressor; optionally learns the residual over the bias model.

    Parameters
    ----------
    residual : if True, target = rating - X[base_col] and prediction = X[base_col] + f(X)
        (base_col defaults to the history-fit user/item bias prediction).
    drop_groups : feature groups to exclude (ablations).
    allow_leak : must be True to use ``leak_*`` columns (leakage audit only).
    """

    def __init__(
        self,
        params: dict | None = None,
        residual: bool = True,
        base_col: str = "cf_bias_pred",
        drop_groups=(),
        allow_leak: bool = False,
        num_boost_round: int = 5000,
        early_stopping_rounds: int = 200,
        refit_scale: float = 1.1,
        features: list[str] | None = None,
    ):
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.residual, self.base_col = residual, base_col
        self.drop_groups, self.allow_leak = tuple(drop_groups), allow_leak
        self.num_boost_round, self.early_stopping_rounds = num_boost_round, early_stopping_rounds
        self.refit_scale, self.features = refit_scale, features

    def _base(self, X: pd.DataFrame) -> np.ndarray:
        return X[self.base_col].to_numpy(float) if self.residual else np.zeros(len(X))

    def fit(self, X: pd.DataFrame, y, fold=None, es_fold: int | None = None, verbose: bool = False):
        """Train with early stopping on rows where ``fold == es_fold`` (default: the last
        fold), then refit on all rows with ``refit_scale * best_iteration`` rounds."""
        y = np.asarray(y, float)
        self.features_ = self.features or select_features(X.columns, self.drop_groups, self.allow_leak)
        if not self.allow_leak and any(c.startswith("leak_") for c in self.features_):
            raise ValueError("leak_* columns are forbidden model inputs (set allow_leak=True for the audit)")
        target = y - self._base(X)
        Xf = X[self.features_]
        if fold is None:  # no time structure given: hold out the last 15% of rows
            fold = np.r_[np.zeros(int(len(X) * 0.85)), np.ones(len(X) - int(len(X) * 0.85))]
        fold = np.asarray(fold)
        es_fold = fold.max() if es_fold is None else es_fold
        tr, es = fold != es_fold, fold == es_fold
        dtr = lgb.Dataset(Xf[tr], target[tr], free_raw_data=False)
        des = lgb.Dataset(Xf[es], target[es], reference=dtr)
        cb = [lgb.early_stopping(self.early_stopping_rounds, verbose=False)]
        if verbose:
            cb.append(lgb.log_evaluation(200))
        m = lgb.train(self.params, dtr, self.num_boost_round, valid_sets=[des], callbacks=cb)
        self.best_iteration_ = int(m.best_iteration)
        self.es_mse_ = float(m.best_score["valid_0"]["l2"])
        self.n_rounds_ = max(50, int(round(self.best_iteration_ * self.refit_scale)))
        self.booster_ = lgb.train(self.params, lgb.Dataset(Xf, target), self.n_rounds_)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        p = self._base(X) + self.booster_.predict(X[self.features_])
        return np.clip(p, 1.0, 5.0)

    def feature_importance(self) -> pd.DataFrame:
        imp = pd.DataFrame(
            {
                "feature": self.features_,
                "gain": self.booster_.feature_importance("gain"),
                "split": self.booster_.feature_importance("split"),
            }
        )
        imp["gain_share"] = imp["gain"] / imp["gain"].sum()
        imp["group"] = imp["feature"].map(
            lambda c: next((g for g, ps in FEATURE_GROUPS.items() if c.startswith(ps)), "extra")
        )
        return imp.sort_values("gain", ascending=False).reset_index(drop=True)


class PreConsumptionModel:
    """End-to-end leak-free pre-consumption rating model (features + GBDT).

    ``fit(history_df)`` builds ``n_folds`` rolling-origin folds of ``horizon_months``
    each, ending at the end of the history; ``predict(target_df)`` featurises the target
    rows with the whole history (target rows must lie after the history).
    """

    def __init__(
        self, books_df: pd.DataFrame, n_folds: int = 4, horizon_months: int = 6, extra=None, **gbdt_kwargs
    ):
        self.books_df, self.n_folds, self.horizon_months = books_df, n_folds, horizon_months
        self.extra, self.gbdt_kwargs = extra, gbdt_kwargs
        self.shelves = shelf_vocab(books_df)

    def fit(self, history_df: pd.DataFrame, verbose: bool = True):
        self.history_ = history_df
        end = history_df["time"].max().normalize() + pd.offsets.MonthBegin(1)
        self.cutoffs_ = default_cutoffs(end, self.n_folds, self.horizon_months)
        X, y, fold = make_training_set(
            history_df,
            self.books_df,
            self.cutoffs_,
            self.horizon_months,
            extra=self.extra,
            shelves=self.shelves,
            verbose=verbose,
        )
        self.gbdt_ = GBDTRater(**self.gbdt_kwargs).fit(X, y, fold)
        return self

    def features(self, target_df: pd.DataFrame) -> pd.DataFrame:
        return build_features(self.history_, target_df, self.books_df, extra=self.extra, shelves=self.shelves)

    def predict(self, target_df: pd.DataFrame) -> np.ndarray:
        return self.gbdt_.predict(self.features(target_df))
