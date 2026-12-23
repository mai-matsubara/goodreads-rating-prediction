"""Shared evaluation protocol. Every model is scored through these functions."""

from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 42


def clip(p) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), 1.0, 5.0)


def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), clip(p)
    err = p - y
    return {
        "MSE": float(np.mean(err**2)),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAE": float(np.mean(np.abs(err))),
        "Acc@round": float(np.mean(np.rint(p) == y)),
    }


def bootstrap_ci(y, p, n_boot: int = 1000, seed: int = SEED) -> tuple[float, float]:
    """95% bootstrap CI of the MSE."""
    y, p = np.asarray(y, float), clip(p)
    se = (p - y) ** 2
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(se), size=(n_boot, len(se)))
    boots = se[idx].mean(axis=1)
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def paired_bootstrap(y, p_new, p_ref, n_boot: int = 1000, seed: int = SEED) -> dict:
    """MSE improvement of p_new over p_ref with a 95% CI and one-sided p-value."""
    y = np.asarray(y, float)
    d = (clip(p_ref) - y) ** 2 - (clip(p_new) - y) ** 2
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    return {
        "delta_MSE": float(d.mean()),
        "ci_low": float(np.percentile(boots, 2.5)),
        "ci_high": float(np.percentile(boots, 97.5)),
        "p_value": float(np.mean(boots <= 0)),
    }


def paired_bootstrap_by_group(y, p_new, p_ref, groups, n_boot: int = 2000, seed: int = SEED) -> dict:
    """Like ``paired_bootstrap``, but resamples whole groups (users) instead of rows.

    One reader contributes many ratings, so rows are not independent; resampling rows
    makes the interval too narrow.
    """
    y = np.asarray(y, float)
    d = (clip(p_ref) - y) ** 2 - (clip(p_new) - y) ** 2
    codes, uniques = pd.factorize(np.asarray(groups))
    total, count = np.bincount(codes, weights=d), np.bincount(codes)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, len(uniques), size=len(uniques))
        boots[b] = total[idx].sum() / count[idx].sum()
    return {
        "delta_MSE": float(d.mean()),
        "ci_low": float(np.percentile(boots, 2.5)),
        "ci_high": float(np.percentile(boots, 97.5)),
        "n_groups": len(uniques),
    }


def segment_labels(train: pd.DataFrame, eval_df: pd.DataFrame, warm_k: int = 5) -> pd.Series:
    """Label each evaluation row by how much history the user/book has in ``train``."""
    uc = train["user_id"].value_counts()
    bc = train["book_id"].value_counts()
    nu = eval_df["user_id"].map(uc).fillna(0).to_numpy()
    nb = eval_df["book_id"].map(bc).fillna(0).to_numpy()
    lab = np.where(
        nu == 0,
        "new user",
        np.where(nb == 0, "new book", np.where((nu >= warm_k) & (nb >= warm_k), "warm", "sparse")),
    )
    return pd.Series(lab, index=eval_df.index, name="segment")


def results_table(y, preds: dict[str, np.ndarray], ci: bool = True) -> pd.DataFrame:
    rows = []
    for name, p in preds.items():
        r = {"model": name, **metrics(y, p)}
        if ci:
            r["MSE 95% CI"] = "[{:.4f}, {:.4f}]".format(*bootstrap_ci(y, p, n_boot=300))
        rows.append(r)
    return pd.DataFrame(rows).set_index("model")


def segment_table(y, preds: dict[str, np.ndarray], segments: pd.Series) -> pd.DataFrame:
    y = np.asarray(y, float)
    seg = segments.to_numpy()
    out = {}
    for name, p in preds.items():
        se = (clip(p) - y) ** 2
        out[name] = pd.Series(se).groupby(seg).mean()
    t = pd.DataFrame(out)
    t["n"] = pd.Series(seg).value_counts()
    return t
