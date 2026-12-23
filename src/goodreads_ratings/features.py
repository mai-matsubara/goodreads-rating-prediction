"""Leak-free PRE-consumption features for rating prediction.

Every feature for a target row (user u, book i, time t) is computed from a ``history``
frame that lies strictly before the earliest target timestamp, so the same function
builds

* validation features  : history = train,         target = valid
* test features        : history = train + valid, target = test
* GBDT training rows   : history = reviews < c_k, target = reviews in [c_k, c_k + 6 months)
  for several rolling origins c_k inside the training period (``make_training_set``).

This mirrors the deployment setting: at prediction time the model only knows what
happened before the cutoff (no information from other target-window rows).

Column prefixes define feature groups (used for ablations in ``goodreads_ratings.gbdt``):

==============  ================================================================
``cf_``         bias-model / MF / temporal-bias scores fit on the history
``u_``          user history statistics (counts, mean, std, rating shares, drift)
``i_``          book history statistics
``rev_``        review-writing behaviour of the user / book in the history
``time_``       recency, gaps and Koren-style time deviation
``meta_``       static book metadata (pages, year, format, language, series...)
``auth_``       author-level target encodings (history only) + user x author
``pub_``        publisher-level target encodings + user x publisher
``shelf_``      top shelf tags (multi-hot) and shelf-level target encoding
``ux_shelf_``   user-vs-book shelf affinity (user's past residuals on those shelves)
``leak_``       FORBIDDEN 2017 snapshot columns (leakage audit only)
==============  ================================================================
"""

from __future__ import annotations

import re
from typing import Callable

import numpy as np
import pandas as pd
from numba import njit, prange

from .baselines import BiasedMF, BiasModel
from .evaluate import SEED

DAY = pd.Timedelta(days=1)
YEAR_TAG = re.compile(r"(19|20)\d\d")
FORMATS = [
    "paperback",
    "hardcover",
    "ebook",
    "kindle edition",
    "mass market paperback",
    "comic",
    "comic book",
    "tankobon",
]
LANGS = ["en", "fre", "ind", "spa", "jpn", "ita", "ger", "por"]
BIAS_LAM = 3.0
MF_PARAMS = dict(k=8, reg=0.1, lr=0.007, n_epochs=23)


# --------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------
def clean_shelves(shelves) -> list[str]:
    """Drop shelf names containing a year (e.g. 'read-in-2017'): they encode *when* the
    book was read, which is future information relative to an earlier cutoff."""
    if shelves is None:
        return []
    return [s for s in shelves if not YEAR_TAG.search(s)]


def shelf_vocab(books: pd.DataFrame, k: int = 40) -> list[str]:
    """Fixed top-k shelf vocabulary from the static catalogue (no ratings involved), so
    the multi-hot columns are identical across folds / valid / test."""
    counts = books["shelves"].map(clean_shelves).explode().value_counts()
    return list(counts.index[:k])


def _norm_lang(s: str) -> str:
    return "en" if s.startswith("en") else s


def _cat(values: pd.Series, vocab: list[str]) -> pd.Series:
    """Fixed-vocabulary categorical (unknown -> 'other', missing -> 'missing')."""
    v = values.fillna("").astype(str)
    v = v.where(v.isin(vocab), np.where(v == "", "missing", "other"))
    return pd.Categorical(v, categories=vocab + ["other", "missing"])


def _days(a: pd.Series, b: pd.Series) -> np.ndarray:
    return ((a - b) / DAY).to_numpy(float)


def _map(keys: pd.Series, stats: pd.Series | pd.DataFrame):
    if isinstance(stats, pd.DataFrame):
        return stats.reindex(keys.to_numpy()).reset_index(drop=True)
    return stats.reindex(keys.to_numpy()).to_numpy()


def _rating_shares(df: pd.DataFrame, key: str, prefix: str) -> pd.DataFrame:
    tab = pd.crosstab(df[key], df["rating"], normalize="index")
    tab = tab.reindex(columns=[1, 2, 3, 4, 5], fill_value=0.0)
    tab.columns = [f"{prefix}share_{c}" for c in tab.columns]
    return tab


def _pair_stats(
    h: pd.DataFrame, target: pd.DataFrame, key: str, prefix: str, lam: float = 2.0
) -> pd.DataFrame:
    """User x <key> stats (author / publisher): how this user rated that key before."""
    hh = h[h[key] != ""]
    g = hh.groupby(["user_id", key]).agg(n=("rating", "size"), s=("rating", "sum"), sres=("res", "sum"))
    idx = pd.MultiIndex.from_arrays([target["user_id"], target[key]])
    m = g.reindex(idx)
    n = m["n"].to_numpy()
    return pd.DataFrame(
        {
            f"{prefix}user_n": np.nan_to_num(n),
            f"{prefix}user_mean": m["s"].to_numpy() / n,
            f"{prefix}user_res": m["sres"].to_numpy() / (np.nan_to_num(n) + lam),
        }
    )


def _group_te(h: pd.DataFrame, target: pd.DataFrame, key: str, prefix: str, lam: float = 5.0) -> pd.DataFrame:
    """Leak-free target encoding of a book-level key (author, publisher)."""
    hh = h[h[key] != ""]
    g = hh.groupby(key).agg(
        n=("rating", "size"), mean=("rating", "mean"), sctrl=("ctrl", "sum"), nb=("book_id", "nunique")
    )
    g["ctrl"] = g["sctrl"] / (g["n"] + lam)  # rating - mu - b_u, i.e. leniency-adjusted
    m = g.reindex(target[key].to_numpy())
    return pd.DataFrame(
        {
            f"{prefix}n": np.nan_to_num(m["n"].to_numpy()),
            f"{prefix}mean": m["mean"].to_numpy(),
            f"{prefix}ctrl": m["ctrl"].to_numpy(),
            f"{prefix}n_books": np.nan_to_num(m["nb"].to_numpy()),
        }
    )


# --------------------------------------------------------------------------------------
# Jaccard neighbourhood scores (similarity-based rating prediction)
# --------------------------------------------------------------------------------------
@njit(parallel=True, cache=True)
def _jaccard_knn(q_a, q_b, a_ptr, a_idx, b_ptr, b_idx, b_val, out):
    """For each query (a, b): neighbours = entities c linked to a (CSR a_ptr/a_idx, with
    value v_ac stored in b_val at the same position); similarity sim(b, c) = Jaccard of
    their link sets in the b-side CSR (b_ptr/b_idx). Writes weighted mean of v, sum of
    sims, max sim and the number of neighbours with sim > 0.

    Item-kNN: a = user, b = target item, c = items the user rated.
    User-kNN: a = item, b = target user, c = users who rated the item.
    """
    for r in prange(len(q_a)):
        a, b = q_a[r], q_b[r]
        out[r, 0] = np.nan
        out[r, 1] = 0.0
        out[r, 2] = 0.0
        out[r, 3] = 0.0
        if a < 0 or b < 0:
            continue
        bs, be = b_ptr[b], b_ptr[b + 1]
        nb = be - bs
        num, den, mx, cnt = 0.0, 0.0, 0.0, 0.0
        for p in range(a_ptr[a], a_ptr[a + 1]):
            c = a_idx[p]
            cs, ce = b_ptr[c], b_ptr[c + 1]
            # sorted-array intersection
            i, j, inter = bs, cs, 0
            while i < be and j < ce:
                x, y = b_idx[i], b_idx[j]
                if x == y:
                    inter += 1
                    i += 1
                    j += 1
                elif x < y:
                    i += 1
                else:
                    j += 1
            if inter == 0:
                continue
            sim = inter / (nb + (ce - cs) - inter)
            num += sim * b_val[p]
            den += sim
            cnt += 1.0
            if sim > mx:
                mx = sim
        if den > 0:
            out[r, 0] = num / (den + 0.05)  # light shrinkage towards 0 residual
        out[r, 1] = den
        out[r, 2] = mx
        out[r, 3] = cnt


def _csr(rows: np.ndarray, cols: np.ndarray, vals: np.ndarray, n_rows: int):
    order = np.lexsort((cols, rows))
    rows, cols, vals = rows[order], cols[order], vals[order]
    ptr = np.zeros(n_rows + 1, dtype=np.int64)
    np.add.at(ptr, rows + 1, 1)
    return np.cumsum(ptr), cols.astype(np.int64), vals.astype(np.float64)


def knn_features(h: pd.DataFrame, t: pd.DataFrame) -> dict:
    """Item-kNN and user-kNN Jaccard-weighted averages of the history residuals
    (``h['res']`` = rating - bias prediction)."""
    u, users = pd.factorize(h["user_id"])
    i, items = pd.factorize(h["book_id"])
    res = h["res"].to_numpy(float)
    nu, ni = len(users), len(items)
    u_ptr, u_items, u_res = _csr(u, i, res, nu)  # user -> items
    i_ptr, i_users, i_res = _csr(i, u, res, ni)  # item -> users
    tu = pd.Index(users).get_indexer(t["user_id"]).astype(np.int64)
    ti = pd.Index(items).get_indexer(t["book_id"]).astype(np.int64)
    out_i = np.empty((len(t), 4))
    _jaccard_knn(tu, ti, u_ptr, u_items, i_ptr, i_users, u_res, out_i)  # item-kNN
    out_u = np.empty((len(t), 4))
    _jaccard_knn(ti, tu, i_ptr, i_users, u_ptr, u_items, i_res, out_u)  # user-kNN
    return {
        "cf_iknn_res": out_i[:, 0],
        "cf_iknn_simsum": out_i[:, 1],
        "cf_iknn_simmax": out_i[:, 2],
        "cf_iknn_nnb": out_i[:, 3],
        "cf_uknn_res": out_u[:, 0],
        "cf_uknn_simsum": out_u[:, 1],
        "cf_uknn_simmax": out_u[:, 2],
        "cf_uknn_nnb": out_u[:, 3],
    }


# --------------------------------------------------------------------------------------
# temporal bias model
# --------------------------------------------------------------------------------------
class TemporalBiasModel:
    """Koren (2009)-style time-aware baseline predictor:

        r_ui(t) = mu + b_bin(t) + b_u + alpha_u * dev_u(t) + b_i + b_{i,bin(t)}

    ``dev_u(t) = sign(t - t_u) |t - t_u|^beta`` (days, standardised) captures drift of a
    user's leniency; ``b_bin`` / ``b_{i,bin}`` capture global / per-item drift over
    ``bin_months``-wide bins. Future timestamps use the last observed bin. Fit by
    alternating closed-form ridge updates.
    """

    name = "Temporal bias"

    def __init__(
        self,
        lam_u=3.0,
        lam_i=3.0,
        lam_ib=20.0,
        lam_a=50.0,
        bin_months=6,
        beta=0.4,
        user_drift=True,
        n_iter=15,
    ):
        self.lam_u, self.lam_i, self.lam_ib, self.lam_a = lam_u, lam_i, lam_ib, lam_a
        self.bin_months, self.beta, self.user_drift, self.n_iter = bin_months, beta, user_drift, n_iter

    def _bin(self, t: pd.Series) -> np.ndarray:
        months = t.dt.year.to_numpy() * 12 + t.dt.month.to_numpy() - 1
        return np.minimum((months - self.m0) // self.bin_months, self.n_bins - 1).clip(0)

    def _dev(self, users: pd.Series, t: pd.Series) -> np.ndarray:
        tu = users.map(self.t_u)
        d = ((t - tu) / DAY).to_numpy(float)
        d = np.sign(d) * np.abs(d) ** self.beta / self.dev_scale
        return np.nan_to_num(d)

    def fit(self, train: pd.DataFrame):
        t = train["time"]
        months = t.dt.year.to_numpy() * 12 + t.dt.month.to_numpy() - 1
        self.m0 = int(months.min())
        self.n_bins = int((months.max() - self.m0) // self.bin_months) + 1
        b = self._bin(t)
        self.mu = float(train["rating"].mean())
        u, self.users = pd.factorize(train["user_id"])
        i, self.items = pd.factorize(train["book_id"])
        self.t_u = t.groupby(train["user_id"].to_numpy()).apply(lambda s: s.mean())
        raw = ((t - train["user_id"].map(self.t_u)) / DAY).to_numpy(float)
        dev = np.sign(raw) * np.abs(raw) ** self.beta
        self.dev_scale = float(dev.std()) or 1.0
        dev = dev / self.dev_scale
        ib = i * self.n_bins + b  # item-bin cell id
        r = train["rating"].to_numpy(float) - self.mu
        nu, ni = len(self.users), len(self.items)
        bu, bi, a = np.zeros(nu), np.zeros(ni), np.zeros(nu)
        bb, bib = np.zeros(self.n_bins), np.zeros(ni * self.n_bins)
        cu, ci, cb = (
            np.bincount(u, minlength=nu),
            np.bincount(i, minlength=ni),
            np.bincount(b, minlength=self.n_bins),
        )
        cib = np.bincount(ib, minlength=ni * self.n_bins)
        for _ in range(self.n_iter):
            bb = np.bincount(b, weights=r - bu[u] - a[u] * dev - bi[i] - bib[ib], minlength=self.n_bins) / (
                cb + 1.0
            )
            bu = np.bincount(u, weights=r - bb[b] - a[u] * dev - bi[i] - bib[ib], minlength=nu) / (
                cu + self.lam_u
            )
            if self.user_drift:
                res = r - bb[b] - bu[u] - bi[i] - bib[ib]
                a = np.bincount(u, weights=res * dev, minlength=nu) / (
                    np.bincount(u, weights=dev**2, minlength=nu) + self.lam_a
                )
            bi = np.bincount(i, weights=r - bb[b] - bu[u] - a[u] * dev - bib[ib], minlength=ni) / (
                ci + self.lam_i
            )
            bib = np.bincount(
                ib, weights=r - bb[b] - bu[u] - a[u] * dev - bi[i], minlength=ni * self.n_bins
            ) / (cib + self.lam_ib)
        self.bu, self.bi, self.a, self.bb = bu, bi, a, bb
        self.bib = bib.reshape(ni, self.n_bins)
        self.uidx = pd.Series(np.arange(nu), index=self.users)
        self.iidx = pd.Series(np.arange(ni), index=self.items)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        u = df["user_id"].map(self.uidx).to_numpy()
        i = df["book_id"].map(self.iidx).to_numpy()
        ku, ki = ~np.isnan(u), ~np.isnan(i)
        u0, i0 = np.nan_to_num(u).astype(int), np.nan_to_num(i).astype(int)
        b = self._bin(df["time"])
        dev = self._dev(df["user_id"], df["time"])
        p = self.mu + self.bb[b]
        p += np.where(ku, self.bu[u0] + self.a[u0] * dev, 0.0)
        p += np.where(ki, self.bi[i0] + self.bib[i0, b], 0.0)
        return p


# --------------------------------------------------------------------------------------
# main feature builder
# --------------------------------------------------------------------------------------
def build_features(
    history_df: pd.DataFrame,
    target_df: pd.DataFrame,
    books_df: pd.DataFrame,
    extra: pd.DataFrame | Callable | None = None,
    shelves: list[str] | None = None,
    seed: int = SEED,
    verbose: bool = False,
) -> pd.DataFrame:
    """Features for every row of ``target_df`` using only ``history_df``.

    Parameters
    ----------
    history_df : reviews strictly before the first target timestamp (columns of
        ``data/processed/reviews.parquet``).
    target_df : rows to featurise (needs user_id, book_id, time; rating is not used).
    books_df : processed book metadata (``leak_*`` columns are copied with their prefix
        for the leakage audit; ``goodreads_ratings.gbdt`` refuses them unless ``allow_leak=True``).
    extra : optional extra features, either a DataFrame indexed like ``target_df`` or a
        callable ``extra(history_df, target_df) -> DataFrame`` (e.g. text profiles).
    shelves : fixed shelf vocabulary (default ``shelf_vocab(books_df)``).

    Returns a DataFrame indexed like ``target_df``.
    """
    if len(history_df) and len(target_df):
        assert history_df["time"].max() < target_df["time"].min(), (
            "history must lie strictly before the target rows"
        )
    shelves = shelves if shelves is not None else shelf_vocab(books_df)
    bk = books_df.set_index("book_id")
    bmeta = bk[["author_id", "publisher"]]

    h = history_df[["user_id", "book_id", "rating", "time", "review_text", "n_votes"]].copy()
    h = h.join(bmeta, on="book_id")
    h[["author_id", "publisher"]] = h[["author_id", "publisher"]].fillna("")
    h["rev_len"] = np.log1p(h["review_text"].str.len().to_numpy())
    h = h.drop(columns="review_text")
    cutoff = h["time"].max()

    t = target_df[["user_id", "book_id", "time"]].reset_index(drop=True).join(bmeta, on="book_id")
    t[["author_id", "publisher"]] = t[["author_id", "publisher"]].fillna("")
    F = {}

    # ---- collaborative scores ----------------------------------------------------------
    bias = BiasModel(BIAS_LAM, BIAS_LAM).fit(h)
    mu = bias.mu
    h["res"] = h["rating"].to_numpy() - bias.predict(h)
    h["ctrl"] = h["rating"].to_numpy() - mu - bias.user_bias(h["user_id"])
    F["cf_bias_pred"] = bias.predict(t)
    F["cf_bu"] = np.where(t["user_id"].isin(bias.bu.index), bias.user_bias(t["user_id"]), np.nan)
    F["cf_bi"] = np.where(t["book_id"].isin(bias.bi.index), bias.item_bias(t["book_id"]), np.nan)
    mf = BiasedMF(seed=seed, **MF_PARAMS).fit(h)
    mf_pred = mf.predict(t)
    both = t["user_id"].isin(mf.uidx.index).to_numpy() & t["book_id"].isin(mf.iidx.index).to_numpy()
    F["cf_mf_pred"] = mf_pred
    F["cf_mf_dot"] = np.where(
        both,
        mf_pred
        - mf.mu
        - np.nan_to_num(t["user_id"].map(pd.Series(mf.bu, index=mf.users)).to_numpy())
        - np.nan_to_num(t["book_id"].map(pd.Series(mf.bi, index=mf.items)).to_numpy()),
        np.nan,
    )
    F["cf_tbias_pred"] = TemporalBiasModel().fit(h).predict(t)
    F.update(knn_features(h, t))

    # ---- user statistics ----------------------------------------------------------------
    hs = h.sort_values("time")
    gu = hs.groupby("user_id")
    ust = gu.agg(
        n=("rating", "size"),
        mean=("rating", "mean"),
        std=("rating", "std"),
        first=("time", "min"),
        last=("time", "max"),
        tmean=("time", "mean"),
        rev_len=("rev_len", "mean"),
        votes=("n_votes", "mean"),
        res_std=("res", "std"),
        nb_auth=("author_id", "nunique"),
    )
    ust["recent10"] = gu["rating"].apply(lambda s: s.iloc[-10:].mean())
    ust["last1"] = gu["rating"].last()
    rec = h[h["time"] >= cutoff - 180 * DAY].groupby("user_id")["rating"].agg(["size", "mean"])
    m = _map(t["user_id"], ust)
    n_u = np.nan_to_num(m["n"].to_numpy())
    F["u_n"] = n_u
    F["u_mean"] = m["mean"].to_numpy()
    F["u_mean_shrunk"] = (m["mean"].fillna(mu).to_numpy() * n_u + mu * 5) / (n_u + 5)
    F["u_std"] = m["std"].to_numpy()
    F["u_res_std"] = m["res_std"].to_numpy()
    F["u_recent10_mean"] = m["recent10"].to_numpy()
    F["u_last_rating"] = m["last1"].to_numpy()
    F["u_drift_recent_minus_all"] = m["recent10"].to_numpy() - m["mean"].to_numpy()
    F["u_n_last180"] = np.nan_to_num(rec["size"].reindex(t["user_id"].to_numpy()).to_numpy())
    F["u_mean_last180"] = rec["mean"].reindex(t["user_id"].to_numpy()).to_numpy()
    F["u_n_authors"] = np.nan_to_num(m["nb_auth"].to_numpy())
    F["time_u_days_since_last"] = _days(t["time"], m["last"])
    F["time_u_days_since_first"] = _days(t["time"], m["first"])
    span = (m["last"] - m["first"]) / DAY
    F["u_rate_per_30d"] = n_u / (span.to_numpy(float) / 30 + 1)
    dev = _days(t["time"], m["tmean"])
    F["time_u_dev"] = np.sign(dev) * np.abs(dev) ** 0.4  # Koren dev_u(t)
    F["rev_u_len_mean"] = m["rev_len"].to_numpy()
    F["rev_u_votes_mean"] = m["votes"].to_numpy()
    for c, v in _map(t["user_id"], _rating_shares(h, "user_id", "u_")).items():
        F[c] = v.to_numpy()

    # ---- book statistics ----------------------------------------------------------------
    gi = hs.groupby("book_id")
    ist = gi.agg(
        n=("rating", "size"),
        mean=("rating", "mean"),
        std=("rating", "std"),
        first=("time", "min"),
        last=("time", "max"),
        rev_len=("rev_len", "mean"),
        ctrl=("ctrl", "mean"),
    )
    ist["recent10"] = gi["rating"].apply(lambda s: s.iloc[-10:].mean())
    irec = h[h["time"] >= cutoff - 180 * DAY].groupby("book_id")["rating"].agg(["size", "mean"])
    m = _map(t["book_id"], ist)
    n_i = np.nan_to_num(m["n"].to_numpy())
    F["i_n"] = n_i
    F["i_mean"] = m["mean"].to_numpy()
    F["i_mean_shrunk"] = (m["mean"].fillna(mu).to_numpy() * n_i + mu * 5) / (n_i + 5)
    F["i_std"] = m["std"].to_numpy()
    F["i_ctrl_mean"] = m["ctrl"].to_numpy()
    F["i_recent10_mean"] = m["recent10"].to_numpy()
    F["i_n_last180"] = np.nan_to_num(irec["size"].reindex(t["book_id"].to_numpy()).to_numpy())
    F["i_mean_last180"] = irec["mean"].reindex(t["book_id"].to_numpy()).to_numpy()
    F["time_i_days_since_first"] = _days(t["time"], m["first"])
    F["time_i_days_since_last"] = _days(t["time"], m["last"])
    F["rev_i_len_mean"] = m["rev_len"].to_numpy()
    for c, v in _map(t["book_id"], _rating_shares(h, "book_id", "i_")).items():
        F[c] = v.to_numpy()

    # ---- static metadata ------------------------------------------------------------------
    meta = bk.reindex(t["book_id"].to_numpy())
    year = meta["publication_year"].to_numpy(float)
    F["meta_num_pages"] = meta["num_pages"].to_numpy(float)
    F["meta_pub_year"] = year
    F["meta_book_age"] = t["time"].dt.year.to_numpy() - year
    F["meta_is_ebook"] = meta["is_ebook"].to_numpy(float)
    F["meta_in_series"] = meta["in_series"].to_numpy(float)
    F["meta_desc_len"] = np.log1p(meta["description"].fillna("").str.len().to_numpy(float))
    F["meta_title_len"] = meta["title"].fillna("").str.len().to_numpy(float)
    F["meta_has_metadata"] = t["book_id"].isin(bk.index).to_numpy(float)
    F["meta_format"] = _cat(meta["format"].reset_index(drop=True), FORMATS)
    F["meta_lang"] = _cat(meta["language_code"].fillna("").map(_norm_lang).reset_index(drop=True), LANGS)

    # ---- author / publisher ----------------------------------------------------------------
    for key, pre in [("author_id", "auth_"), ("publisher", "pub_")]:
        for c, v in _group_te(h, t, key, pre).items():
            F[c] = v.to_numpy()
        for c, v in _pair_stats(h, t, key, pre).items():
            F[c] = v.to_numpy()

    # ---- shelves ---------------------------------------------------------------------------
    book_sh = bk["shelves"].map(clean_shelves)
    tsh = book_sh.reindex(t["book_id"].to_numpy()).reset_index(drop=True)
    F["shelf_n_tags"] = tsh.map(lambda s: len(s) if isinstance(s, list) else np.nan).to_numpy(float)
    sh_set = tsh.map(lambda s: set(s) if isinstance(s, list) else set())
    for s in shelves:
        F[f"shelf_{s}"] = sh_set.map(lambda x, s=s: s in x).to_numpy(np.int8)
    # history rows exploded by shelf
    hx = h[["user_id", "book_id", "rating", "res"]].join(book_sh.rename("shelf"), on="book_id")
    hx = hx.explode("shelf").dropna(subset=["shelf"])
    sst = hx.groupby("shelf").agg(n=("rating", "size"), s=("res", "sum"))
    sst["te"] = sst["s"] / (sst["n"] + 20.0)
    tx = tsh.rename("shelf").explode().dropna().to_frame()
    tx["row"] = tx.index
    tx = tx.join(t["user_id"], on="row")
    tx["shelf_te"] = sst["te"].reindex(tx["shelf"].to_numpy()).to_numpy()
    F["shelf_te_mean"] = tx.groupby("row")["shelf_te"].mean().reindex(range(len(t))).to_numpy()
    F["shelf_te_max"] = tx.groupby("row")["shelf_te"].max().reindex(range(len(t))).to_numpy()
    ush = hx.groupby(["user_id", "shelf"]).agg(n=("rating", "size"), s=("res", "sum"), r=("rating", "sum"))
    mm = ush.reindex(pd.MultiIndex.from_arrays([tx["user_id"], tx["shelf"]]))
    tx["un"], tx["us"], tx["ur"] = (
        np.nan_to_num(mm["n"].to_numpy()),
        np.nan_to_num(mm["s"].to_numpy()),
        np.nan_to_num(mm["r"].to_numpy()),
    )
    agg = (
        tx.groupby("row")
        .agg(un=("un", "sum"), us=("us", "sum"), ur=("ur", "sum"), unmax=("un", "max"))
        .reindex(range(len(t)))
    )
    F["ux_shelf_aff"] = (agg["us"] / (agg["un"] + 5.0)).to_numpy()
    F["ux_shelf_mean"] = (agg["ur"] / agg["un"].replace(0, np.nan)).to_numpy()
    F["ux_shelf_frac"] = agg["unmax"].to_numpy() / np.where(n_u > 0, n_u, np.nan)
    F["ux_shelf_n"] = agg["unmax"].to_numpy()

    # ---- leakage-audit columns (never used unless allow_leak=True) --------------------------
    F["leak_average_rating"] = meta["leak_average_rating"].to_numpy(float)
    F["leak_ratings_count"] = np.log1p(meta["leak_ratings_count"].to_numpy(float))

    X = pd.DataFrame(F)
    X.index = target_df.index
    if extra is not None:
        ex = extra(history_df, target_df) if callable(extra) else extra
        X = X.join(ex.reindex(target_df.index))
    return X


# --------------------------------------------------------------------------------------
# rolling-origin training set
# --------------------------------------------------------------------------------------
def default_cutoffs(
    history_end: pd.Timestamp, n_folds: int = 4, horizon_months: int = 6
) -> list[pd.Timestamp]:
    """Rolling origins c_k such that the last target window [c_k, c_k + horizon) ends at
    ``history_end`` (e.g. history < 2016-07-01 -> 2014-07, 2015-01, 2015-07, 2016-01)."""
    end = pd.Timestamp(history_end)
    return [end - pd.DateOffset(months=horizon_months * (n_folds - k)) for k in range(n_folds)]


def make_training_set(
    reviews: pd.DataFrame,
    books_df: pd.DataFrame,
    cutoffs: list[pd.Timestamp],
    horizon_months: int = 6,
    extra: Callable | None = None,
    shelves: list[str] | None = None,
    verbose: bool = True,
):
    """Stack out-of-time examples: for each cutoff c, history = reviews < c and target =
    reviews in [c, c + horizon). Returns (X, y, fold) with fold = 0..len(cutoffs)-1."""
    shelves = shelves if shelves is not None else shelf_vocab(books_df)
    Xs, ys, folds = [], [], []
    for k, c in enumerate(cutoffs):
        end = c + pd.DateOffset(months=horizon_months)
        hist = reviews[reviews["time"] < c]
        tgt = reviews[(reviews["time"] >= c) & (reviews["time"] < end)]
        X = build_features(hist, tgt, books_df, extra=extra, shelves=shelves)
        Xs.append(X)
        ys.append(tgt["rating"].to_numpy(float))
        folds.append(np.full(len(tgt), k))
        if verbose:
            print(f"  fold {k}: history < {c.date()} ({len(hist):,}) -> target {len(tgt):,}")
    return pd.concat(Xs, ignore_index=True), np.concatenate(ys), np.concatenate(folds)
