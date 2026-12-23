"""Review-text models for the Goodreads comics project.

Two settings (cf. Sachdeva & McAuley, SIGIR 2020, "How useful are reviews for recommendation?"):

* POST-consumption: the target review text is known. TF-IDF (1-2 gram) Ridge regression on the
  text, plus hybrids with the user/item bias model. This is an upper bound on how much of the
  rating "lives in" what the user writes; it is NOT usable for recommendation.
* PRE-consumption: only reviews written strictly before the prediction time are available.
  HFT-inspired (McAuley & Leskovec, RecSys 2013) but simple: every past review is mapped into a
  shared LSA space (TF-IDF -> TruncatedSVD); users and books get profile vectors from their past
  reviews (books also from their publisher description), and a Ridge model on
  [u * b, u, b, cosines] predicts the residual of the bias model.

Public helpers:

* ``fit_post_consumption(train_df) -> PostConsumptionModel`` and ``model.predict(df)``
* ``text_profile_features(history_df, target_df, books_df=None) -> pd.DataFrame``
  (index-aligned with ``target_df``, leak-free: uses only ``history_df``)
* ``TextProfiler`` / ``ProfileResidualModel`` for the full pre-consumption model.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge

from .baselines import BiasModel, GlobalMean
from .evaluate import SEED

MAX_CHARS = 3000  # truncate very long reviews (median 251 chars) for speed

# --------------------------------------------------------------------------------------
# Text helpers
# --------------------------------------------------------------------------------------

_SPOILER = re.compile(r"\(view spoiler\)\[|\(hide spoiler\)\]")


def clean_text(s: pd.Series) -> pd.Series:
    return s.fillna("").str.slice(0, MAX_CHARS).str.replace(_SPOILER, " ", regex=True)


def make_tfidf(max_features: int = 200_000, min_df: int = 5, ngram_range=(1, 2)) -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=True,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=0.5,
        max_features=max_features,
        sublinear_tf=True,
        dtype=np.float32,
        token_pattern=r"(?u)\b[a-z][a-z']+\b|\b\d+\b",
    )


def ridge(alpha: float, **kw) -> Ridge:
    return Ridge(alpha=alpha, solver="sparse_cg", tol=1e-4, max_iter=500, **kw)


# A tiny, hand-written opinion lexicon (subset in the spirit of Hu & Liu 2004) used only as a
# deliberately weak "sentiment-lexicon" baseline; no external package is required.
POS_WORDS = """love loved loving lovely amazing awesome excellent fantastic great best beautiful
beautifully brilliant wonderful perfect perfectly enjoyed enjoy enjoyable fun favorite favourite
gorgeous stunning masterpiece incredible superb recommend recommended hilarious charming
delightful touching moving fascinating compelling engaging glad happy good nice cool fresh
clever smart powerful impressive outstanding epic""".split()
NEG_WORDS = """bad boring bored worst awful terrible horrible hate hated disappointing disappointed
disappointment dull poor poorly weak mess messy confusing confused annoying stupid waste wasted
meh mediocre bland flat lame pointless ugly tedious slow problem problems unfortunately sadly
cliche cliched predictable shallow forgettable overrated ridiculous worse nothing""".split()


def length_features(text: pd.Series) -> np.ndarray:
    t = text.fillna("")
    n_char = t.str.len().to_numpy(float)
    n_word = t.str.count(r"\S+").to_numpy(float)
    excl = t.str.count("!").to_numpy(float)
    return np.column_stack([np.log1p(n_char), np.log1p(n_word), np.log1p(excl), (n_char == 0).astype(float)])


def lexicon_features(text: pd.Series) -> np.ndarray:
    cv = CountVectorizer(vocabulary=sorted(set(POS_WORDS) | set(NEG_WORDS)), lowercase=True)
    X = cv.transform(text.fillna(""))
    vocab = cv.get_feature_names_out()
    pos = np.isin(vocab, POS_WORDS)
    p = np.asarray(X[:, pos].sum(1)).ravel()
    n = np.asarray(X[:, ~pos].sum(1)).ravel()
    # sentiment score in [-1, 1] plus raw counts (log) and "no opinion word" flag
    score = (p - n) / np.maximum(p + n, 1)
    return np.column_stack([score, np.log1p(p), np.log1p(n), ((p + n) == 0).astype(float)])


class DenseLinear:
    """LinearRegression on a small dense feature function of the review text."""

    def __init__(self, featurizer, name: str):
        self.featurizer, self.name = featurizer, name

    def fit(self, train: pd.DataFrame):
        self.lr = LinearRegression().fit(self.featurizer(train["review_text"]), train["rating"])
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.lr.predict(self.featurizer(df["review_text"]))


# --------------------------------------------------------------------------------------
# POST-consumption models (target review text known)
# --------------------------------------------------------------------------------------


class PostConsumptionModel:
    """TF-IDF (1-2 gram) Ridge on the target review text, optionally hybrid with the bias model.

    mode="text":     r ~ w0 + w . tfidf(text)
    mode="residual": r ~ [mu + b_u + b_i] + w . tfidf(text)    (Ridge on the in-sample bias residual)
    mode="joint":    r ~ w0 + w . tfidf(text) + b_u + b_i, all fit jointly in one sparse Ridge
                     (user/book one-hot columns scaled by ``id_scale`` to set their own penalty).
    """

    def __init__(
        self,
        mode: str = "text",
        alpha: float = 3.0,
        lam: float = 3.0,
        id_scale: float = 1.0,
        vectorizer: TfidfVectorizer | None = None,
    ):
        self.mode, self.alpha, self.lam, self.id_scale = mode, alpha, lam, id_scale
        self.vec = vectorizer

    @property
    def name(self) -> str:
        return {
            "text": "TF-IDF ridge (text only)",
            "residual": "Bias + TF-IDF ridge on residual",
            "joint": "Joint ridge: TF-IDF + user/book ids",
        }[self.mode]

    def _text(self, df, X=None):
        return X if X is not None else self.vec.transform(clean_text(df["review_text"]))

    def _ids(self, df):
        u = df["user_id"].map(self.uidx).to_numpy()
        i = df["book_id"].map(self.iidx).to_numpy()
        n = len(df)

        def onehot(idx, size):
            ok = ~np.isnan(idx)
            rows = np.arange(n)[ok]
            return sp.csr_matrix(
                (np.full(ok.sum(), self.id_scale, np.float32), (rows, idx[ok].astype(int))), shape=(n, size)
            )

        return sp.hstack([onehot(u, len(self.uidx)), onehot(i, len(self.iidx))], format="csr")

    def fit(self, train: pd.DataFrame, X: sp.spmatrix | None = None):
        """``X`` optionally passes a precomputed tfidf matrix (rows aligned with ``train``)."""
        if self.vec is None:
            self.vec = make_tfidf()
            X = self.vec.fit_transform(clean_text(train["review_text"]))
        X = self._text(train, X)
        y = train["rating"].to_numpy(float)
        if self.mode == "residual":
            self.bias = BiasModel(self.lam, self.lam).fit(train)
            y = y - self.bias.predict(train)
        elif self.mode == "joint":
            self.uidx = pd.Series(np.arange(train["user_id"].nunique()), index=train["user_id"].unique())
            self.iidx = pd.Series(np.arange(train["book_id"].nunique()), index=train["book_id"].unique())
            X = sp.hstack([X, self._ids(train)], format="csr")
        self.m = ridge(self.alpha).fit(X, y)
        return self

    def predict(self, df: pd.DataFrame, X: sp.spmatrix | None = None) -> np.ndarray:
        X = self._text(df, X)
        if self.mode == "joint":
            X = sp.hstack([X, self._ids(df)], format="csr")
        p = self.m.predict(X)
        if self.mode == "residual":
            p = p + self.bias.predict(df)
        return p

    def top_ngrams(self, k: int = 20) -> pd.DataFrame:
        names = self.vec.get_feature_names_out()
        w = self.m.coef_[: len(names)]
        o = np.argsort(w)
        return pd.concat(
            [
                pd.DataFrame({"ngram": names[o[::-1][:k]], "weight": w[o[::-1][:k]], "sign": "positive"}),
                pd.DataFrame({"ngram": names[o[:k]], "weight": w[o[:k]], "sign": "negative"}),
            ],
            ignore_index=True,
        )


def fit_post_consumption(
    train_df: pd.DataFrame, mode: str = "joint", alpha: float = 3.0, **kw
) -> PostConsumptionModel:
    """Fit a post-consumption model (default: the best hybrid on valid)."""
    return PostConsumptionModel(mode=mode, alpha=alpha, **kw).fit(train_df)


# --------------------------------------------------------------------------------------
# PRE-consumption text profiles (only reviews written before the prediction time)
# --------------------------------------------------------------------------------------


def _row_normalize(M: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(M, axis=1, keepdims=True)
    return M / np.maximum(n, 1e-12)


def _group_mean(codes: np.ndarray, M: np.ndarray, n: int, weights: np.ndarray | None = None):
    W = np.ones(len(codes)) if weights is None else weights
    S = np.zeros((n, M.shape[1]))
    np.add.at(S, codes, M * W[:, None])
    return S


class TextProfiler:
    """Shared LSA space + user/book text profiles built from a history window.

    ``fit(history, books)`` learns the TF-IDF vocabulary, the TruncatedSVD projection and a
    text->rating Ridge (2-fold cross-fitted so each history review gets an out-of-fold
    "text-implied rating"). ``build(history)`` computes profiles from any history window in
    that fixed space, so profile dimensions are comparable across windows (needed to train a
    model on one window and apply it on a later one).
    """

    def __init__(
        self,
        k: int = 64,
        max_features: int = 100_000,
        alpha: float = 3.0,
        shrink: float = 2.0,
        seed: int = SEED,
    ):
        self.k, self.max_features, self.alpha, self.shrink, self.seed = k, max_features, alpha, shrink, seed

    # ---- fitting the space -------------------------------------------------------------
    def fit(self, history: pd.DataFrame, books: pd.DataFrame | None = None):
        text = clean_text(history["review_text"])
        self.vec = make_tfidf(max_features=self.max_features)
        X = self.vec.fit_transform(text)
        self.svd = TruncatedSVD(self.k, algorithm="randomized", n_iter=4, random_state=self.seed).fit(X)
        # cross-fitted text -> rating model (out-of-fold predictions for fit-set reviews)
        y = history["rating"].to_numpy(float)
        rng = np.random.default_rng(self.seed)
        fold = rng.integers(0, 2, len(y))
        self.text_models = []
        oof = np.zeros(len(y))
        for f in (0, 1):
            m = ridge(self.alpha).fit(X[fold != f], y[fold != f])
            oof[fold == f] = m.predict(X[fold == f])
            self.text_models.append(m)
        self._oof = pd.Series(oof, index=history["review_id"].to_numpy())
        self._X_cache = (history["review_id"].to_numpy(), X)
        self.books_desc = None
        if books is not None:
            desc = books[books["description"].str.len() > 0]
            D = self.svd.transform(self.vec.transform(clean_text(desc["description"])))
            self.books_desc = pd.DataFrame(_row_normalize(D), index=desc["book_id"].to_numpy())
        return self

    def _transform(self, history: pd.DataFrame):
        ids, Xc = self._X_cache
        if len(ids) == len(history) and np.array_equal(ids, history["review_id"].to_numpy()):
            X = Xc
        else:
            X = self.vec.transform(clean_text(history["review_text"]))
        Z = _row_normalize(self.svd.transform(X))
        t = np.mean([m.predict(X) for m in self.text_models], axis=0)
        known = history["review_id"].map(self._oof)
        t = np.where(known.notna(), known.to_numpy(), t)
        return Z, t

    # ---- building profiles from a history window ----------------------------------------
    def build(self, history: pd.DataFrame):
        Z, t = self._transform(history)
        r = history["rating"].to_numpy(float)
        self.mu = float(r.mean())
        u, users = pd.factorize(history["user_id"])
        b, books = pd.factorize(history["book_id"])
        nu, nb = np.bincount(u), np.bincount(b)
        self.uidx = pd.Series(np.arange(len(users)), index=users)
        self.bidx = pd.Series(np.arange(len(books)), index=books)
        self.U = _row_normalize(_group_mean(u, Z, len(users)))  # what the user writes about
        self.B = _row_normalize(_group_mean(b, Z, len(books)))  # what readers say about the book
        # "taste" directions: rating-centred sums (what the user rates above/below their mean)
        ru = np.bincount(u, weights=r) / nu
        self.Utaste = _group_mean(u, Z, len(users), r - ru[u]) / (nu[:, None] + self.shrink)
        rb = np.bincount(b, weights=r) / nb
        self.Btaste = _group_mean(b, Z, len(books), r - rb[b]) / (nb[:, None] + self.shrink)
        # text-implied ratings (shrunk to the global mean) and text "leniency" (rating - text)
        s = self.shrink
        self.u_text = (np.bincount(u, weights=t) + s * self.mu) / (nu + s)
        self.b_text = (np.bincount(b, weights=t) + s * self.mu) / (nb + s)
        self.u_gap = np.bincount(u, weights=r - t) / (nu + s)
        self.b_gap = np.bincount(b, weights=r - t) / (nb + s)
        self.u_len = np.bincount(u, weights=np.log1p(history["review_text"].str.len().to_numpy())) / nu
        self.nu, self.nb = nu, nb
        return self

    def _lookup(self, df):
        ui = df["user_id"].map(self.uidx).to_numpy()
        bi = df["book_id"].map(self.bidx).to_numpy()
        ku, kb = ~np.isnan(ui), ~np.isnan(bi)
        return np.nan_to_num(ui).astype(int), np.nan_to_num(bi).astype(int), ku, kb

    def vectors(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        """Profile vectors for target rows (zeros when the user/book has no history).

        The book vector falls back to its description embedding when it has no past reviews.
        """
        u0, b0, ku, kb = self._lookup(df)
        U = np.where(ku[:, None], self.U[u0], 0.0)
        Ut = np.where(ku[:, None], self.Utaste[u0], 0.0)
        B = np.where(kb[:, None], self.B[b0], 0.0)
        Bt = np.where(kb[:, None], self.Btaste[b0], 0.0)
        D = np.zeros_like(B)
        if self.books_desc is not None:
            d = self.books_desc.reindex(df["book_id"].to_numpy())
            has = d.notna().all(1).to_numpy()
            D[has] = d.to_numpy()[has]
        Bc = np.where(kb[:, None], B, D)  # review profile, else description
        return {"U": U, "Utaste": Ut, "B": Bc, "Btaste": Bt, "D": D, "ku": ku, "kb": kb}

    def features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Rotation-invariant scalar features (safe to join into other models)."""
        v = self.vectors(df)
        u0, b0, ku, kb = self._lookup(df)

        def cos(a, b):
            return np.einsum("ij,ij->i", a, b)

        f = pd.DataFrame(index=df.index)
        f["txt_cos_user_book"] = np.where(ku & kb, cos(v["U"], v["B"]), np.nan)
        f["txt_cos_user_desc"] = np.where(ku & v["D"].any(1), cos(v["U"], v["D"]), np.nan)
        f["txt_taste_user_book"] = np.where(ku, cos(v["Utaste"], v["B"]), np.nan) * 10
        f["txt_taste_book_user"] = np.where(ku & kb, cos(v["Btaste"], v["U"]), np.nan) * 10
        f["txt_user_text_rating"] = np.where(ku, self.u_text[u0], np.nan)
        f["txt_book_text_rating"] = np.where(kb, self.b_text[b0], np.nan)
        f["txt_user_leniency"] = np.where(ku, self.u_gap[u0], np.nan)
        f["txt_book_leniency"] = np.where(kb, self.b_gap[b0], np.nan)
        f["txt_user_mean_loglen"] = np.where(ku, self.u_len[u0], np.nan)
        return f


def text_profile_features(
    history_df: pd.DataFrame, target_df: pd.DataFrame, books_df: pd.DataFrame | None = None, k: int = 64
) -> pd.DataFrame:
    """Leak-free text-profile features for ``target_df`` built only from ``history_df``.

    Returns a DataFrame index-aligned with ``target_df``; columns are prefixed ``txt_`` and are
    NaN when the user/book has no history (GBDTs handle that natively). Pass ``books_df``
    (from ``load_processed()``) to add the user-profile vs book-description similarity, which
    also covers books without past reviews. Caller must ensure history_df.time < target times.
    """
    prof = TextProfiler(k=k).fit(history_df, books_df).build(history_df)
    return prof.features(target_df)


class ProfileResidualModel:
    """Ridge on the bias-model residual with profile interactions (pre-consumption).

    x = [u*b (k), u (k), b (k), u_taste*b (k), scalar features (NaN->0 + missing flags)]
    target = r - (mu + b_u + b_i), where the bias model is fit on the history window and the
    targets come from a LATER window, so residuals are honest out-of-sample residuals.
    """

    name = "Bias + text-profile ridge"

    def __init__(self, alpha: float = 30.0, lam: float = 3.0, use_vectors: bool = True, base: str = "bias"):
        self.alpha, self.lam, self.use_vectors, self.base = alpha, lam, use_vectors, base

    def _base(self, history):
        return (BiasModel(self.lam, self.lam) if self.base == "bias" else GlobalMean()).fit(history)

    def design(self, prof: TextProfiler, df: pd.DataFrame) -> np.ndarray:
        v = prof.vectors(df)
        f = prof.features(df)
        miss = f.isna().astype(float).add_suffix("_na")
        scal = f.fillna(0.0)
        scal["txt_user_text_rating"] = np.where(
            miss["txt_user_text_rating_na"] > 0, 0.0, scal["txt_user_text_rating"] - prof.mu
        )
        scal["txt_book_text_rating"] = np.where(
            miss["txt_book_text_rating_na"] > 0, 0.0, scal["txt_book_text_rating"] - prof.mu
        )
        scal["txt_user_mean_loglen"] = np.where(
            miss["txt_user_mean_loglen_na"] > 0, 0.0, scal["txt_user_mean_loglen"] - 5.0
        )
        parts = [scal.to_numpy(), miss.to_numpy()]
        if self.use_vectors:
            parts += [v["U"] * v["B"], v["U"], v["B"], v["Utaste"] * v["B"] * 10]
        return np.hstack(parts)

    def fit(self, prof: TextProfiler, history: pd.DataFrame, targets: pd.DataFrame):
        self.bias = self._base(history)
        y = targets["rating"].to_numpy(float) - self.bias.predict(targets)
        X = self.design(prof, targets)
        self.mean_, self.std_ = X.mean(0), X.std(0) + 1e-6
        self.m = Ridge(alpha=self.alpha).fit((X - self.mean_) / self.std_, y)
        return self

    def predict(self, prof: TextProfiler, history: pd.DataFrame, df: pd.DataFrame, bias=None) -> np.ndarray:
        """``prof`` must be built on ``history`` (all data before ``df``); bias is refit on it."""
        bias = bias or self._base(history)
        X = (self.design(prof, df) - self.mean_) / self.std_
        return bias.predict(df) + self.m.predict(X)
