"""Baselines: global mean, regularised user/item bias model, biased latent factor model.

All models share the interface ``fit(train_df) -> self`` and ``predict(df) -> np.ndarray``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit

from .evaluate import SEED


class GlobalMean:
    name = "Global mean"

    def fit(self, train: pd.DataFrame):
        self.mu = float(train["rating"].mean())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.full(len(df), self.mu)


class BiasModel:
    """r_ui ~ mu + b_u + b_i, fit by alternating least squares with L2 penalties."""

    name = "User + item bias"

    def __init__(self, lam_u: float = 5.0, lam_i: float = 5.0, n_iter: int = 15):
        self.lam_u, self.lam_i, self.n_iter = lam_u, lam_i, n_iter

    def fit(self, train: pd.DataFrame):
        self.mu = float(train["rating"].mean())
        u, self.users = pd.factorize(train["user_id"])
        i, self.items = pd.factorize(train["book_id"])
        r = train["rating"].to_numpy(float) - self.mu
        bu, bi = np.zeros(len(self.users)), np.zeros(len(self.items))
        cu, ci = np.bincount(u), np.bincount(i)
        for _ in range(self.n_iter):
            bu = np.bincount(u, weights=r - bi[i]) / (cu + self.lam_u)
            bi = np.bincount(i, weights=r - bu[u]) / (ci + self.lam_i)
        self.bu = pd.Series(bu, index=self.users)
        self.bi = pd.Series(bi, index=self.items)
        return self

    def user_bias(self, users: pd.Series) -> np.ndarray:
        return users.map(self.bu).fillna(0.0).to_numpy()

    def item_bias(self, items: pd.Series) -> np.ndarray:
        return items.map(self.bi).fillna(0.0).to_numpy()

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.mu + self.user_bias(df["user_id"]) + self.item_bias(df["book_id"])


@njit(cache=True)
def _sgd_epoch(u, i, r, perm, mu, bu, bi, P, Q, lr, reg, reg_bias):
    k = P.shape[1]
    for t in perm:
        uu, ii = u[t], i[t]
        dot = 0.0
        for f in range(k):
            dot += P[uu, f] * Q[ii, f]
        e = r[t] - (mu + bu[uu] + bi[ii] + dot)
        bu[uu] += lr * (e - reg_bias * bu[uu])
        bi[ii] += lr * (e - reg_bias * bi[ii])
        for f in range(k):
            pf = P[uu, f]
            qf = Q[ii, f]
            P[uu, f] += lr * (e * qf - reg * pf)
            Q[ii, f] += lr * (e * pf - reg * qf)


class BiasedMF:
    """r_ui ~ mu + b_u + b_i + p_u . q_i, trained with SGD (Koren et al., 2009).

    Unknown users/items fall back to the bias terms that exist (cold start).
    """

    name = "Latent factor (biased MF)"

    def __init__(
        self,
        k: int = 16,
        lr: float = 0.01,
        reg: float = 0.05,
        reg_bias: float = 0.02,
        n_epochs: int = 20,
        seed: int = SEED,
    ):
        self.k, self.lr, self.reg, self.reg_bias = k, lr, reg, reg_bias
        self.n_epochs, self.seed = n_epochs, seed

    def fit(self, train: pd.DataFrame, valid: pd.DataFrame | None = None, verbose: bool = False):
        rng = np.random.default_rng(self.seed)
        self.mu = float(train["rating"].mean())
        u, self.users = pd.factorize(train["user_id"])
        i, self.items = pd.factorize(train["book_id"])
        self.uidx = pd.Series(np.arange(len(self.users)), index=self.users)
        self.iidx = pd.Series(np.arange(len(self.items)), index=self.items)
        r = train["rating"].to_numpy(float)
        nu, ni = len(self.users), len(self.items)
        self.bu, self.bi = np.zeros(nu), np.zeros(ni)
        self.P = rng.normal(0, 0.1, (nu, self.k))
        self.Q = rng.normal(0, 0.1, (ni, self.k))
        self.history = []
        for epoch in range(self.n_epochs):
            _sgd_epoch(
                u,
                i,
                r,
                rng.permutation(len(r)),
                self.mu,
                self.bu,
                self.bi,
                self.P,
                self.Q,
                self.lr,
                self.reg,
                self.reg_bias,
            )
            if valid is not None:
                mse = float(np.mean((np.clip(self.predict(valid), 1, 5) - valid["rating"]) ** 2))
                self.history.append(mse)
                if verbose:
                    print(f"epoch {epoch + 1}: valid MSE {mse:.4f}")
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        u = df["user_id"].map(self.uidx).to_numpy()
        i = df["book_id"].map(self.iidx).to_numpy()
        ku, ki = ~np.isnan(u), ~np.isnan(i)
        u0, i0 = np.nan_to_num(u).astype(int), np.nan_to_num(i).astype(int)
        pred = np.full(len(df), self.mu)
        pred += np.where(ku, self.bu[u0], 0.0) + np.where(ki, self.bi[i0], 0.0)
        both = ku & ki
        pred[both] += np.einsum("ij,ij->i", self.P[u0[both]], self.Q[i0[both]])
        return pred
