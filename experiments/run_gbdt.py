"""Pre-consumption LightGBM vs baselines on VALIDATION, with ablations and a leakage audit.

    uv run python experiments/run_gbdt.py

Writes results/gbdt_*.csv. Never touches test.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from goodreads_ratings.baselines import BiasedMF, BiasModel, GlobalMean
from goodreads_ratings.data import PREDICTIONS, VALID_START, load_processed
from goodreads_ratings.evaluate import metrics, paired_bootstrap, results_table, segment_labels, segment_table
from goodreads_ratings.features import (
    BIAS_LAM,
    MF_PARAMS,
    TemporalBiasModel,
    build_features,
    default_cutoffs,
    make_training_set,
    shelf_vocab,
)
from goodreads_ratings.gbdt import GBDTRater

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


rev, books = load_processed()
tr, va = rev[rev.split == "train"], rev[rev.split == "valid"]
y = va["rating"].to_numpy(float)
seg = segment_labels(tr, va)
preds: dict[str, np.ndarray] = {}
info: dict[str, dict] = {}

# ---------------------------------------------------------------- baselines (fit on train)
log("baselines")
preds["Global mean"] = GlobalMean().fit(tr).predict(va)
preds["User + item bias (lam=3)"] = BiasModel(BIAS_LAM, BIAS_LAM).fit(tr).predict(va)
preds["Biased MF (k=8)"] = BiasedMF(**MF_PARAMS).fit(tr).predict(va)

# ---------------------------------------------------------------- temporal bias
log("temporal bias grid")
tb_rows = []
for drift in [False, True]:
    for bm in [3, 6, 12]:
        for lam_ib in [5.0, 20.0, 100.0]:
            m = TemporalBiasModel(bin_months=bm, lam_ib=lam_ib, user_drift=drift).fit(tr)
            p = m.predict(va)
            tb_rows.append({"user_drift": drift, "bin_months": bm, "lam_item_bin": lam_ib, **metrics(y, p)})
            key = "Temporal bias: +user drift" if drift else "Temporal bias: time-binned item/global"
            if key not in info or tb_rows[-1]["MSE"] < info[key]["MSE"]:
                info[key] = {"MSE": tb_rows[-1]["MSE"], "cfg": f"bin={bm}m, lam_ib={lam_ib}"}
                preds[key] = p
pd.DataFrame(tb_rows).to_csv(OUT / "gbdt_temporal_bias_grid.csv", index=False)

# ---------------------------------------------------------------- features
log("features: rolling-origin training folds + validation")
shelves = shelf_vocab(books)
cutoffs = default_cutoffs(VALID_START, n_folds=4, horizon_months=6)
Xtr, ytr, fold = make_training_set(tr, books, cutoffs, 6, shelves=shelves)
Xva = build_features(tr, va, books, shelves=shelves)
log(f"features done: train rows {len(Xtr):,}, valid rows {len(Xva):,}, {Xva.shape[1]} columns")
pd.DataFrame(
    {
        "fold": range(len(cutoffs)),
        "history_end": [c.date() for c in cutoffs],
        "target_rows": np.bincount(fold),
        "role": ["train"] * (len(cutoffs) - 1) + ["early-stopping, then refit"],
    }
).to_csv(OUT / "gbdt_training_folds.csv", index=False)

# ---------------------------------------------------------------- GBDT variants
VARIANTS = {
    # name: (GBDTRater kwargs, description)
    "GBDT full (residual on bias)": (dict(), "all leak-free features; target = rating - bias"),
    "GBDT full (direct target)": (dict(residual=False), "all leak-free features; target = rating"),
    "Ablation: no metadata": (dict(drop_groups=("meta",)), "drop meta_/auth_/pub_"),
    "Ablation: no MF/bias/kNN scores": (
        dict(drop_groups=("cf",), residual=False),
        "drop cf_ (incl. residual base -> direct target)",
    ),
    "Ablation: no shelf features": (dict(drop_groups=("shelf",)), "drop shelf_/ux_shelf_"),
    "Ablation: no metadata, no shelves": (dict(drop_groups=("meta", "shelf")), "pure interaction history"),
    "Ablation: no kNN": (dict(features=None), "drop cf_*knn*"),
    "Ablation: no time/recency": (dict(drop_groups=("time",)), "drop time_"),
    "LEAKAGE AUDIT: + leak_average_rating/ratings_count": (
        dict(allow_leak=True),
        "FORBIDDEN 2017 snapshot added",
    ),
}
all_cols = list(Xtr.columns)
VARIANTS["Ablation: no kNN"][0]["features"] = [
    c for c in all_cols if "knn" not in c and not c.startswith("leak_")
]
gb_rows, models = [], {}
for name, (kw, desc) in VARIANTS.items():
    t = time.time()
    m = GBDTRater(**kw).fit(Xtr, ytr, fold)
    p = m.predict(Xva)
    preds[name], models[name] = p, m
    gb_rows.append(
        {
            "model": name,
            "description": desc,
            "n_features": len(m.features_),
            "best_iter": m.best_iteration_,
            "refit_rounds": m.n_rounds_,
            "earlystop_fold_MSE": m.es_mse_,
            **metrics(y, p),
            "sec": round(time.time() - t, 1),
        }
    )
    log(f"{name}: valid MSE {gb_rows[-1]['MSE']:.4f}")

# seed robustness of the main model
seed_mse = []
for s in [1, 2, 3, 4]:
    m = GBDTRater(params={"seed": s}).fit(Xtr, ytr, fold)
    seed_mse.append(metrics(y, m.predict(Xva))["MSE"])
seed_mse.append(gb_rows[0]["MSE"])
log(f"main model over 5 seeds: {np.mean(seed_mse):.4f} +- {np.std(seed_mse):.4f}")

# small hyper-parameter sensitivity check (validation)
hp_rows = []
for hp in [
    dict(num_leaves=15),
    dict(num_leaves=31),
    dict(num_leaves=127, min_data_in_leaf=500),
    dict(learning_rate=0.01, num_leaves=31),
    dict(min_data_in_leaf=1000, lambda_l2=50.0),
]:
    m = GBDTRater(params=hp).fit(Xtr, ytr, fold)
    hp_rows.append(
        {
            "params": str(hp),
            "best_iter": m.best_iteration_,
            "earlystop_fold_MSE": m.es_mse_,
            "valid_MSE": metrics(y, m.predict(Xva))["MSE"],
        }
    )
hp_rows.append(
    {
        "params": "default (num_leaves=63, lr=0.03)",
        "best_iter": gb_rows[0]["best_iter"],
        "earlystop_fold_MSE": gb_rows[0]["earlystop_fold_MSE"],
        "valid_MSE": gb_rows[0]["MSE"],
    }
)
pd.DataFrame(hp_rows).to_csv(OUT / "gbdt_hyperparams.csv", index=False)

# ---------------------------------------------------------------- leakage audit: single feature
lk = Xva["leak_average_rating"].fillna(Xva["leak_average_rating"].mean()).to_numpy()
ltr = Xtr["leak_average_rating"].fillna(Xtr["leak_average_rating"].mean()).to_numpy()
a, b0 = np.polyfit(ltr, ytr, 1)
preds["LEAKAGE AUDIT: linear on leak_average_rating only"] = a * lk + b0

# ---------------------------------------------------------------- tables
log("tables")
main = "GBDT full (residual on bias)"
ref = "User + item bias (lam=3)"
res = results_table(y, preds)
pb = {k: paired_bootstrap(y, p, preds[ref]) for k, p in preds.items() if k != ref}
res["dMSE vs bias"] = pd.Series({k: v["delta_MSE"] for k, v in pb.items()})
res["dMSE 95% CI"] = pd.Series({k: f"[{v['ci_low']:.4f}, {v['ci_high']:.4f}]" for k, v in pb.items()})
res["p (one-sided)"] = pd.Series({k: v["p_value"] for k, v in pb.items()})
res["leak_free"] = [not k.startswith("LEAKAGE") for k in res.index]
res.to_csv(OUT / "gbdt_valid.csv")
gbt = pd.DataFrame(gb_rows)
gbt.loc[0, "seed_mean_MSE"], gbt.loc[0, "seed_sd_MSE"] = np.mean(seed_mse), np.std(seed_mse)
gbt.to_csv(OUT / "gbdt_variants.csv", index=False)

seg_models = [
    "Global mean",
    ref,
    "Biased MF (k=8)",
    "Temporal bias: +user drift",
    main,
    "Ablation: no metadata, no shelves",
    "Ablation: no MF/bias/kNN scores",
    "LEAKAGE AUDIT: + leak_average_rating/ratings_count",
]
st = segment_table(y, {k: preds[k] for k in seg_models}, seg)
st.to_csv(OUT / "gbdt_segments.csv")

imp = models[main].feature_importance()
imp.to_csv(OUT / "gbdt_feature_importance.csv", index=False)
grp = imp.groupby("group")["gain_share"].sum().sort_values(ascending=False)
grp.to_csv(OUT / "gbdt_feature_importance_groups.csv")

cal = (
    pd.DataFrame({"rating": y, "bias": preds[ref], "gbdt": preds[main]})
    .groupby("rating")
    .agg(n=("bias", "size"), bias_mean_pred=("bias", "mean"), gbdt_mean_pred=("gbdt", "mean"))
)
cal.to_csv(OUT / "gbdt_calibration.csv")

pv = va[["review_id", "user_id", "book_id", "rating"]].copy()
pv["segment"] = seg.to_numpy()
for k in [ref, "Temporal bias: +user drift", main]:
    pv[k] = preds[k]
PREDICTIONS.mkdir(parents=True, exist_ok=True)
pv.to_csv(PREDICTIONS / "gbdt_valid_predictions.csv", index=False)

pd.set_option("display.width", 220)
print(res[["MSE", "MAE", "MSE 95% CI", "dMSE vs bias", "dMSE 95% CI", "p (one-sided)"]].round(4).to_string())
print(st.round(4).to_string())
print(grp.round(3).to_string())
log("done")
