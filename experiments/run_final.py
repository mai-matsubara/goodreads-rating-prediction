"""Final protocol.

Stage 1 (validation, history = train): does adding leak-free text-profile features to the
GBDT help?  Pre-registered rule: adopt "GBDT + text profiles" only if its paired-bootstrap
95% CI of the MSE gain over "GBDT" excludes 0; otherwise keep "GBDT".

Stage 2 (test, run once, history = train + valid): refit every reported model on train+valid
and score on test. Writes results/final_*.csv.
Per-row predictions stay in the data folder and are never committed.
"""

import time
from functools import partial
from pathlib import Path

import pandas as pd

from goodreads_ratings.baselines import BiasedMF, BiasModel, GlobalMean
from goodreads_ratings.data import PREDICTIONS, load_processed
from goodreads_ratings.evaluate import (
    paired_bootstrap,
    paired_bootstrap_by_group,
    results_table,
    segment_labels,
    segment_table,
)
from goodreads_ratings.features import TemporalBiasModel
from goodreads_ratings.gbdt import PreConsumptionModel
from goodreads_ratings.text_models import fit_post_consumption, text_profile_features

OUT = Path(__file__).resolve().parents[1] / "results"
MF_PARAMS = dict(k=8, reg=0.1, lr=0.007, n_epochs=23)
TB_PARAMS = dict(bin_months=12, lam_ib=20.0, user_drift=True)

rev, books = load_processed()
tr, va, te = (rev[rev.split == s] for s in ("train", "valid", "test"))
text_extra = partial(text_profile_features, books_df=books)


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ---------------- Stage 1: validation decision -----------------
log("stage 1: GBDT vs GBDT + text on valid")
g = PreConsumptionModel(books).fit(tr, verbose=False)
p_g = g.predict(va)
gt = PreConsumptionModel(books, extra=text_extra).fit(tr, verbose=False)
p_gt = gt.predict(va)
pb = paired_bootstrap(va.rating, p_gt, p_g)
s1 = results_table(va.rating, {"GBDT": p_g, "GBDT + text profiles": p_gt})
s1.to_csv(OUT / "final_stage1_valid.csv")
pd.DataFrame([pb]).to_csv(OUT / "final_stage1_paired.csv", index=False)
use_text = pb["ci_low"] > 0
log(f"{s1[['MSE']].to_dict()} paired={pb} -> use_text={use_text}")
gbdt_name = "GBDT + text profiles" if use_text else "GBDT"
gt.gbdt_.feature_importance().to_csv(OUT / "final_stage1_text_importance.csv", index=False)

# ---------------- Stage 2: single test evaluation -----------------
log("stage 2: refit on train+valid, score test once")
hist = rev[rev.split != "test"]
y = te.rating.to_numpy(float)
pre = {}
pre["Global mean"] = GlobalMean().fit(hist).predict(te)
pre["User + item bias"] = BiasModel(3, 3).fit(hist).predict(te)
pre["Biased MF"] = BiasedMF(**MF_PARAMS).fit(hist).predict(te)
pre["Temporal bias (+user drift)"] = TemporalBiasModel(**TB_PARAMS).fit(hist).predict(te)
final = PreConsumptionModel(books, extra=text_extra if use_text else None).fit(hist, verbose=False)
pre[gbdt_name] = final.predict(te)
log("pre-consumption done")
leak = PreConsumptionModel(books, extra=text_extra if use_text else None, allow_leak=True).fit(
    hist, verbose=False
)
p_leak = leak.predict(te)
post = fit_post_consumption(hist, mode="joint", alpha=3.0, id_scale=0.5)
p_post = post.predict(te)
log("audit + post-consumption done")

table = results_table(
    y,
    {**pre, "LEAKAGE AUDIT (+2017 avg rating) - not valid": p_leak, "POST: joint TF-IDF + ids ridge": p_post},
)
for name, p in {**pre, "POST: joint TF-IDF + ids ridge": p_post}.items():
    if name != "User + item bias":
        d = paired_bootstrap(y, p, pre["User + item bias"])
        table.loc[name, "dMSE vs bias"] = d["delta_MSE"]
        table.loc[name, "dMSE 95% CI"] = f"[{d['ci_low']:.4f}, {d['ci_high']:.4f}]"
table.to_csv(OUT / "final_test.csv")
seg = segment_table(y, {**pre, "POST: joint TF-IDF + ids ridge": p_post}, segment_labels(hist, te))
seg.to_csv(OUT / "final_test_segments.csv")
PREDICTIONS.mkdir(parents=True, exist_ok=True)
pd.DataFrame(
    {
        "review_id": te.review_id.to_numpy(),
        "rating": y,
        "segment": segment_labels(hist, te).to_numpy(),
        **{k: v for k, v in pre.items()},
        "post": p_post,
    }
).to_csv(PREDICTIONS / "final_test_predictions.csv", index=False)
final.gbdt_.feature_importance().to_csv(OUT / "final_feature_importance.csv", index=False)
# Rows from one reader are not independent: repeat the main comparisons resampling readers.
# Added after the test run as a check on the intervals; it did not change any model choice.
ref = pre["User + item bias"]
by_user = {
    f"test: {k} vs bias": paired_bootstrap_by_group(y, p, ref, te.user_id)
    for k, p in {**pre, "POST": p_post}.items()
    if k != "User + item bias"
}
by_user["valid: GBDT + text profiles vs GBDT"] = paired_bootstrap_by_group(va.rating, p_gt, p_g, va.user_id)
by_user = pd.DataFrame(by_user).T
by_user.to_csv(OUT / "final_user_bootstrap.csv", index_label="comparison")
print(table.to_string())
print(seg.to_string())
print(by_user.to_string())
log("done")
