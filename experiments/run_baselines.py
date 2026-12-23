"""Validation grid for the baselines. Writes results/baselines_valid.csv"""

import itertools
import time
from pathlib import Path

import pandas as pd

from goodreads_ratings.baselines import BiasedMF, BiasModel, GlobalMean
from goodreads_ratings.data import load_processed
from goodreads_ratings.evaluate import metrics, segment_labels, segment_table

out = Path(__file__).resolve().parents[1] / "results"
rev, books = load_processed()
tr, va = rev[rev.split == "train"], rev[rev.split == "valid"]
rows, preds = [], {}
gm = GlobalMean().fit(tr)
p = gm.predict(va)
preds["Global mean"] = p
rows.append({"model": "Global mean", **metrics(va.rating, p)})
best = None
for lam in [1, 3, 5, 10, 20]:
    m = BiasModel(lam, lam).fit(tr)
    p = m.predict(va)
    r = metrics(va.rating, p)
    rows.append({"model": f"Bias lam={lam}", **r})
    if best is None or r["MSE"] < best[0]:
        best = (r["MSE"], lam, p)
preds["User + item bias"] = best[2]
bestmf = None
for k, reg in itertools.product([8, 32], [0.05, 0.1]):
    t = time.time()
    m = BiasedMF(k=k, reg=reg, lr=0.007, n_epochs=25).fit(tr, va)
    r = metrics(va.rating, m.predict(va))
    ep = int(pd.Series(m.history).idxmin()) + 1
    rows.append(
        {
            "model": f"MF k={k} reg={reg}",
            **r,
            "best_epoch": ep,
            "best_epoch_MSE": min(m.history),
            "sec": round(time.time() - t, 1),
        }
    )
    if bestmf is None or r["MSE"] < bestmf[0]:
        bestmf = (r["MSE"], m.predict(va))
preds["Biased MF"] = bestmf[1]
res = pd.DataFrame(rows)
res.to_csv(out / "baselines_valid.csv", index=False)
print(res.to_string())
print(segment_table(va.rating, preds, segment_labels(tr, va)).to_string())
