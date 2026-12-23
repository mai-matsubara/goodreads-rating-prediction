"""Control for the 'MF does not beat biases' negative result.

The plain BiasedMF learns its biases by SGD with a small fixed penalty, while the bias model is
tuned (lambda=3). Here MF is fit on the RESIDUALS of the tuned bias model, so any gain must come
from the latent interaction term. Also extends the regularisation grid past its old edge (0.1).
MF's own bias terms are held at ~0 (reg_bias=140) so only the interaction term p_u . q_i is
learned on top of the tuned biases; heavy regularisation shrinks it to zero and recovers the bias
model exactly.
Writes results/mf_control_valid.csv.
"""

from pathlib import Path

import pandas as pd

from goodreads_ratings.baselines import BiasedMF, BiasModel
from goodreads_ratings.data import load_processed
from goodreads_ratings.evaluate import metrics

OUT = Path(__file__).resolve().parents[1] / "results"
rev, _ = load_processed()
tr, va = rev[rev.split == "train"], rev[rev.split == "valid"]
bias = BiasModel(3, 3).fit(tr)
b_tr, b_va = bias.predict(tr), bias.predict(va)
rows = [{"model": "User + item bias (lam=3)", **metrics(va.rating, b_va)}]
for reg in [0.1, 0.2, 0.5]:
    m = BiasedMF(k=8, reg=reg, lr=0.007, n_epochs=23).fit(tr)
    rows.append({"model": f"Biased MF k=8 reg={reg}", **metrics(va.rating, m.predict(va))})
for k in [8, 32]:
    for reg in [0.1, 0.5, 2.0, 5.0]:
        res = tr.assign(rating=tr.rating - b_tr)
        m = BiasedMF(k=k, reg=reg, reg_bias=140.0, lr=0.007, n_epochs=23).fit(res)  # biases ~frozen at 0
        rows.append(
            {
                "model": f"Bias + MF interaction on residuals k={k} reg={reg}",
                **metrics(va.rating, b_va + m.predict(va) - m.mu),
            }
        )
t = pd.DataFrame(rows).set_index("model")
t.to_csv(OUT / "mf_control_valid.csv")
print(t.to_string())
