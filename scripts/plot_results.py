"""Draw the README figure from the aggregate CSVs in results/."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BLUE, GRAY, INK, INK2, GRID = "#2a78d6", "#8a8984", "#0b0b0b", "#52514e", "#e6e5e0"
BIAS, AUDIT = "User + item bias", "LEAKAGE AUDIT (+2017 avg rating) - not valid"

test = pd.read_csv(ROOT / "results/final_test.csv", index_col=0)["MSE"]
seg = pd.read_csv(ROOT / "results/final_test_segments.csv", index_col=0)
plt.rcParams.update({"font.size": 10, "text.color": INK, "xtick.color": INK2, "ytick.color": INK})
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.9), dpi=160)

rows = [
    ("Global mean", "Global mean"),
    ("Biased MF", "Matrix factorization"),
    (BIAS, "User + item bias"),
    ("Temporal bias (+user drift)", "Bias with user drift"),
    ("GBDT", "GBDT"),
    (AUDIT, "GBDT with future average\n(not valid)"),
]
for y, (key, _) in enumerate(rows):
    fill = "white" if key == AUDIT else BLUE if key == "GBDT" else GRAY
    a.plot(test[key], y, "o", ms=9, mfc=fill, mec=BLUE if key == "GBDT" else GRAY, mew=1.6)
    a.annotate(f"{test[key]:.3f}", (test[key], y), (9, 0), textcoords="offset points", va="center")
a.set_yticks(range(len(rows)), [label for _, label in rows])
a.set_xlim(0.68, 1.06)
a.set_title("Test error by model", loc="left", fontsize=11, fontweight="bold")

order = ["new user", "new book", "sparse", "warm"]
names = {
    "new user": "New reader",
    "new book": "New book",
    "sparse": "Little history",
    "warm": "5+ ratings each",
}
for y, s in enumerate(order):
    x0, x1 = seg.loc[s, BIAS], seg.loc[s, "GBDT"]
    b.plot([x1, x0], [y, y], color=GRID, lw=3, zorder=1)
    b.plot(x0, y, "o", ms=9, color=GRAY, label="User + item bias" if y == 0 else None)
    b.plot(x1, y, "o", ms=9, color=BLUE, label="GBDT" if y == 0 else None)
    b.annotate(f"{x0:.3f}", (x0, y), (9, 0), textcoords="offset points", va="center")
    b.annotate(f"{x1:.3f}", (x1, y), (-9, 0), textcoords="offset points", va="center", ha="right")
b.set_yticks(range(len(order)), [f"{names[s]}\n(n = {seg.loc[s, 'n']:,.0f})" for s in order])
b.set_xlim(0.62, 0.99)
b.set_title("Where the GBDT helps", loc="left", fontsize=11, fontweight="bold")
b.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.36), ncols=2)
for ax in (a, b):
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Mean squared error, in stars² (lower is better)", color=INK2)
fig.tight_layout()
fig.savefig(ROOT / "docs/img/test-error.png", facecolor="white", bbox_inches="tight")
