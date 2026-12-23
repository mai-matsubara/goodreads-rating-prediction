"""Write space/data.js for the interactive page from the aggregate CSVs in results/."""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GLOBAL_MEAN = 3.870  # mean rating before 2017, the history used by the test models
SHRINKAGE = 3  # the tuned penalty of the user + item bias model
MODELS = {
    "bias": "User + item bias",
    "gbdt": "GBDT",
    "leak": "LEAKAGE AUDIT (+2017 avg rating) - not valid",
    "post": "POST: joint TF-IDF + ids ridge",
}


def build() -> dict:
    test = pd.read_csv(ROOT / "results/final_test.csv", index_col=0)
    seg = pd.read_csv(ROOT / "results/final_test_segments.csv", index_col=0)
    return {
        "mean": GLOBAL_MEAN,
        "shrinkage": SHRINKAGE,
        "miss": {k: round(float(test.loc[v, "RMSE"]), 3) for k, v in MODELS.items()},
        "segments": {
            s: {
                "n": int(seg.loc[s, "n"]),
                "bias": round(float(seg.loc[s, MODELS["bias"]]) ** 0.5, 3),
                "gbdt": round(float(seg.loc[s, MODELS["gbdt"]]) ** 0.5, 3),
            }
            for s in seg.index
        },
    }


if __name__ == "__main__":
    (ROOT / "space/data.js").write_text(f"window.DATA = {json.dumps(build(), indent=2)};\n")
