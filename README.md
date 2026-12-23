# Predicting Goodreads ratings without looking at the future

How many stars will a reader give a comic they have not reviewed yet? The model may only use what was known before that moment: past ratings, past reviews and facts about the book.

**[Try the interactive demo](https://huggingface.co/spaces/mai-kurosawa/goodreads-rating-demo)**: choose a model from its error, then see what it was allowed to know. Its source is in [`space/`](space/).

**Result:** on 85,319 ratings from 2017, a gradient-boosted model (GBDT) cut mean squared error by 4.8% against a tuned user + item bias model (0.771 vs. 0.810; gain 0.039, 95% interval [0.033, 0.045], resampling readers).

![Two panels. Left: test error by model; the GBDT has the lowest valid error, 0.771. Right: error by amount of history; the GBDT improves most on new books and least on new readers.](docs/img/test-error.png)

| | |
|---|---|
| **Question** | Do more complex models beat a simple one when they cannot see the future? |
| **Method** | Train on ratings before July 2016, choose on the next six months, then test on 2017. |
| **Finding** | A GBDT with book metadata helps. Matrix factorization does not, and features from past review text gave no clear gain. |
| **Decision** | Use the GBDT without the text features. Their gain on validation was too small to tell from zero, and the rule to drop them in that case was set before the run. |
| **Limitations** | One genre, offline error only. It does not show that recommendations would improve. |

## Results on the 2017 test period

| Model | MSE | Gain over bias model | 95% interval, by reader |
|---|---|---|---|
| Global mean | 1.012 | −0.202 | [−0.223, −0.184] |
| Matrix factorization | 0.813 | −0.003 | [−0.004, −0.001] |
| User + item bias | 0.810 | baseline | |
| Bias with user drift | 0.807 | +0.003 | [−0.0003, 0.0069] |
| **GBDT** | **0.771** | **+0.039** | **[0.033, 0.045]** |

Two more runs are reference points, not candidates:

- **Leakage audit (0.716).** Adding each book's average rating from the 2017 snapshot makes the GBDT look better, but that average already contains ratings from the test period. The code refuses those columns unless the audit asks for them.
- **With the review being predicted (0.500).** A text model that reads the reader's own review of the book does far better. That text does not exist before the reader finishes the book, so it cannot be used to recommend.

## What this shows

1. **The simple baseline is strong.** Tuned matrix factorization did slightly worse than two bias terms. As a control, I fit only the interaction part on the bias model's errors, and it added nothing on validation (0.7722 either way).
2. **Book facts matter most.** On validation, removing metadata and author/publisher history raised error by 0.017, more than removing any other group. Dropping shelf tags as well raised it by 0.030.
3. **The gain depends on history.** Error fell by 0.060 for new books but only 0.015 for new readers. A new reader has no history to learn from.
4. **Past review text gave no clear gain.** Adding it lowered validation error by 0.0007 (95% interval [−0.0003, 0.0018]). An earlier run with older library versions went the other way: −0.0004 [−0.0013, 0.0005], resampling rows. Both intervals include zero, so by the rule set in advance the text features were left out.

## How leakage is prevented

- The split is by time, not random: training before 2016-07-01, validation to 2016-12-31, test from 2017-01-01.
- Every feature is computed from ratings strictly before the target window. The same function builds training, validation and test rows, and it fails if the periods overlap.
- Training rows come from four rolling six-month windows, so the model learns under the conditions it is tested in.
- Model choices use validation only.
- [`tests/test_leakage.py`](tests/test_leakage.py) changes future ratings and checks that no feature moves.

## Limitations

- **Book metadata is a late-2017 snapshot.** Average ratings are excluded, and so are shelf names containing a year, but the remaining shelf tags may still reflect later activity. Without shelf features, validation error is 0.732 instead of 0.727; without shelves or metadata it is 0.757, still below the bias model's 0.772.
- **Time means when the book was added to a shelf.** A reader may have changed the rating later.
- **Rows from one reader are related.** The table resamples whole readers. That check was added after the test run and changed no model choice. Resampling rows gives narrower intervals: [0.036, 0.041] for the GBDT, and [0.0015, 0.0043] for user drift, whose small gain is no longer clear once readers are resampled.
- **Only ratings that came with a review** in the comics and graphic novels genre are included.
- Lower rating error is not the same as better rankings, clicks or sales. That needs an online experiment.

## Data

This repository contains **no Goodreads data**: no reviews, book records or per-row predictions, only code and aggregate results. The data was collected by the UCSD authors for academic use, and they ask that it not be redistributed or used commercially.

To reproduce, get these two files from the [dataset page](https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html) and put them in `raw/` under a folder outside this repository:

- `goodreads_reviews_comics_graphic.json.gz`
- `goodreads_books_comics_graphic.json.gz`

If you use the data, cite the authors' papers:

- Mengting Wan, Julian McAuley. *Item Recommendation on Monotonic Behavior Chains.* RecSys 2018. [doi:10.1145/3240323.3240369](https://doi.org/10.1145/3240323.3240369)
- Mengting Wan, Rishabh Misra, Ndapa Nakashole, Julian McAuley. *Fine-Grained Spoiler Detection from Large-Scale Review Corpora.* ACL 2019. [doi:10.18653/v1/P19-1248](https://doi.org/10.18653/v1/P19-1248)

## Run it

```bash
uv sync
uv run pytest                                      # synthetic data only
export GOODREADS_DATA_DIR=/path/to/goodreads-data  # contains raw/
uv run python -m goodreads_ratings.data            # clean and split
uv run python experiments/run_baselines.py         # validation
uv run python experiments/run_mf_control.py        # validation
uv run python experiments/run_gbdt.py              # validation: ablations, leakage audit
uv run python experiments/run_final.py             # text decision, then test
uv run python scripts/plot_results.py
```

On macOS, LightGBM needs OpenMP: `brew install libomp`.

| Path | What it holds |
|---|---|
| `src/goodreads_ratings/` | Data cleaning, features, models and evaluation |
| `experiments/` | One script per experiment |
| `results/` | Aggregate metrics written by those scripts |
| `tests/` | Leakage and model tests on synthetic data |

## Background

This began as a project for a graduate course on recommender systems at UC San Diego. The bias and matrix factorization models follow Koren, Bell and Volinsky, [*Matrix Factorization Techniques for Recommender Systems*](https://doi.org/10.1109/MC.2009.263) (2009). The code is MIT licensed; the license does not cover the dataset.
