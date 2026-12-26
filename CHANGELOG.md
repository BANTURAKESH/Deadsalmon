# Changelog

## 0.1.0 (not released yet)

Benchmark scores are unchanged: labels move exactly as before on all 106 different tables of the agent benchmark
(`experiments/same_shuffles.py`).

**No more false reassurance**
- A clean audit on guessed groups, or on rows that look like repeats, now says "cannot tell" instead of "No inflation found".
- A clean audit says how much inflation it cannot rule out (`upper_bound`; `inflation_at_most` in JSON).
- `audit` says so when it could not look for repeats at all, for example in a table with fewer than 20 columns. If every row is a different
  individual, `check_groups=False` or `--no-repeats` settles it.
- "Slightly above chance" is a verdict of its own: a clear excess that `min_inflation` says to ignore.
- `result.verdict`, `print(result)` and `result.may_miss_repeats` are new.

**Finding repeats**
- A few individuals with many rows each are now found.
- Unrelated rows with hundreds of rare 0/1 columns are no longer taken for repeats. With a few dozen, that can still happen.
- **The price:** unrelated rows from a few tissues, cell types or batches now count as possible repeats. On the womb cells of the benchmark the
  guess exposes 4 of 10 leaky scripts instead of 6.
- Tables under 60 rows need more evidence.
- Sparse tables and nullable pandas columns are read. Tables over 5,000 rows give a warning instead of silence.

**Wrong answers that gave no error**
- A pipeline that edits its data in place no longer affects the next run: each call gets its own copy.
- `groups`, `strata` and `order` must have one value per row and no missing values.
- `alpha` must be between 0 and 1. `order` moves whole rows when `y` has several columns.
- `order` warns when the outcome is periodic or has only a few episodes.
- A mistyped script path gives exit code 2, not 1.
- The command line refuses empty IDs, unclear dates, columns without a name, and hiding the outcome, and says why.

**Other**
- Process pools work as `mapper`. Failed scores say how many shuffles failed.
- `deadsalmon --version`, type hints, and a check of the built package on every push.
- The benchmark and the validation have their own pages in `docs/`.

## 0.0.1

First version, called `nullaudit` until December 2026. The agent benchmark was scored with it (commit `575967e`).
