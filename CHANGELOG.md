# Changelog

## 0.2.0 (not released yet)

Two rounds of independent review found answers that were confidently wrong. Labels still move exactly as before for the same seed, so benchmark
scores are unchanged (`experiments/same_shuffles.py`).

**Code that ran with 0.1.0 can behave differently**
- **"No inflation found" now needs `groups`, or `check_groups=False`.** Without either, a clean audit says "cannot tell", even when no
  repeats were noticed, because weak ones go unnoticed and still hide a leak. The same holds with `strata` or `order` alone.
- `chance` has a default only when the outcome has exactly two values. Before, 0.5 was also used for five classes, where a leak could
  look like no inflation.
- `min_inflation` is the smallest *average* excess that counts, in Python and on the command line. Before, the two used different rules.
- `AuditResult.in_doubt()` became `reasons()`, a list of sentences.

**Flags that are no longer called a leak**
- **With `order`, an excess over a fixed chance level is now "cannot tell".** Daily cycles, and individuals who differ in how often they have the
  outcome, gave "inflated" for sound pipelines. A forecast you trust as `chance` separates the two. On the command line, `--order` therefore never says INFLATED.
- The same goes for `strata` that differ in how often they have the outcome, and for guessed groups that are really the two classes.
- A pipeline whose score never changes gives "cannot tell". When real labels score no better than shuffled ones, the result asks whether the pipeline
  uses the labels it is given.
- Rounding errors no longer count as an excess.

**Leaks that are no longer missed in silence**
- Scores clearly below chance now give "cannot tell". That also catches errors that were not made negative.
- **For scores other than AUC, `chance` should be a cross-validation you trust.** The dummy model that the documentation recommended flags sound
  pipelines for F1 and average precision, and hides leaks in R² and, with unequal classes, in accuracy. It must have the same number of folds.
- Beating the baseline in nearly every shuffle is no longer cleared because one wild baseline score blurs the average.
- A clean result with scores a little below chance says that they can hide a leak of that size, not that at most +0.000 is possible.
- `order` refuses text that does not sort by time, such as 31/01/2024. Before, only the command line did.
- A pipeline cannot be its own baseline, and scores identical to the baseline give "cannot tell".

**Other**
- Missing labels are counted and named, on the command line too. Before, the message was about groups.
- Outcomes that change within an individual, such as before and after treatment, get advice that works: `strata` with `check_groups=False`.
- A failed script shows its whole last error. IDs of mixed types, text tables and `y` with one column get clear messages.
- `replay_audit` takes `chance`, as `audit` does.
- When a script works on the outcomes as given but not on shuffled ones, the message says how folds can cause that.
- Minimum versions: numpy 1.24, scipy 1.10, and pandas 1.5 for `replay`.
- **A subset of an AnnData table, such as `cells[chosen].X` or `cells[:, genes].X`, stays a subset.** Before, the pipeline got the whole table when it
  was sparse, or the rows in their old order, mostly without any error. The same happened with `.obs` and `.layers`.
- `strata` and outcomes can be text with older numpy too, such as every version for Python 3.10.
- Messages about folds with one class say that shuffled `StratifiedGroupKFold` causes them before scikit-learn 1.8.
- The README has examples for regression and for single-cell data.
- The source archive has the documentation and the library's own tests.
- The JSON output has `reasons`. Its `flagged` still means clearly above chance, whatever the margin.

**Benchmark**
- Other people can run the eight tables on their own agent ([docs/TASKSET.md](docs/TASKSET.md)).
- `agent_pilot.py rescore` scores saved scripts again without starting an agent.
- The pages show "yes" answers beside inflated scores, results with and without the womb cells, and other cut-offs than 0.05.
- Stopping a batch now stops its agents, and an odd file left by an agent no longer loses its run.
- Error messages stay in cleaned transcripts.

## 0.1.0 (never released)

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
