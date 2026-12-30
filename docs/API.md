# All functions

[Back to the library](../README.md) · [Guide](GUIDE.md) · [Tutorial](TUTORIAL.md)

Everything here comes from `from deadsalmon import ...`, except `replay_audit` and `assert_not_inflated`. `help(audit)` says more about each argument. An argument without a default must be given.

[audit](#audit) · [AuditResult](#auditresult) · [trusted_cv](#trusted_cv) · [TrustedCV](#trustedcv) · [check_future](#check_future) · [FutureCheck](#futurecheck) ·
[find_groups](#find_groups) · [GroupCheck](#groupcheck) · [shuffle_labels](#shuffle_labels) · [replay_audit](#replay_audit) · [assert_not_inflated](#assert_not_inflated)

[The JSON output](#the-json-output) · [What the command line adds](#what-the-command-line-adds) · [What a version number means](#what-a-version-number-means)

## audit

`audit(pipeline, X, y, *, ...)` scores a pipeline on the real outcomes and then on shuffled ones. Returns an [`AuditResult`](#auditresult).
Recipes: [the first example](../README.md#see-it-work), [regression](GUIDE.md#regression-and-models-outside-scikit-learn), [sites](GUIDE.md#several-sites-or-batches), [time series](GUIDE.md#time-series).

- `pipeline`: a function of (X, y) that returns one number, where higher means better. It must do everything that used the outcome.
- `X`: the features, in [any form that your pipeline takes](GUIDE.md#data-as-you-have-it). Each call gets its own copy. What cannot be copied, such as an open file, is shared, and a warning says so.
- `y`: the outcome, one per row. It can have several columns, which then move together. The pipeline gets it as a numpy array.
  Rows of `X`, `y`, `groups`, `strata` and `order` are matched by their place, not by name. If pandas or AnnData inputs name the same rows in another order, the audit stops. In a dict `X`, only tables with one row per outcome are compared. Two different sets of names are accepted, and as text, a date or a number like 1000.0 has to be written in the same way: 1000 in one and "1000.0" in the other count as different names.
- `groups=None`: which rows belong to one individual. They keep one shared outcome. `"inferred"` guesses them.
- `strata=None`: a batch or site. Outcomes only move within it. Also the individual, when its outcome changes. With a number as `chance`, it can expose a leak but never clears a pipeline.
- `order=None`: time or position. Outcomes are rotated along it and not shuffled.
- `n_null=20`: the number of shuffles.
- `chance=None`: the score without signal, as a number or as a function of (X, y) such as [`trusted_cv`](#trusted_cv) makes. Pass 0.5 for a ROC AUC that is averaged over folds, and for balanced accuracy with two classes if every fold has both, unless people have very different numbers of rows and one outcome is rare. An AUC of all predictions together needs `trusted_cv(..., pooled=True, folds=N)`, with the folds of your analysis. Without it, 0.5 is assumed for two classes and the verdict stays `"cannot tell"`.
- `alpha=0.05`: how often a sound pipeline may be flagged by chance. At least 0.000001 and at most 0.5.
- `seed=0`: picks the shuffles.
- `mapper=map`: runs the shuffles. Pass an executor's `map` to run them in parallel. It must return the scores themselves, not futures. Scores that the audit's own function returned can come back in any order, plain numbers must be in the order of the shuffles. With threads, make or `clone` the model inside the function ([why](GUIDE.md#running-faster)).
- `check_groups=True`: looks for repeats that you did not declare. Without `groups`, it compares the rows. With `groups`, it compares the averages of the groups, because one individual can
  have two IDs. `False` turns this off, except the search for [exact copies](VALIDATION.md#one-individual-with-two-ids) of a row if you pass neither `groups` nor `order`. It says that every row, or every group that you passed, is a different individual, that all rows are one series, or that `strata` names the individuals.
- `min_inflation=0.0`: the smallest average excess over chance that counts, in the units of the score.
- `checkpoint=None`: a file that keeps every finished score, so that the same call goes on after a stop. Use a new one after any change to the pipeline or the baseline, because that goes unnoticed. A file from other data, groups or another seed is refused. Only what `X` itself holds is compared. If `X` is row numbers, file names or a dataset that loads its files later, use a new file after any change in those files.

## AuditResult

What `audit` found. `print(result)` says it in words. It is neither true nor false: look at `verdict`, or use [`assert_not_inflated`](#assert_not_inflated) in a test.

- `verdict`: `"inflated"`, `"no inflation found"`, `"cannot tell"` or `"slightly above chance"`.
- `reasons()`: what the verdict rests on and what would settle it, as a list of sentences.
- `inflation`: the average score on shuffled outcomes, minus chance.
- `p_value`: does the real score beat the shuffled ones? At least 1 / (1 + `n_null`).
- `real_score`: the score on the outcomes as given.
- `null_scores`: the scores on shuffled outcomes, one per shuffle.
- `chance`: the chance level, or the average score of the function you passed.
- `lower_bound`: the average score on shuffled outcomes is at least this, with one-sided confidence 1 - `alpha`.
- `upper_bound`: the same, at most this. It only counts shuffles, not repeats that you did not declare.
- `above_chance`: the excess is clear, however small.
- `flagged`: the excess is clear and at least `min_inflation`. The verdict can still be `"cannot tell"`.
- `to_dict()`: the whole result in plain Python types, for JSON ([every key](#the-json-output)). `inflation_at_most` is `None` if the verdict is `"cannot tell"` or repeats may have been missed, because then far more can be hidden.
- `methods()`: a few sentences for a paper.
- `plot(ax=None)`: draws the shuffled scores, chance and the real score. Needs matplotlib. Returns the axes.
- `design`: how the audit was made: rows, units, groups, groups_compared, copies_compared, strata, order, chance, baseline, n_null, alpha, seed, commonest, sorted, averaged and versions. `baseline` says how many `folds` a `trusted_cv` in `chance` has, and whether they are `balanced` by class (`null` for regression, and if each fold holds one individual) and `pooled`. It is `None` for anything else, and if the pipeline is a `trusted_cv` with the same ones. `versions` names the deadsalmon, numpy, scipy, pandas and scikit-learn that ran the audit, the last two if they are installed. `averaged` is `"r2"` or `"other"` if the baseline is a `trusted_cv` that averages such a score over its folds and the pipeline is not one, and otherwise `None`. `groups_compared` says whether the look-alike check could run, and `copies_compared` whether exact copies could be looked for. Both are `None` if that was not asked for, or if nobody said who is who.
  `commonest` is the share of rows with the commonest outcome, or `None` with more than ten outcomes. `sorted` says whether neighbouring rows look alike, or is `None` if that was not judged.
  `chance` is `"number"`, `"function"`, `"trusted_cv of single rows"` or `"assumed"`.
- `min_inflation`: the value you passed.
- `inferred_groups`: the groups were guessed.
- `may_miss_repeats`: nobody said for certain which rows belong together.
- `alike_groups`: the share of your `groups` that look like another one, as if one individual had two IDs. 0 if too few do to suspect that, or if they could not be compared.
- `shared_copies`: how many rows are exact copies of a row in another group, or of any other row without `groups`. The audit cannot see a leak between those, so it does not clear the pipeline. IDs do not count. That needs a table of numbers or a DataFrame in memory, of up to 5,000 rows or 10 million cells. Rows are not counted if different ones could agree by chance, as with a few categories or mostly yes/no columns, and copies in a table of mostly zeros, such as word counts, are rarely counted ([which ones](VALIDATION.md#one-individual-with-two-ids)). See `unsure_copies` for those.
- `unsure_copies`: how many more rows equal such a row, though that may be chance or a failed sample. Rows that only differ in a time or whole number that no two individuals share count too, because it can be a time of entry or an ID, unless there are many such columns beside the others. So do rows that are equal only to about seven digits in a column of numbers far from zero, such as days counted from the year 0. They do not change the verdict, but a clean answer mentions them.
- `uneven_rows`: about how far different numbers of rows per individual alone can lift an AUC over rows above a `chance` of 0.5. An excess that is not clearly larger needs no leak, so it gives `"cannot tell"`. It is an average for five folds that balance the classes, and over the outcomes or columns if there are several. More folds, `GroupKFold`, and the AUC of one rare outcome of several can get further: pass `trusted_cv(..., folds=N)` with your number of folds as `chance`, and `balanced=False` for `GroupKFold`. 0 with another `chance`, or without `groups`.
- `may_show_signal`: shuffled outcomes can still carry some of the real ones, so real signal can cause an excess.
- `below_chance`: the scores are clearly below chance, which can hide a leak.
- `same_as_baseline`: the function passed as `chance` gave exactly the same scores.
- `ahead`: in how many shuffles the pipeline scored above chance.
- `few_arrangements`: so few individuals can swap outcomes that an excess proves nothing.

## trusted_cv

`trusted_cv(model, *, scoring, ...)` makes a sound cross-validation from a scikit-learn model, to pass as `chance`. Returns a [`TrustedCV`](#trustedcv).
Recipe: [scores other than AUC](GUIDE.md#scores-other-than-auc).

- `model`: a scikit-learn model or pipeline. Every step that uses the outcome must be inside it.
- `scoring`: the score, by scikit-learn's name for it or as a scorer. Higher must mean better.
- `groups=None`: which rows belong to one individual. The same as you pass to `audit`, or the individuals that you pass there as `strata`.
- `folds=5`: the number of folds. Use as many as your analysis does.
- `seed=0`: picks the folds, a whole number. They also change with the outcomes, so every shuffle gets new ones.
- `pooled=False`: `True` scores the predictions of all folds together, once. Use it if your analysis does, for any score, with the same `folds`: the number of individuals if you leave out one at a time. Without it, scikit-learn's R², F1 and similar scores are refused if the outcomes are all the same in more than half of the folds, on average over the shuffles. For R², one such fold is enough if rounding decides its score, as with twelve times 0.1.
- `features=None`: a function that takes the model's table out of `X`, for an AnnData object or a dict, such as `lambda cells: cells.X`.
- `balanced=True`: `False` if your folds do not balance the classes, as those of `KFold` and `GroupKFold` do not. With folds that do, it [gets sound analyses accused](VALIDATION.md#one-auc-for-all-folds-together).

## TrustedCV

What `trusted_cv` returns. Call it with (X, y) to get the average score over the folds. The same outcomes always give the same folds, and other outcomes give new ones. The folds are random,
so do not use it for one series in time.

- `model`, `scoring`, `groups`, `folds`, `seed`, `pooled`, `features`, `balanced`: the values you passed.

## check_future

**Experimental.** `check_future(forecast, X, y, *, order, ...)` looks for signs that a forecast uses later outcomes. It first shuffles only later outcomes and looks whether earlier predictions move, which
needs a forecast with fixed random numbers. If that shows nothing, it looks whether predictions follow the outcomes that come next. Returns a [`FutureCheck`](#futurecheck).
Recipe: [time series](GUIDE.md#time-series).

- `forecast`: a function of (X, y) that returns one prediction per row, and `nan` for rows it does not predict. Higher must mean a higher outcome.
- `X`: the features, as your forecast takes them.
- `y`: the outcome, one number or one of two classes per row.
- `order`: time or position, one value per row.
- `groups=None`: which series each row belongs to, if there are several.
- `n_null=20`: the number of shuffles.
- `steps=5`: how many of the following rows to look at. Shorter series count with the steps they have.
- `alpha=0.05`: about how often a forecast that only knows the past may be accused by chance. With few shuffles or predictions it can be twice as often, and with 10 series or fewer
  even more often for one that holds out whole series.
- `seed=0`: picks the shuffles.

## FutureCheck

What `check_future` found. `print` says it in words.

- `uses_future`: `True` if the predictions depend on later outcomes. `False` does not clear the forecast.
- `moved`: the largest share of earlier predictions that changed, every time, when only later outcomes did. `None` if this could not be tried: the forecast gives other predictions on the same outcomes, or no
  prediction has two later rows with different outcomes to shuffle.
- `correlations`: for each shuffle, how well the predictions follow the outcomes of the next rows. On average 0 or less for a forecast that only knows the past, about 1 for one that
  knows the outcomes of every step. Empty if `moved` decided.
- `lower_bound`: the average of these is at least this, with one-sided confidence of about 1 - `alpha`.
- `series`: how many series there were.

## find_groups

`find_groups(X)` guesses which rows belong together, from the features alone. Returns a [`GroupCheck`](#groupcheck).
Recipe: [no IDs](GUIDE.md#if-you-have-no-ids).

- `X`: an array, a DataFrame, a sparse table, a tensor or an AnnData object with 20 to 5,000 rows and at least 20 usable numeric columns.

## GroupCheck

What `find_groups` guessed.

- `groups`: a guessed group for every row. Rows without a partner are alone in theirs.
- `linked`: the share of rows that are far more similar to another row than unrelated rows would be.
- `suspicious`: enough rows are linked to suspect repeats.
- `checked`: `False` when the table is too small, too large or too uniform to judge.
- `copies`: how many rows are exact copies of another one, in every column except row numbers and text that is different in every row. Numbers are compared to about seven digits. Drop any other ID first, such as a patient ID with several rows. `find_groups` does not search tables of more than 5,000 rows, and rows are not counted if different ones could agree by chance, as with a few categories or mostly yes/no columns. `audit` looks unless you pass `order`, `groups="inferred"`, or `groups` together with `check_groups=False`.

## shuffle_labels

`shuffle_labels(y, rng, ...)` returns a shuffled copy of the outcomes, moved in the same way as in `audit`. Use it to check a step that `audit` cannot call:

```python
from deadsalmon import shuffle_labels

sick = [0, 0, 1, 1, 0, 0]
print(shuffle_labels(sick, 0, groups=["Ann", "Ann", "Bob", "Bob", "Cem", "Cem"]))  # [0 0 0 0 1 1]
```

- `y`: the outcome, one per row.
- `rng`: a numpy random generator, or a number to start one.
- `groups=None`: rows of one individual move together and keep one outcome.
- `strata=None`: outcomes only move within a batch or site.
- `order=None`: outcomes are rotated along it. With `groups`, each group is a series of its own.

## replay_audit

`from deadsalmon.agents import replay_audit`. Audits a script, like [the command line](GUIDE.md#check-a-script-from-the-command-line), which has the warnings about running scripts you do not
trust. Returns an [`AuditResult`](#auditresult). If the script cannot be scored, it raises `deadsalmon.agents.ReplayError`.

```python
import pandas as pd

from deadsalmon.agents import replay_audit

table = pd.read_csv("data.csv")
print(replay_audit("analysis.py", table.drop(columns="patient_id"), groups=table["patient_id"]).verdict)  # inflated
```

This uses the `data.csv` and `analysis.py` of [the guide](GUIDE.md#check-a-script-from-the-command-line). The script does not see the IDs, because they are dropped from its table.

- `script`: the path of the script. It must run as `python SCRIPT INPUT.csv OUTPUT.json`.
- `data`: its input table, as a pandas DataFrame. The script sees all its columns.
- `groups=None`, `strata=None`, `order=None`: as in `audit`, one value per row.
- `outcome="outcome"`: the name of the column to shuffle.
- `n_null=20`: the number of shuffles.
- `timeout=180`: seconds allowed per run.
- `jobs=4`: runs at the same time.
- `seed=0`: picks the shuffles.
- `sandbox=True`: `False` only for scripts you trust, or inside a container that isolates them.
- `check_groups=True`, `min_inflation=0.0`: as in `audit`. The command line has 0.05 for the second if the score is `auc`, and 0 for any other `--score`.
- `chance=None`: as in `audit`, but 0.5 if `score` is `"auc"`. Any other score needs it, or a `baseline`. A function gets the table without its outcome column, and the shuffled outcomes.
- `score="auc"`: the key of the score that the script writes.
- `baseline=None`: the path of a second script that writes the same score from a cross-validation you trust. It replaces `chance`.
- `lower_is_better=False`: `True` for an error. Every score, `chance` too, then counts as its negative, so that higher is better in the result.
- `beside=()`: files that the script or the baseline imports or reads. They are put beside it. A text file with the real outcomes, one per row or one per individual, is refused if the column has the name in `outcome`. Under another name, or in another format, it is not recognised.
- `checkpoint=None`: as in `audit`. It is refused once a script has changed.
- `alpha=0.05`: as in `audit`.

## assert_not_inflated

`from deadsalmon.testing import assert_not_inflated`. Raises an `AssertionError` with the whole result, unless the verdict is `"no inflation found"` or `"slightly above chance"`.
Recipe: [automated tests](GUIDE.md#in-automated-tests).

- `result`: what `audit` or `replay_audit` returned.
- `allow_cannot_tell=False`: `True` lets `"cannot tell"` pass.

## The JSON output

`result.to_dict()` and `deadsalmon replay --json` give these keys. All of them are always there. A key that can be `null` says so.

| Key | Type | What it is |
|---|---|---|
| `deadsalmon` | text | the version that ran the audit. `"unknown version"` for a result object that was saved with `pickle` before 0.6.0 |
| `verdict` | text | `"inflated"`, `"no inflation found"`, `"cannot tell"` or `"slightly above chance"` |
| `reasons` | list of texts | what the verdict rests on. The wording can change in any version, so do not test for it |
| `above_chance` | true or false | the excess is clear, whatever its size or cause. This is not the verdict |
| `inflation` | number | the average score on shuffled outcomes, minus `chance` |
| `inflation_at_most` | number or `null` | its upper limit. `null` if the verdict is `"cannot tell"` or repeats may have been missed |
| `real_score` | number | the score on the outcomes as given |
| `null_scores` | list of numbers | the scores on shuffled outcomes, in the order of the shuffles |
| `chance` | number | the chance level, or the average score of the baseline |
| `p_value`, `lower_bound`, `min_inflation`, `ahead` | number | as in [AuditResult](#auditresult) |
| `below_chance`, `same_as_baseline`, `inferred_groups`, `may_miss_repeats`, `may_show_signal`, `few_arrangements` | true or false | as in [AuditResult](#auditresult) |
| `alike_groups`, `shared_copies`, `unsure_copies`, `uneven_rows` | number | as in [AuditResult](#auditresult) |
| `design` | object | how the audit was made, with the versions of the packages. Its keys are listed under [AuditResult](#auditresult) |

## What the command line adds

`deadsalmon replay --json` prints the keys above and these. A script that cannot be audited prints no JSON: the reason goes to the error output, and the exit code is 2.

| Key | Type | What it is |
|---|---|---|
| `inflated` | true or false | whether the verdict is `"inflated"` |
| `score` | text | the name of the score |
| `script_sha256`, `data_sha256` | text | fingerprints of the script and the table |
| `baseline`, `baseline_sha256` | text or `null` | the script passed as `--baseline`, and its fingerprint |
| `with_sha256` | object | the fingerprint of each file passed with `--with`, by its name |
| `outcome` | text | the column to predict |
| `groups`, `strata`, `order` | text or `null` | the columns you named. `groups` is `"inferred"` with `--infer-groups` |
| `hide` | list of texts | the columns that the script did not see |
| `no_repeats`, `lower_is_better`, `sandbox` | true or false | whether `--no-repeats`, `--lower-is-better` and the sandbox were on |
| `timeout`, `jobs` | number | seconds per run, and runs at the same time |

## What a version number means

- **From 0.6.0 until 1.0, a version whose second number goes up can change anything**, such as from 0.6 to 0.7: a function, an argument, a key above, or the verdict on the same scores.
  If only the last number goes up, it only repairs mistakes. A repair can change a verdict, or make a call stop with an error that gave a wrong answer before. [CHANGELOG.md](../CHANGELOG.md) names every such change.
- **What is on this page is public.** Names that start with `_`, the wording of messages and the scripts in `experiments/` can change at any time.
- **The shuffles for a given seed do not change.** `tests/test_everyday_mistakes.py` holds examples. The folds of your own analysis, and new versions of numpy or scikit-learn, can still change a score.
- **For a paper or a pipeline, install one fixed version**, and give it in the text ([how](../README.md#install)). Two commits before 0.6.0 can share a version number, so give the commit for those.
