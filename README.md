# deadsalmon

**Audit a machine learning pipeline for data leakage in one line of code.**

[![Open the demo in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BANTURAKESH/deadsalmon/blob/main/docs/demo.ipynb)

![Two pipelines on the same pure noise, each rerun on 20 shuffled outcomes. The one with a leak has a mean AUC of 0.89 and is called inflated. The repaired one has a mean AUC of 0.51, near the 0.5 of guessing, and no inflation is found.](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/quickstart.svg?raw=true)

```py
from deadsalmon import audit
result = audit(my_pipeline, X, y, groups=patient, chance=0.5)  # my_pipeline(X, y) returns an AUC
print(result)
```

A pipeline can score well because of a mistake in the method, such as test rows seen during feature selection, or the same patient in training and test.
`audit` reruns your whole pipeline, written as one function, on shuffled outcomes. A sound pipeline then scores at chance.
If yours scores clearly higher, the audit calls it inflated. Small leaks can be missed, and a feature that gives the outcome away is not seen.

## Is it for you?

- **Yes**, if you predict something from a table and the result looks good, above all with many features, few individuals, or several rows per individual.
- **Yes**, if you have to judge a script that a colleague or an AI agent wrote. It works from the command line too.
- **No**, if you want to know whether the outcome leaked into a feature. That is not seen. Nor are steps that never use the outcome, such as scaling or PCA on all rows.
- **With care**, if training takes hours. The pipeline runs 21 times, so try a smaller model or part of the data first.

## Quick start

It needs Python 3.10 or newer, numpy and scipy. The examples also use scikit-learn. It is not on PyPI yet, so this installs it from GitHub:

    pip install "git+https://github.com/BANTURAKESH/deadsalmon" scikit-learn

The repository is private for now. Until it is public, the demo in the browser does not work, and the command only works for people with access, with
`git+ssh://git@github.com/` in place of `git+https://github.com/`.

**Your data goes in as it is:** arrays, DataFrames, sparse tables, AnnData objects (`.h5ad`), PyTorch tensors, HuggingFace datasets or a list of molecules
([an example of each](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/GUIDE.md#data-as-you-have-it)).

If an audit is slow, start Python with `OMP_NUM_THREADS=1`: small models can lose time to many threads ([more](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/GUIDE.md#running-faster)).
On Windows, `audit` should work, but we have not tried it. The sandbox of the command line does not exist there.

Put **every step that sees the outcome** into one function that returns one score. A step left out cannot be checked.

```python
import numpy as np
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

from deadsalmon import audit, trusted_cv

rng = np.random.default_rng(0)
patient = np.repeat(np.arange(40), 4)  # 40 patients with 4 rows each
y = np.repeat([0, 1], 80)
X = rng.normal(size=(160, 2000))  # pure noise


def leaky(X, y):
    X = SelectKBest(k=20).fit_transform(X, y)  # leak: the selection sees the test rows
    return cross_val_score(LogisticRegression(), X, y, cv=5, scoring="roc_auc").mean()


print(audit(leaky, X, y, groups=patient, chance=0.5))  # 0.5 is chance for ROC AUC
```

```text
inflated: 0.893 on average over 20 shuffles, where chance is 0.500. Real labels: 0.834 (p = 0.95).
Is `chance` right? It is 0.5 for ROC AUC, and 1 / classes for balanced accuracy. For accuracy, F1, average precision and most others, pass a
cross-validation you trust as `chance`.
The real labels score about as well as shuffled ones. A leak does that when there is little signal, and so does a mix-up: Does the pipeline
use the y it is given?
Folds that never change, such as cv=5, can cause this without a leak, above all if the table is sorted by site, batch or person. Shuffle the
folds of your analysis and run the audit again.
```

The repaired pipeline selects features inside each fold and keeps each patient in one fold. `trusted_cv` is a cross-validation that does both, for any IDs:

```python
def repaired(X, y):
    model = make_pipeline(SelectKBest(k=20), LogisticRegression())
    return trusted_cv(model, scoring="roc_auc", groups=patient)(X, y)


print(audit(repaired, X, y, groups=patient, chance=0.5))
```

```text
no inflation found: 0.506 on average over 20 shuffles, where chance is 0.500. Real labels: 0.420 (p = 0.9).
With 20 shuffles, inflation up to +0.032 cannot be ruled out.
This trusts your `groups`: one individual under two names would hide a leak, and only a clear likeness is noticed.
This also trusts that the score is 0.500 without signal. Too high a number hides a leak.
```

The picture at the top shows both audits. **Your own data may need other arguments.** With one row per person, pass `check_groups=False` instead of `groups`.
`chance=0.5` is right for ROC AUC, but not for accuracy or F1. See [which arguments you need](#which-arguments-do-i-need).

Next: [a real analysis in five steps, and what to do when patients have several rows](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/TUTORIAL.md).

## What the verdict means

- **`inflated`**: the pipeline scores above chance on outcomes that mean nothing. Find the leak and repair it. Do not just subtract the excess. A sound
  pipeline is flagged by chance in about 5% of audits, and more often in a few cases listed under [limits](#limits).
- **`no inflation found`**: nothing clear at this number of shuffles. The result says how much can still be hidden.
- **`cannot tell`**: the audit cannot separate a sound pipeline from a leaky one here. The result says why, and what would settle it.
  That is also the answer when you do not say what `chance` is.
- **`slightly above chance`**: a clear excess, but smaller than the `min_inflation` you chose.

`p` answers another question: does the real score beat the shuffled ones? With 20 shuffles it cannot be below 0.048.
[How the verdict is reached](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/GUIDE.md#how-it-works).

## Which arguments do I need?

| Your data | Pass |
|---|---|
| One row per person | `check_groups=False` |
| Several rows per person, one outcome each | `groups=person` |
| Batches or sites | also `strata=site`, and `chance=trusted_cv(...)` for every score, AUC too ([how to read it](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/GUIDE.md#several-sites-or-batches)) |
| The outcome changes within a person | `strata=person, check_groups=False`, and `chance=trusted_cv(..., groups=person)`, once your analysis keeps each person in one fold ([why](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/GUIDE.md#an-outcome-that-changes-within-a-person)) |
| A time series | `order=time`, with `groups=series` for several or `check_groups=False` for one, and [a forecast you trust](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/GUIDE.md#time-series) as `chance` |
| ROC AUC or balanced accuracy, two classes | `chance=0.5` |
| Accuracy, F1, average precision and other scores | `from deadsalmon import trusted_cv`, then `chance=trusted_cv(model, scoring="f1", groups=person)`, with [the same model and folds](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/GUIDE.md#scores-other-than-auc) as yours. If your analysis is a `trusted_cv` too, give one of them `seed=1` |
| A number to predict (regression) | the same, with `scoring="r2"` or an error such as `"neg_mean_absolute_error"` |
| A table sorted by site, batch or person | folds that are shuffled. scikit-learn's `cv=5` takes the rows in blocks, which [can fake or hide a leak](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/VALIDATION.md#sorted-tables) |
| One person or site left out at a time | `chance=trusted_cv(..., groups=person, folds=N)`, where N is the number of them |
| One training and one test file | join them, and [split again inside the function](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/GUIDE.md#one-training-and-one-test-set) |
| No IDs | nothing, or `groups="inferred"` to guess them. This [can expose a leak, but never clears a pipeline](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/GUIDE.md#if-you-have-no-ids) |

## Check a script from the command line

A script that runs as `python analysis.py INPUT.csv OUTPUT.json` and writes `{"auc": 0.87}` can be audited as it is. For an error, add `--lower-is-better`, and for files that it imports, `--with FILE`. Its own mistakes show up,
whoever or whatever wrote it. **It runs without network access and can only write to its own folder, but it can still read your files.**
[The guide](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/GUIDE.md#check-a-script-from-the-command-line) has a full example, other scores and a loop over many scripts.

    pip install "deadsalmon[replay] @ git+https://github.com/BANTURAKESH/deadsalmon"
    deadsalmon replay analysis.py data.csv --groups patient_id

## Do AI agents report signal that is not there?

Often, when nothing in the table names the individual. Five AI models wrote 568 prediction scripts. On eight real datasets without signal, 55 of 115 scripts had an
inflated AUC when no column named the individual (38% to 63% when whole datasets are drawn again), and 0 of 115 when one did. Most came from the two smaller models: 43 of 46, against 12 of 69 (4% to 41%) from the three larger ones.
Giving agents an early version of this library lowered inflated scripts from 22 to 13 of 40 (one-sided p = 0.016 at the planned limit of 0.05 AUC, but 0.06 at 0.045). It did not clearly beat a written
warning (20 of 40), and it told the agents behind all 13 that no inflation was found. Newer versions say "cannot tell" there, and nobody has tested whether that helps.

The datasets were chosen because ignoring repeats inflates scores there, nobody else can verify that the rules came before the results, and the author of the library ran the test.
[All results and limits](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/BENCHMARK.md) ·
[try your own agent](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/TASKSET.md)

## Limits

- **Blind spot:** a feature that secretly encodes the outcome is not flagged (0 of 40 tables, at a real AUC of 0.98).
- **Small leaks can be missed.** With 20 shuffles, inflation of 0.01 AUC was flagged in 7 of 40 tables, and 0.04 AUC in 32 of 40.
- **It trusts the IDs you give.** If one person has two IDs, a leak can stay hidden, and only a clear likeness gets a warning. Without IDs, weak repeats go unnoticed and can still inflate a score.
- **Few individuals say little.** If their outcomes can be handed out in fewer than 20 ways, as with 5 individuals and two classes, an excess gives `cannot tell`. A clean result means little then too.
  With 8 or 10 individuals, folds that never change got up to 22% of sound pipelines flagged, and with very uneven individuals 11% to 16%. With `trusted_cv` as the analysis it was 7% to 9% and 2% to 5%.
- **Time series that change slowly** are flagged too often, 10.5% and 12.6% of the time in our simulations instead of about 5%, even with a trusted forecast.
- **Folds that never change** (scikit-learn's `cv=5`) can fake or hide a leak. On tables sorted by site, sound pipelines were called inflated in up to 152 of 200 tables, and a small leak was cleared in 147 of 200.
  With shuffled folds it was at most 14 and 5. Few individuals and very skewed values do this too, less often. The result says when neighbouring rows look alike, but it cannot see your folds.
- **The security of the sandbox has not been reviewed**, and scripts can read your files ([more](https://github.com/BANTURAKESH/deadsalmon/blob/main/SECURITY.md)).

The first two limits come from [`results/kill_test.json`](https://github.com/BANTURAKESH/deadsalmon/blob/main/results/kill_test.json), those for few individuals from
[`results/few_individuals.txt`](https://github.com/BANTURAKESH/deadsalmon/blob/main/results/few_individuals.txt) and [`results/few_individuals_baseline.txt`](https://github.com/BANTURAKESH/deadsalmon/blob/main/results/few_individuals_baseline.txt), those for sorted tables from
[`results/sorted_tables.txt`](https://github.com/BANTURAKESH/deadsalmon/blob/main/results/sorted_tables.txt), and those for time series from
[`results/harder_cases_0.2.0.txt`](https://github.com/BANTURAKESH/deadsalmon/blob/main/results/harder_cases_0.2.0.txt). All of them use simulated data.

## More

- [Guide](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/GUIDE.md): recipes, options, common messages, and what to write in a paper.
  [Tutorial](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/TUTORIAL.md). [All functions](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/API.md).
- [How well it works](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/VALIDATION.md): a sound pipeline was flagged in 4% of 200 simulated tables, and
  feature selection before the split and patient overlap in 100%.
- **The idea is not new.** scikit-learn's `permutation_test_score` shuffles within its `groups`. This library moves whole groups, reruns every step and compares the average with chance.
  [The same page](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/VALIDATION.md#earlier-work-and-similar-tools) credits earlier work and compares similar tools.
- [Contributing](https://github.com/BANTURAKESH/deadsalmon/blob/main/CONTRIBUTING.md) · [Changes](https://github.com/BANTURAKESH/deadsalmon/blob/main/CHANGELOG.md) ·
  [Rules of the benchmark](https://github.com/BANTURAKESH/deadsalmon/blob/main/PROTOCOL.md). The project was first called `nullaudit`, and some records keep that name.
- **The name** comes from a [2009 study](https://doi.org/10.1016/S1053-8119%2809%2971202-9) that scanned the brain of a dead salmon. Without correcting for multiple
  comparisons, the scan showed brain activity.
- **Citing:** please cite this repository ([CITATION.cff](https://github.com/BANTURAKESH/deadsalmon/blob/main/CITATION.cff)) and the version you used.
- **Licence:** [MIT](https://github.com/BANTURAKESH/deadsalmon/blob/main/LICENSE), for the code and the saved results. It does not cover the datasets, or the
  rows from them that appear in transcripts. Those keep [their own terms](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/BENCHMARK.md#datasets).
