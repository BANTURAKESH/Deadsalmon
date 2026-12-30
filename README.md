# deadsalmon

**Is your model's score real, or a mistake in the analysis? Shuffle the outcomes, rerun everything, and see.**

[![Open the demo in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BANTURAKESH/deadsalmon/blob/main/docs/demo.ipynb)
The demo runs in your browser and also takes your own CSV.

![Two pipelines on the same pure noise, each rerun on 20 shuffled outcomes. The one with a leak has a mean AUC of 0.92 and is called inflated. The repaired one has a mean AUC of 0.50, near the 0.5 of guessing, and no inflation is found.](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/quickstart.svg?raw=true)

On outcomes that mean nothing, a sound analysis scores like guessing. If yours still scores well, something in it leaks: features were chosen before the split, say, or
one patient is in both training and test. `audit` reruns your whole analysis on 20 shuffled copies of the outcomes and says
whether it still scores above chance. It does not name the leak, but the [tutorial](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/TUTORIAL.md) shows how to find it.

In 200 simulated tables, a sound analysis was flagged in 4%. Features chosen before the split, and patients in both training and test, were caught in 100%
([how it was tested](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/VALIDATION.md)). Small leaks can be missed, and **a feature that gives the outcome away is not seen** ([limits](#limits)).

## Install

It needs Python 3.10 or newer, and git. It is not on PyPI yet:

    pip install "git+https://github.com/BANTURAKESH/deadsalmon" scikit-learn pandas

The library itself needs only numpy and scipy. The examples use the other two. On a Mac, take Python 3.11 or newer: the last SciPy for 3.10 did not load on the one we tried.

**For a paper or a pipeline, install one fixed version**, because the line above takes the newest code. Add `@` and a [commit](https://github.com/BANTURAKESH/deadsalmon/commits/main), such as this one of version 0.5.2:

    pip install "git+https://github.com/BANTURAKESH/deadsalmon@0e6b15d2fb8f00f94cd8b101b00612b9db566a1b"

[What a version number means](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/API.md#what-a-version-number-means).

## See it work

You can paste this as it is. The features are random numbers, so an honest AUC is about 0.5:

```python
import numpy as np
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

from deadsalmon import audit

np.random.seed(0)  # so that you see the same numbers
X = np.random.normal(size=(100, 2000))  # 100 people, 2,000 random numbers each
y = np.arange(100) % 2  # ill or not, unrelated to X


def score(model, X, y):
    return cross_val_score(model, X, y, cv=StratifiedKFold(5, shuffle=True), scoring="roc_auc").mean()


def leaky(X, y):  # the mistake: the 20 best columns are chosen with the test rows
    return score(LogisticRegression(), SelectKBest(k=20).fit_transform(X, y), y)


def repaired(X, y):  # chosen inside each fold
    return score(make_pipeline(SelectKBest(k=20), LogisticRegression()), X, y)


for pipeline in (leaky, repaired):
    result = audit(pipeline, X, y, chance=0.5, check_groups=False)  # 0.5 is guessing for an AUC, and each row is another person
    print(f"{pipeline.__name__}: AUC {result.real_score:.2f}, on shuffled outcomes {result.null_scores.mean():.2f} -> {result.verdict}")
```

```text
leaky: AUC 0.95, on shuffled outcomes 0.92 -> inflated
repaired: AUC 0.48, on shuffled outcomes 0.50 -> no inflation found
```

The first analysis would have been reported as an AUC of 0.95. It scores as well on shuffled outcomes, so the score comes from the mistake.

## Now your own table

Change the file name, the two column names and **the body of `my_pipeline`: your own analysis goes there**, with every step that sees the outcome, and one score comes out. A step left out cannot be checked.
The audit judges only what is in there. The analysis below is a common one, to show the form. With fewer than 20 columns of numbers, take `SelectKBest(k=20)` out.

```python
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from deadsalmon import audit

table = pd.read_csv("patients.csv")
y, person = table["disease"], table["patient"]  # two outcomes, the same in all rows of one person
X = table.drop(columns=["disease", "patient"]).select_dtypes(["number", "bool"])  # drop row numbers and other IDs too
print("Not used, because they are not numbers:", *table.columns.difference([*X.columns, "disease", "patient"]))


model = make_pipeline(SimpleImputer(), StandardScaler(), SelectKBest(k=20), LogisticRegression(max_iter=1000))


def my_pipeline(X, y):  # put your own analysis here
    return cross_val_score(model, X, y, cv=StratifiedKFold(5, shuffle=True), scoring="roc_auc").mean()


print(audit(my_pipeline, X, y, groups=person, chance=0.5))
```

**One cell with text, such as `<0.5`, turns a whole column into text, and then it is not used.** Clean such columns, or encode them as your analysis does, or the audit does not cover them.

The result starts with the verdict, and then says what it rests on and what to do. With one row per person, pass `check_groups=False` to `audit` in place of `groups=person`.
With several, this example comes out `inflated` if the rows of one person are alike, because its folds split them. `trusted_cv` keeps each person in one fold:
after `from deadsalmon import trusted_cv`, the last line of `my_pipeline` becomes `return trusted_cv(model, scoring="roc_auc", groups=person)(X, y)`.
[Other designs and scores](#which-arguments-do-i-need) need other arguments.

- **Other kinds of data go in as they are:** arrays, sparse tables, AnnData objects (`.h5ad`), PyTorch tensors, HuggingFace datasets or a list of molecules
  ([an example of each](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/GUIDE.md#data-as-you-have-it)).
- **It takes 21 runs of your pipeline**, and 20 more of the comparison if you pass a function such as `trusted_cv(...)` as `chance`. For slow ones, there are [parallel runs, and a file that keeps finished scores](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/GUIDE.md#running-faster).
- On Windows, `audit` should work, but we have not tried it.

Next: [a real analysis in five steps, from suspicion to repair](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/TUTORIAL.md).

## What the verdict means

- **`inflated`**: the pipeline scores above chance on outcomes that mean nothing. Find the leak and repair it. Do not just subtract the excess. A sound
  pipeline is flagged by chance in about 5% of audits, and more often in a few cases listed under [limits](#limits).
- **`no inflation found`**: nothing clear at this number of shuffles. The result says how large the average inflation on this table can still be.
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
| A time series | `order=time`, with `groups=series` for several or `check_groups=False` for one, and as `chance` [a forecast you trust](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/GUIDE.md#time-series), with the same gap before the test period as yours |
| ROC AUC, averaged over the folds, or balanced accuracy, two classes | `chance=0.5`. For balanced accuracy, every fold needs both classes, as with `StratifiedKFold` ([why](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/GUIDE.md#scores-other-than-auc)). If some people have many more rows than others and one outcome is rare, `chance=trusted_cv(...)` ([why](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/VALIDATION.md#people-with-very-different-numbers-of-rows)) |
| One score for the predictions of all folds together, as after `cross_val_predict`: ROC AUC, F1, R² or any other | `chance=trusted_cv(..., pooled=True, folds=N)`, with the folds of your analysis: `KFold` and `GroupKFold` also need `balanced=False`. Without `pooled=True`, sound analyses [can look inflated and leaks can stay hidden](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/VALIDATION.md#other-scores-for-all-folds-together). Such an AUC is below 0.5 without signal, so 0.5 [can hide a leak](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/VALIDATION.md#one-auc-for-all-folds-together) |
| Accuracy, F1, average precision and other scores, averaged over the folds | `from deadsalmon import trusted_cv`, then `chance=trusted_cv(model, scoring="f1", groups=person)`, with [the same model and folds](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/GUIDE.md#scores-other-than-auc) as yours. `KFold` and `GroupKFold` also need `balanced=False`, or weak leaks can stay hidden. F1 needs the outcome as 0 and 1: `y = (table["disease"] == "yes").astype(int)` |
| A number to predict (regression) | the same, with `scoring="r2"` or an error such as `"neg_mean_absolute_error"`. In the example above, `KFold(5, shuffle=True)`, `Ridge()` and `SelectKBest(f_regression, k=20)` take the place of the parts for classes ([an example](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/GUIDE.md#regression-and-models-outside-scikit-learn)) |
| A table sorted by site, batch or person | folds that are shuffled. scikit-learn's `cv=5` takes the rows in blocks, which [can fake or hide a leak](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/VALIDATION.md#sorted-tables) |
| One person or site left out at a time | `chance=trusted_cv(..., groups=person, folds=N)`, where N is the number of them, and `pooled=True` for one score of all predictions together, which ROC AUC, R², F1, average precision and RMSE need |
| One training and one test file | join them, and [split again inside the function](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/GUIDE.md#one-training-and-one-test-set) |
| No IDs | nothing, or `groups="inferred"` to guess them. This [can expose a leak, but never clears a pipeline](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/GUIDE.md#if-you-have-no-ids) |

**If your analysis is a `trusted_cv` too, as after the repair above, give the one in `chance` another seed: `trusted_cv(..., seed=1)`.** With the same seed both get the same folds, and the
answer is `cannot tell`.

## Check a script from the command line

A script that runs as `python analysis.py INPUT.csv OUTPUT.json` and writes `{"auc": 0.87}` can be audited as it is. For an error, add `--lower-is-better`, and for files that it imports, `--with FILE`. Its own mistakes show up,
whoever or whatever wrote it. **It runs without network access and can only write to its own folder, but it can still read your files.**
[The guide](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/GUIDE.md#check-a-script-from-the-command-line) has a full example, other scores and a loop over many scripts.

    pip install "deadsalmon[replay] @ git+https://github.com/BANTURAKESH/deadsalmon"
    deadsalmon replay analysis.py patients.csv --outcome disease --groups patient

Without `--outcome`, the column must be called `outcome`.

## Check it in your automated tests

```py
from deadsalmon.testing import assert_not_inflated

def test_the_analysis_does_not_leak():
    assert_not_inflated(audit(my_pipeline, X, y, groups=person, chance=0.5, n_null=40, alpha=0.01))
```

It fails when the analysis is inflated, and also when the audit cannot tell. For a script, `deadsalmon replay ... --strict --n-null 40 --alpha 0.01` does the same with exit code 1. **With these settings a sound analysis fails in about
1 of 50 cases**, and with the defaults in about 1 of 10. It is more with very few people on one fixed split, and with slow time series
([measured](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/VALIDATION.md#in-automated-tests)). [What to do when it fails](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/GUIDE.md#in-automated-tests).

## Do AI agents make this mistake?

Often, when nothing in the table names the individual. We asked for five AI models, and they wrote 568 prediction scripts. On eight real datasets without signal, **55 of 115 scripts had an
inflated AUC when no column named the individual** (38% to 63% when whole datasets are drawn again), and 0 of 115 when one did. Most came from the two smaller models: 43 of 46, against
12 of 69 (4% to 41%) from the three larger ones.

![Bar chart of the share of inflated scripts, with one dot per dataset. Panel a, eight real datasets: 0 of 46 scripts of two smaller AI models with an ID column and 43 of 46 without one, 0 of 69 and 12 of 69 for three larger models. Panel b, only the five of these eight that were a fresh test: 0 of 50 and 30 of 50. Panel c, a separate experiment without an ID column: 22 of 40 with no help, 20 of 40 with a written warning, 13 of 40 with an early version of deadsalmon, which did not clearly beat the warning.](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/agents.svg?raw=true)

- **What the agents said:** without a named individual, 43 of 115 reports said that there is signal, 38 of them from the smaller models. With one, it was 5 of 115.
- **Did this library help them?** With an early version of it, 13 of 40 scripts were inflated, against 22 of 40 without it (one-sided p = 0.016 at the planned limit of 0.05 AUC, but 0.06 at 0.045).
  It did not clearly beat a written warning (20 of 40). Only one of the 40 agents was ever told "inflated", so the help probably came from the guide and the guessed groups, not from the audit.
  All 13 were told that no inflation was found. Newer versions say "cannot tell" there, and nobody has tested whether that helps.
- **Limits:** the datasets were chosen because ignoring repeats inflates scores there, so this is not how often agents fail in general. 390 of the 568 runs used the eight real datasets and 178 used simulated ones. The comparison above rests
  on 230. With only eight datasets, its ranges are probably too narrow. An older model answered in 14 of the 352 runs where that can be checked, and the result holds without them. The other 216 do not name their model. Nobody else can
  verify that the rules came before the results, and the author of the library ran the test.

[All results and limits](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/BENCHMARK.md) · [try your own agent](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/TASKSET.md)

## Limits

- **Blind spot:** a feature that secretly encodes the outcome is not flagged (0 of 40 tables, at a real AUC of 0.98). [A short recipe](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/GUIDE.md#features-that-give-the-outcome-away)
  lists the columns to look at first, but it cannot rule one out.
- **What you did before the audit is not checked**, such as choosing features, dropping rows by their outcome or adding noisy copies of rare cases. Put every step that uses the outcome inside your function.
- **Small leaks can be missed.** With 20 shuffles, inflation of 0.01 AUC was flagged in 7 of 40 tables, and 0.04 AUC in 32 of 40.
- **It trusts the IDs you give.** If one person has two IDs, a leak can stay hidden. The warning about that is often missing, above all if people differ in only a few independent ways
  ([how often](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/VALIDATION.md#individuals-that-differ-in-only-a-few-ways)). Without IDs, weak repeats go unnoticed and can still inflate a score.
- **People with very different numbers of rows** can lift an AUC over rows above 0.5 without a leak, if one outcome is rare. An excess of that size gives `cannot tell`, also when it is a leak: up to about 0.18 AUC in our test with 1 to 100 rows per person and 10% cases, and 0.05 with 2 to 8 rows.
  Such an analysis can still be called inflated: in the worst case we built, in up to 29 of 100 tables with five folds, and in up to all of them with eight. `chance=trusted_cv(...)` with as many folds as yours tells them apart.
  With `GroupKFold` and a rare outcome, the audit mostly stops with an error, because a fold ends up with one class. Then use `trusted_cv` as your analysis too, with another seed, and leave out `balanced=False` in both
  ([how often](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/VALIDATION.md#people-with-very-different-numbers-of-rows)).
- **Few individuals say little.** If their outcomes can be handed out in fewer than 20 ways, as with 5 individuals and two classes, an excess gives `cannot tell`, unless it is below your `min_inflation`. A clean result means little then too.
  With 8 or 10 individuals, folds without shuffling got up to 22% of sound pipelines flagged, and with very uneven individuals 11% to 16%, or 15% to 18% if the outcome also changes within a person. With `trusted_cv` as the analysis it was 7% to 9%, 2% to 5%, and 7% to 8%.
- **Time series that change slowly** are flagged too often, 10.5% and 12.6% of the time in our simulations instead of about 5%, even with a trusted forecast. More shuffles make this
  [worse](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/VALIDATION.md#slow-series-and-more-shuffles): about 24% with 100.
- **Folds without shuffling** (scikit-learn's `cv=5`) can fake or hide a leak. On tables sorted by site, sound pipelines were called inflated in up to 152 of 200 tables, and a small leak was cleared in 147 of 200.
  With shuffled folds it was at most 14 and 5. Few individuals and very skewed values do this too, less often. The result says when neighbouring rows look alike, but it cannot see your folds.
- **The security of the sandbox has not been reviewed**, and scripts can read your files ([more](https://github.com/BANTURAKESH/deadsalmon/blob/main/SECURITY.md)).

Those on the blind spot and on small leaks come from [`results/kill_test.json`](https://github.com/BANTURAKESH/deadsalmon/blob/main/results/kill_test.json), those for few individuals from
[`results/few_individuals.txt`](https://github.com/BANTURAKESH/deadsalmon/blob/main/results/few_individuals.txt), [`results/few_individuals_baseline_0.4.0.txt`](https://github.com/BANTURAKESH/deadsalmon/blob/main/results/few_individuals_baseline_0.4.0.txt)
and [`results/uneven_visits_0.4.0.txt`](https://github.com/BANTURAKESH/deadsalmon/blob/main/results/uneven_visits_0.4.0.txt), those for sorted tables from
[`results/sorted_tables_0.4.0.txt`](https://github.com/BANTURAKESH/deadsalmon/blob/main/results/sorted_tables_0.4.0.txt), and those for time series from
[`results/harder_cases_0.2.0.txt`](https://github.com/BANTURAKESH/deadsalmon/blob/main/results/harder_cases_0.2.0.txt) and
[`results/slow_series_0.7.0.txt`](https://github.com/BANTURAKESH/deadsalmon/blob/main/results/slow_series_0.7.0.txt). All of them use simulated data. [On real data](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/VALIDATION.md#on-real-data) there is less evidence: mostly for people in both
training and test, and for three time series.

## More

- [Guide](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/GUIDE.md): recipes, options, common messages, and what to write in a paper.
  [Tutorial](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/TUTORIAL.md). [All functions](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/API.md).
- [How well it works](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/VALIDATION.md), and what every number comes from.
- **The idea is not new.** scikit-learn's `permutation_test_score` shuffles within its `groups`. This library moves whole groups, reruns every step and compares the average with chance, or with a comparison on the same shuffles, and it says when it cannot tell.
  [The same page](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/VALIDATION.md#earlier-work-and-similar-tools) credits earlier work and compares similar tools.
- [Contributing](https://github.com/BANTURAKESH/deadsalmon/blob/main/CONTRIBUTING.md) · [Changes](https://github.com/BANTURAKESH/deadsalmon/blob/main/CHANGELOG.md) ·
  [Rules of the benchmark](https://github.com/BANTURAKESH/deadsalmon/blob/main/PROTOCOL.md). The project was first called `nullaudit`, and some records keep that name.
- **The name** comes from a [2009 study](https://doi.org/10.1016/S1053-8119%2809%2971202-9) that scanned the brain of a dead salmon. Without correcting for multiple
  comparisons, the scan showed brain activity.
- **Citing:** please cite this repository ([CITATION.cff](https://github.com/BANTURAKESH/deadsalmon/blob/main/CITATION.cff)) and the version you used, with the commit.
- **Licence:** [MIT](https://github.com/BANTURAKESH/deadsalmon/blob/main/LICENSE), for the code and the saved results. It does not cover the datasets, or the
  rows from them that appear in transcripts. Those keep [their own terms](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/BENCHMARK.md#datasets).
