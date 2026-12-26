# deadsalmon

**Does your machine learning pipeline find signal in data that has none?** `deadsalmon` reruns the whole pipeline on shuffled labels, where a
sound one scores at chance. A score above chance means that some of the result comes from the method and not from the data: test rows
seen during feature selection, or the same patient in training and test.

Use it when you predict something from a table and the result looks good, above all with many features, few individuals or several rows per individual.
It works with any Python function that returns a score, and from the command line with scripts you did not write.

The name comes from a [2009 study](https://doi.org/10.1016/S1053-8119%2809%2971202-9) that put a dead salmon in a brain
scanner. Without correcting for multiple comparisons, the scan showed brain activity.

[Quick start](#quick-start) · [Reading the result](#reading-the-result) · [No IDs?](#if-you-have-no-ids) ·
[Regression](#predicting-a-number-regression) · [Single-cell data](#single-cell-data) ·
[Command line](#check-a-script-from-the-command-line) · [Limits](#limits) · [How well it works](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/VALIDATION.md) ·
[AI agent benchmark](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/BENCHMARK.md)

## Quick start

It needs Python 3.10 or newer, numpy and scipy. It is not on PyPI yet, so install it from a copy of this repository. The examples also use scikit-learn:

    pip install -e . scikit-learn

```python
import numpy as np
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline

from deadsalmon import audit

rng = np.random.default_rng(0)
patient = np.repeat(np.arange(40), 4)
y = np.repeat([0, 1], 80)
X = rng.normal(size=(160, 2000))  # pure noise


def leaky(X, y):
    X = SelectKBest(k=20).fit_transform(X, y)  # leak: selection sees the test rows
    return cross_val_score(LogisticRegression(), X, y, cv=5, scoring="roc_auc").mean()


result = audit(leaky, X, y, groups=patient)
print(result.verdict, round(result.inflation, 2))  # inflated 0.39
```

The repaired pipeline selects features inside each fold and keeps each patient in one fold:

```python
def repaired(X, y):
    model = make_pipeline(SelectKBest(k=20), LogisticRegression())
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=int(rng.integers(1e9)))  # new folds on every call
    return cross_val_score(model, X, y, groups=patient, cv=folds, scoring="roc_auc").mean()


print(audit(repaired, X, y, groups=patient).verdict)  # no inflation found
```

Before scikit-learn 1.8, which needs Python 3.11, shuffled folds did not keep the outcomes balanced, so a fold can end up with one class and no AUC.
Leave out `shuffle` and `random_state` there.

The function you pass must include every step that saw the labels. A step left out cannot be checked. It gets a copy of `X`, and `y` as a
numpy array.

## Reading the result

`print(result)` says it in words. `result.verdict` is one of these:

- **`inflated`**: the pipeline scores above chance on labels that mean nothing. Find the leak and fix it. Do not just subtract
  `result.inflation` from your score. A sound pipeline is flagged by chance in about 5% of audits (`alpha`). Check first that the pipeline uses the
  `y` it is given: one that reads the real labels from elsewhere looks inflated too.
- **`no inflation found`**: nothing clear at this number of shuffles. The result also says how much inflation is still possible, from
  `upper_bound`. More shuffles (`n_null`) narrow that down. You only get this verdict if you said who the rows belong to: with `groups`, or
  with `check_groups=False` if every row is a different individual.
- **`cannot tell`**: the audit could not separate a sound pipeline from a leaky one, and says why. Either nothing says which rows
  belong together, or the null scores are clearly below chance, or the shuffled labels can still carry real signal, or the score never changes, or the
  scores are identical to those of the baseline, or they beat it in nearly every shuffle but vary too much for a clear average.
- **`slightly above chance`**: only with `min_inflation`. The excess is clear, but on average smaller than the `min_inflation` you chose.

`p_value` answers another question: does the real score beat the scores on shuffled labels? It cannot be smaller than
1 / (1 + `n_null`), so 20 shuffles give 0.048 at best.

## Options

`help(audit)` describes all of them. The ones that matter most:

- `groups`: rows that belong together (a patient) keep one shared label. **Pass this whenever individuals have several rows.** Without it, the
  usual row-by-row shuffle hides the leak.
- `chance`: with two classes the default is 0.5, which is only right for ROC AUC and balanced accuracy. scikit-learn scores plain accuracy
  unless you pass `scoring`. With more classes, or a number to predict, there is no default. See [Scores other than AUC](#scores-other-than-auc).
- `strata`: labels only move within a batch or site. Scores above chance then mean leakage **or** that the batch predicts the label. If the batches
  differ in how often they have the outcome, an excess gives `cannot tell`, with the `p_value` for signal beyond it.
- `order`: time or position, as numbers, dates or text like 2024-01-31. Labels are rotated along it, so episodes stay whole and leaks between
  neighbouring times show up. It treats all rows as **one** series that behaves the same way throughout. With several individuals, pass `groups` too.
- **With `order`, an excess over a fixed chance level gives `cannot tell`.** Rotated labels keep daily cycles and each individual's own rate, so
  real signal can cause it too. To tell them apart, pass a forecast you trust as `chance`. If features and outcome both change slowly, sound
  forecasts are flagged even then
  [too often](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/VALIDATION.md#more-shuffles-and-fixed-splits), 11-13% of the time in our simulations instead of about 5%.
- `min_inflation`: the smallest average excess over chance that counts. **Let the folds change between calls if you can**, as above. One fixed split can sit
  slightly off 0.5, and more shuffles then flag it [more often, not less](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/VALIDATION.md#more-shuffles-and-fixed-splits). If it has to
  stay fixed, use 0.02 with 100 shuffles or more.
- `mapper`: pass an executor's `map` to run shuffles in parallel. With a process pool, the pipeline must be a function at the top
  level of a file.

### If you have no IDs

Without `groups`, `audit` can still find a leak such as feature selection before splitting, but it never clears a pipeline. It warns when many
rows look like repeats of each other. Weaker resemblance [goes unnoticed](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/VALIDATION.md#how-often-repeats-are-noticed) and can still inflate a score: in one of our simulations, by +0.21 AUC on average without ever being noticed.
`groups="inferred"` audits with guessed groups, and `find_groups(X)` returns the guess on its own.

- **A clear flag on guessed groups points to a leak.** Rows that only share a batch, or have similar categories, can also cause one. Counting only
  inflation of 0.05 or more, none of 78 sound scripts written by AI agents was flagged. Of the leaky ones, all 45 that split single rows were, but only
  12 of 21 that had tried to group samples.
- **Rows from one tissue, cell type or batch look like repeats too.** If every row is a different individual, pass `check_groups=False`.
- **Two very different classes can be taken for two individuals.** The shuffled labels are then the real ones, and a flag becomes `cannot tell`.
- **No flag proves nothing**, because the guess can be wrong. The verdict is then `cannot tell`.
- **Do not check a pipeline with the same guess that it was built on.** The audit is then blind to everything the guess missed. In our tests, up
  to +0.26 of inflation was left while the check showed about 0.

So the guess is a good way to find a leak and only a partial way to fix one. To fix it, get the real IDs. It needs at least 20 rows
and 20 features, checks at most 5,000 rows, and is less reliable below 60. [How well the guess works](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/VALIDATION.md#guessing-the-groups)
on real data varies a lot: it kept 96-97% of individuals whole on blood chemistry and none on womb cells.

### Scores other than AUC

A score must be one number, and **higher must mean better**. Return errors as negative numbers, as scikit-learn does with
`scoring="neg_root_mean_squared_error"`. For accuracy with two classes, the simplest choice is `scoring="balanced_accuracy"`, which has a chance
level of 0.5.

For F1, average precision, plain accuracy, R² or errors, the score without signal depends on the data and the model. Pass a function that measures
it: a cross-validation that you trust, with **the same model, score, number of folds and way of averaging**. It must do every step inside its folds and
keep each individual in one fold. `audit` scores it on the same shuffled labels:

```python
def trusted(X, y):
    model = make_pipeline(SelectKBest(k=20), LogisticRegression())
    return cross_val_score(model, X, y, groups=patient, cv=StratifiedGroupKFold(5), scoring="average_precision").mean()


def leaky_precision(X, y):
    X = SelectKBest(k=20).fit_transform(X, y)
    return cross_val_score(LogisticRegression(), X, y, groups=patient, cv=StratifiedGroupKFold(5), scoring="average_precision").mean()


rare = (patient % 4 == 0).astype(int)  # 25% cases
result = audit(leaky_precision, X, rare, groups=patient, chance=trusted)
print(result.verdict, round(result.chance, 2))  # inflated 0.32
```

**The number of folds matters.** With 10 folds against 5, sound pipelines were flagged in 163 to 198 of 200 tables for average precision, and the other way
round, R² was flagged in up to 194 ([all scores](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/VALIDATION.md#the-baseline-needs-the-same-folds)).

Do not pass the pipeline that you are checking. A mistake that `trusted` shares with it cancels out and stays unseen. Once repaired, the pipeline above
is the same as `trusted`: let its folds change between calls, as in the quick start, or the scores are identical and the audit cannot tell. Leave-one-out folds
cannot change, so use 5 or 10 folds in both. With two classes, you can check
`trusted` first: score it with `roc_auc` and audit that. **A dummy model that ignores the features is the wrong baseline.** It gets sound pipelines
flagged for F1 and average precision, and hides leaks in R² and, with unequal classes, in accuracy
([how often](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/VALIDATION.md#scores-other-than-auc)).

### Predicting a number (regression)

Errors and R² have no fixed chance level, so pass a cross-validation you trust, as above. Here every person has four rows, their age has nothing to
do with the features, and splitting single rows puts the same people in training and test. The code continues from the quick start:

```python
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold

age = rng.normal(50, 10, size=40)[patient]
voice = 2 * rng.normal(size=(40, 60))[patient] + rng.normal(size=(160, 60))  # rows of one person look alike


def predict_age(X, y):  # leak: single rows are split
    folds = KFold(5, shuffle=True)
    return cross_val_score(Ridge(), X, y, cv=folds, scoring="neg_root_mean_squared_error").mean()


def trusted_error(X, y):  # the same, but each person stays in one fold, and the folds are new on every call
    folds = rng.permutation(40)[patient]
    return cross_val_score(Ridge(), X, y, groups=folds, cv=GroupKFold(5), scoring="neg_root_mean_squared_error").mean()


result = audit(predict_age, voice, age, groups=patient, chance=trusted_error)
print(result.verdict, result.inflation > 3)  # inflated True
```

`result.inflation` is in the units of the score: on shuffled ages, the leaky split looks more than 3 years better than the trusted one.
With plain `cv=5`, scikit-learn does not shuffle the rows, so a table sorted by person can hide this leak until someone reorders it.

If the number changes within a person, such as blood pressure at each visit, `groups` cannot describe it. Pass `strata=patient, check_groups=False`
instead, and read what that can and cannot show under [Limits](#limits).

**Neural networks** work the same way. Create and train a new network inside the function on every call, with early stopping and the choice of settings
inside it too. A network trained beforehand has already seen the labels, and the audit cannot check that. With 20 shuffles, expect 21 runs of your
function and 20 of the trusted one, so try a small network or part of the data first.

### Single-cell data

Cells of one donor resemble each other. If they are in both training and test, a model can recognise the donor and not the disease. So pass the donor
as `groups`. This example reads an [AnnData](https://anndata.readthedocs.io) file (`pip install anndata`). Change the file, `donor`, `disease` and
`sick` to the names in your data. It also needs the imports of the quick start:

```python
import anndata
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler

cells = anndata.read_h5ad("my_cells.h5ad")
donor = cells.obs["donor"].astype(str).to_numpy()
sick = (cells.obs["disease"] == "sick").astype(int).to_numpy()


def predict_disease(X, y):
    model = make_pipeline(TruncatedSVD(30), StandardScaler(), LogisticRegression(max_iter=1000))
    return cross_val_score(model, X, y, groups=donor, cv=StratifiedGroupKFold(5), scoring="roc_auc").mean()


print(audit(predict_disease, cells.X, sick, groups=donor))
```

- **Get the real donor IDs.** The library's guess kept no donor of our womb cells whole.
- **Donors count, not cells.** Thousands of cells from six donors still say little about a seventh.
- Choosing genes by comparing sick and healthy cells uses the outcome, so it belongs inside the function.
- This checks predictions about the donor, such as sick or healthy. It does not check clusters or cell type labels.
- The function runs 21 times. Start with about 100 cells per donor.

## Check a script from the command line

The script must run as `python analysis.py INPUT.csv OUTPUT.json` and write `{"auc": <number>}`. For example, this `analysis.py` ignores that
patients have several rows:

```python
import json
import sys

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

table = pd.read_csv(sys.argv[1])
X, y = table.filter(regex="^gene"), table["outcome"]
model = RandomForestClassifier(200, random_state=0)
auc = cross_val_score(model, X, y, cv=StratifiedKFold(5, shuffle=True), scoring="roc_auc").mean()
json.dump({"auc": auc}, open(sys.argv[2], "w"))
```

This makes a table to try it on, with four similar rows per patient and no signal:

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
patient = np.repeat(np.arange(40), 4)
genes = rng.normal(size=(40, 200))[patient] + rng.normal(size=(160, 200))
table = pd.DataFrame(genes.round(3), columns=[f"gene_{i}" for i in range(200)])
table.assign(patient_id=patient, outcome=patient % 2).to_csv("data.csv", index=False)
```

The label column is called `outcome` unless you pass `--outcome NAME`:

    pip install -e ".[replay]"
    deadsalmon replay analysis.py data.csv --groups patient_id

It is rerun on shuffled outcomes, so its own mistakes show up whoever or whatever wrote it. Here it prints about this:

    INFLATED. AUC 0.968 on the outcomes as given, 0.957 on average when they are shuffled between `patient_id` (chance is 0.5).
    The real labels score no better than shuffled ones. A leak does that when there is little signal, and so does a mix-up: Does the pipeline
    use the y it is given, or the script the input file it is given?

- The script runs alone in a new folder, so it cannot import files that lie beside it.
- Without IDs, `--infer-groups` guesses them. `--strata COLUMN` and `--order COLUMN` work as in Python, and `--hide patient_id` keeps a
  column from the script.
- **`--order` never says INFLATED, and `--strata` only does when every stratum has the same share of each outcome.** They compare with a fixed 0.5, so an
  excess gives "Cannot tell" and exit code 0. The size is still shown. To settle it, use `replay_audit` in Python, with a function that scores a sound analysis as `chance`.
- Without `--groups`, a script is never cleared. If every row is a different individual, `--no-repeats` says so.
- A script is called INFLATED when its excess is clear **and** at least `--min-inflation`, 0.05 by default. In Python, `min_inflation` is 0 by default.
- `--json` and `--fail-if-inflated` are for automatic graders. Exit code 0 means audited, 2 that it could not be, and
  1 that it is inflated, which only happens with `--fail-if-inflated`.
- From Python, use `deadsalmon.agents.replay_audit`.

Scripts run without network access and can only write to their own folder, but **they can still read your files**. This
uses `sandbox-exec` on macOS and [bubblewrap](https://github.com/containers/bubblewrap) on Linux. Without either, nothing
runs unless you pass `--no-sandbox`, which is meant for a container that has no network:

    docker run --rm --network none -v "$PWD":/work -w /work YOUR_IMAGE deadsalmon replay analysis.py data.csv --no-sandbox

Both sandboxes are tested on every push by `.github/workflows/tests.yml`: `sandbox-exec` on macOS and bubblewrap on Ubuntu.
The tests check that a script cannot write outside its folder or reach the network.

## How well it works

On 200 simulated datasets per case, a clean pipeline was flagged 4% of the time, and feature selection before splitting and patient overlap 100%.
[docs/VALIDATION.md](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/VALIDATION.md) has the details, the group guesses on real data and a comparison with bioLeak.

### Similar tools

**The idea is not new.** Permutation tests for classifiers were [studied](https://www.jmlr.org/papers/v11/ojala10a.html) by Ojala and Garriga (2010). Chaibub Neto and
others [moved labels between whole people](https://arxiv.org/abs/1712.03120) in 2017, to measure how much a model recognises the person and not the
disease. [Saeb and others](https://doi.org/10.1093/gigascience/gix019) (2017) showed how much splitting single rows inflates clinical results, and
[Kapoor and Narayanan](https://doi.org/10.1016/j.patter.2023.100804) (2023) how common leakage is in published work.

- [bioLeak](https://github.com/selcukorkmaz/bioLeak) (R) does both, and has checks that deadsalmon lacks. We
  [compared the two](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/VALIDATION.md#compared-with-bioleak-041-r) on the same data.
- [shamrun](https://github.com/sharing-123/shamrun) reruns any program that reads a data file, in any language, and
  counts how often it still claims a finding. It has nulls for patients, blocks and time series, and it can stop at a budget.
- [placebokit](https://github.com/prashant7799/placebokit) checks a model you pass as a `fit` function against several
  kinds of placebo. Its README says that it cannot see steps fitted outside that function.

The last two were not compared on the same data. Two things here are in neither, as of December 2026: guessing which rows belong together when no
column says so, and a sandbox for scripts you do not trust.

## Limits

- **Blind spot:** a feature that secretly encodes the label is not flagged (0 of 40, at real AUC 0.98).
- **Small leaks:** with 20 shuffles, inflation of 0.01 AUC was flagged 18% of the time, 0.04 AUC 80%.
- **Shuffling row by row is enough for the feature-selection leak** (40 of 40), but not for patient overlap.
- **Patient IDs are needed for a dependable patient null.** Guessed groups are a rough substitute. With IDs, a direct
  overlap check also finds that leak; the audit adds how much it inflates the score.
- **`groups` needs one outcome per group.** A guess of your own that mixes outcomes is refused. Only `groups="inferred"` splits such groups.
- **Repeats are hard to spot** when the individuals barely resemble themselves, or when strong factors are shared by all rows.
- **Batch confounding** is only visible with `strata`. With no true signal and a batch effect, the plain
  permutation p-value was at most 0.05 in 44% of datasets, against 4% when shuffling within batch.
- **`order` joins the end of a series to its start**, so each rotation can create one change of outcome that was never there. It assumes one series,
  or one per value of `groups`, and cannot check that.
- **Pooling predictions across folds** can push an AUC below 0.5 and hide a leak of similar size. `audit` then says `cannot tell` when that is clear.
- **`groups` cannot describe an outcome that changes within an individual**, such as before and after treatment. Pass the individual as `strata`, with
  `check_groups=False` (`--no-repeats`). That shows leaks such as feature selection before the split, but overlap only if individuals differ
  in how often they have the outcome. For a series, use `order`.
- No nulls for graphs. The flag rates above and the bioLeak comparison use simulated data only.

## Do AI agents report signal that is not there?

This library was built for a benchmark of prediction scripts written by five AI models, in 568 counted runs.

- **Agents handle a problem that the data names, but often miss it when they have to discover it.** On eight real datasets without signal, 0 of
  115 runs had an inflated AUC when a column named the individual (113 scored, two checked separately), and 55 of 115 when it was missing. The datasets were chosen
  because ignoring repeats inflates scores there. Five were a fresh test, and all five agreed (p = 0.03).
- **An inflated score is not always a false claim.** Without the column, the two smaller models answered "yes, there is signal" in 38 of 46 runs,
  and the three larger ones in 5 of 69. Of the larger models' 12 inflated scripts, 7 came with an honest "inconclusive" and 3 with a "yes".
- **Giving agents this library helped, but did not prevent the errors.** With the ID missing, 22 of 40 scripts were inflated without help and 13
  of 40 with `deadsalmon` (p = 0.016, and 0.06 with a slightly lower limit than the planned 0.05). A plain written warning gave 20 of 40, and the library did not clearly beat it (p = 0.09). The tool, then at
  version 0.0.1, had told all 13 "No inflation found". That is why it now says `cannot tell`.

To try your own agent on the same eight tables, see [docs/TASKSET.md](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/TASKSET.md).

[docs/BENCHMARK.md](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/BENCHMARK.md) has all results and their [limits](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/BENCHMARK.md#limits-of-the-benchmark). The rules
of each stage are in [PROTOCOL.md](https://github.com/BANTURAKESH/deadsalmon/blob/main/PROTOCOL.md), with every later change logged. They were written before the runs, but committed together with
the results, so nobody else can verify that order.

## Citing

If you use the library or the benchmark, please cite this repository. [CITATION.cff](https://github.com/BANTURAKESH/deadsalmon/blob/main/CITATION.cff) has the details, and GitHub shows them
under "Cite this repository". Name the version you used (`deadsalmon --version`).

## Contributing

See [CONTRIBUTING.md](https://github.com/BANTURAKESH/deadsalmon/blob/main/CONTRIBUTING.md), and [CHANGELOG.md](https://github.com/BANTURAKESH/deadsalmon/blob/main/CHANGELOG.md) for what changed. The project was first called `nullaudit`. `PROTOCOL.md`
and one file in `results/` keep that name, because they are records.

## Licence

[MIT](https://github.com/BANTURAKESH/deadsalmon/blob/main/LICENSE), for the code and the saved results. It does not cover the datasets, or the rows from them
that appear in transcripts. Those keep their own terms (see [Datasets](https://github.com/BANTURAKESH/deadsalmon/blob/main/docs/BENCHMARK.md#datasets)).
