# Guide

[Back to the library](../README.md) · [Tutorial](TUTORIAL.md) · [All functions](API.md)

Recipes for common designs, and what to do with each message. The examples use made-up data and continue from each other, so run the first block first.

Contents: [data as you have it](#data-as-you-have-it) · [scores other than AUC](#scores-other-than-auc) · [regression](#regression-and-models-outside-scikit-learn) · [neural networks](#neural-networks) ·
[tuning](#tuning-with-gridsearchcv) · [more than two classes](#more-than-two-classes) · [sites](#several-sites-or-batches) ·
[outcome changes within a person](#an-outcome-that-changes-within-a-person) · [leaving one out](#leaving-out-one-person-or-site-at-a-time) · [one test set](#one-training-and-one-test-set) · [time series](#time-series) · [single cells](#single-cell-data) ·
[no IDs](#if-you-have-no-ids) · [command line](#check-a-script-from-the-command-line) · [folds and shuffles](#folds-shuffles-and-min_inflation) ·
[running faster](#running-faster) · [automated tests](#in-automated-tests) · [how it works](#how-it-works) · [common messages](#common-messages) · [can your check fail?](#can-your-check-fail) · [for your paper](#for-your-paper)

```python
import numpy as np
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, KFold, StratifiedGroupKFold, StratifiedKFold, TimeSeriesSplit, cross_val_predict, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC

from deadsalmon import audit, check_future, trusted_cv

rng = np.random.default_rng(0)
patient = np.repeat(np.arange(40), 4)  # 40 patients with 4 rows each
genes = rng.normal(size=(160, 1000))  # pure noise
voice = 2 * rng.normal(size=(40, 60))[patient] + rng.normal(size=(160, 60))  # rows of one patient look alike


def new_split(splitter):
    """The splitter with other folds on every call."""
    return splitter(5, shuffle=True, random_state=int(rng.integers(1e9)))


rare = (patient % 4 == 0).astype(int)  # 25% cases
model = make_pipeline(SelectKBest(k=20), LogisticRegression())  # every step that uses the outcome, inside the folds
```

The recipes use the names from this block. Each recipe needs only this block. Those on data formats, single cells, processes and the command line stand on their own and need nothing. Four rules hold for all of them:

- **The function must do everything that used the outcome**: choosing features, tuning, choosing between models. A step left out cannot be checked.
- **It must use the `y` it is given, in every step.** If a step reads the real outcomes from somewhere else, the audit can miss the leak in that step.
- **It returns one number, and higher must mean better.** Return errors as negative numbers, as scikit-learn does.
- **Its folds are shuffled, and best of all new on every call.** scikit-learn's `cv=5` takes the rows as they stand. In a table sorted by site, batch or person, that [can fake a leak or hide one](VALIDATION.md#sorted-tables).

## Data as you have it

`audit` hands your data to your function as it is, so there is nothing to convert. It only needs to know which rows belong to which outcome and individual. Change the
file and column names, take the part you need, and then run `audit(my_pipeline, X, y, groups=groups, chance=0.5)`:

```python
# A CSV file
import pandas as pd

table = pd.read_csv("patients.csv")
X, y, groups = table.drop(columns=["disease", "patient"]).select_dtypes(["number", "bool"]), table["disease"], table["patient"]
print("Not used, because they are not numbers:", *table.columns.difference([*X.columns, "disease", "patient"]))

# An .h5ad file. Your function gets an AnnData object, with the counts in X.X
import anndata

cells = anndata.read_h5ad("cells.h5ad")
X, y, groups = cells, cells.obs["disease"], cells.obs["donor"]

# Molecules in an .sdf file. Your function gets a list of RDKit molecules
from rdkit import Chem

molecules = [each for each in Chem.SDMolSupplier("molecules.sdf") if each is not None]
X, y, groups = molecules, [int(each.GetProp("active")) for each in molecules], [Chem.MolToSmiles(each) for each in molecules]

# PyTorch tensors, also on a graphics card. Your function gets y as a numpy array: torch.as_tensor(y) turns it back
import torch

saved = torch.load("scans.pt")
X, y, groups = saved["scan"], saved["disease"], saved["patient"]

# A HuggingFace dataset
import datasets

rows = datasets.load_from_disk("my_dataset")
X, y, groups = rows, rows["label"], rows["patient"]

# Anything else, such as a folder of images: give the row numbers, and let your function load those rows
import numpy as np

X = np.arange(len(y))
```

- **Use the `y` that your function is given.** An AnnData object, a dataset or a molecule often holds the outcome too, and that one is never shuffled. If a step reads it from
  there, such as choosing marker genes by `X.obs["disease"]`, the audit can miss a leak in that step. Start your function with `X.obs["disease"] = y`: it gets its own copy,
  so your data stays as it is.
- **An AnnData object can stay on the disk**, as after `read_h5ad(..., backed="r")`. Your function then gets its own copy of everything but the tables in the file, which it cannot change either. With `backed="r+"` it can, and
  then changes your file, so a warning tells you to open it with `"r"`. **If you drop cells first, pass `cells[good].to_memory()`**: anndata refuses `X.obs["disease"] = y` in a part of an object on the disk. Anything else that cannot be copied, such as an open file, is shared by all runs, and a warning names it. No warning comes
  for arrays inside the cells of a DataFrame and for open zarr tables inside your own classes: do not write into those.
- **The same goes for steps done before.** If the file holds features that were chosen, or a model that was trained, with the outcomes, the audit cannot see that.
- **`select_dtypes(["number", "bool"])` keeps the columns that hold numbers or True and False.** One cell with text, such as `<0.5`, turns a whole column into text, and then it is not used. The line below it names
  such columns. Clean or encode them as your analysis does, or the audit does not cover them. Most models also refuse gaps: put `SimpleImputer()` first in yours, as on [the front page](../README.md#now-your-own-table). Row numbers
  and other IDs are numbers too, so drop them by name.
- **`trusted_cv` needs one table.** If your data is an AnnData object or a dict, and the model does not take the table out itself, say how to get it: `trusted_cv(..., features=lambda cells: cells.X)`.
- **Several rows with the same molecule belong together, as above, and need one outcome.** If two measurements disagree, settle on one or drop that molecule first, or `audit` stops
  with "labels vary within a group". Molecules that only resemble each other are not covered. If you split by scaffold, do that inside your function, and keep the molecule as `groups`.
- **Some of the library's own checks need a table of numbers**, such as the warning when one individual seems to have two IDs. They look inside arrays, DataFrames, sparse
  tables, dense tensors with two dimensions and AnnData objects in memory. They skip everything else, and the result says when your groups could not be compared.
- A script on the command line gets a CSV file, whatever its data came from.

## Scores other than AUC

Without signal, balanced accuracy and a ROC AUC that is averaged over the folds are 0.5 for two classes, unless some people have [many more rows than others and one outcome is rare](VALIDATION.md#people-with-very-different-numbers-of-rows). **One AUC for the predictions of all folds together is lower**, see `pooled` below. For plain accuracy, F1, average precision, R² and errors, the score without signal depends
on the data and the model. So pass a function as `chance`: a cross-validation that you trust. `audit` scores it on the same shuffled outcomes.
`trusted_cv` makes one from a scikit-learn model.

**One rule holds for every design: the baseline splits and scores as your analysis does, and lacks only the leak that you suspect.** Anything else that differs shows up as
inflation too.

```python
def leaky_precision(X, y):
    X = SelectKBest(k=20).fit_transform(X, y)  # leak: the selection sees the test rows
    return cross_val_score(LogisticRegression(), X, y, groups=patient, cv=StratifiedGroupKFold(5), scoring="average_precision").mean()


trusted = trusted_cv(model, scoring="average_precision", groups=patient)  # the same steps, all inside the folds
result = audit(leaky_precision, genes, rare, groups=patient, chance=trusted)
print(result.verdict, round(result.inflation, 2))  # inflated 0.45
```

- **Use the same model, score, number of folds, balancing of classes and way of averaging as your analysis.** With 10 folds against 5, sound pipelines were flagged in 192 and 198 of 200
  tables for average precision, and with 5 against 10 in 194 and 100 for R² ([all scores](VALIDATION.md#the-baseline-needs-the-same-folds)). `trusted_cv` has
  5 folds unless you pass `folds`, and averages the score over the folds. It keeps the classes balanced, as `StratifiedKFold` does, so `KFold` and `GroupKFold` need `balanced=False`.
- **Do not pass the pipeline you are checking.** A mistake that both share cancels out and stays unseen. For the same reason, put every step that uses the outcome
  inside `model`, and pass `groups` to `trusted_cv` too. `audit` refuses a `trusted_cv` without them when it has groups itself.
- **If your analysis pools its predictions**, scoring all rows at once, pass `pooled=True` to `trusted_cv`, with the `folds` of your analysis, and `balanced=False` for `KFold` and `GroupKFold`. **This holds for ROC AUC, R², F1 and average precision alike** ([how often it goes wrong without](VALIDATION.md#other-scores-for-all-folds-together)). Each fold's model leans away from the outcomes it is tested on, so
  a pooled AUC is below 0.5 without signal. Against 0.5, a small leak [was cleared in many tables](VALIDATION.md#one-auc-for-all-folds-together).
- **If some patients have many more rows than others**, scikit-learn's group folds hardly change between calls, and 11% to 16% of sound analyses were flagged ([how often](VALIDATION.md#few-or-uneven-individuals-with-the-ready-made-baseline)). Use `trusted_cv` as
  the analysis too, as in the [single-cell recipe](#single-cell-data). If it is also the `chance`, give one of the two another `seed`, or both get the same folds.
  If the outcome also [changes within a person](#an-outcome-that-changes-within-a-person), it was 15% to 18%.
- With these settings right, `trusted_cv` flagged 5.1% of 3,000 sound analyses in [our simulations](VALIDATION.md#the-ready-made-baseline).
- **A dummy model that ignores the features is the wrong baseline.** It gets sound pipelines flagged for F1 and average precision, and hides leaks in R² and,
  with unequal classes, in accuracy ([how often](VALIDATION.md#scores-other-than-auc)).
- Some scores, such as F1, need the outcome as 0 and 1. For text, pass `(y == "sick").astype(int)`.
- With two classes you can check your own baseline first: let it score `roc_auc`, and audit that with `chance=0.5`. With very different numbers of rows per person and a rare outcome that can end in `cannot tell`, because 0.5 is then not exact.
- **For accuracy with two classes, `scoring="balanced_accuracy"` with `chance=0.5` avoids all this**, with two conditions. No one may have many more rows than others if one outcome is rare. And every fold needs both classes, as with `StratifiedKFold` and `StratifiedGroupKFold`: a fold without a case scores close to 1 for a model that never predicts one. If you use `KFold` or `GroupKFold`, pass `chance=trusted_cv(..., scoring="balanced_accuracy", balanced=False)`. scikit-learn scores plain accuracy unless you pass `scoring`.

**Several scores of one analysis:** each needs its own audit, but not its own training. Keep the scores of each call, and use the same `seed`, so that every audit meets the same shuffles:

```python
known = {}


def several(X, y):  # all scores of one training, as a dict
    if y.tobytes() not in known:
        guess = cross_val_predict(model, X, y, groups=patient, cv=StratifiedGroupKFold(5), method="predict_proba")[:, 1]
        known[y.tobytes()] = {"auc": roc_auc_score(y, guess), "precision": average_precision_score(y, guess)}
    return known[y.tobytes()]


def pooled(score):  # both scores are for the predictions of all folds together
    return trusted_cv(model, scoring=score, groups=patient, pooled=True)


first = audit(lambda X, y: several(X, y)["auc"], genes, rare, groups=patient, chance=pooled("roc_auc"))
second = audit(lambda X, y: several(X, y)["precision"], genes, rare, groups=patient, chance=pooled("average_precision"))
print(len(known))  # 21
```

## Regression and models outside scikit-learn

For a scikit-learn model, use `chance=trusted_cv(Ridge(), scoring="neg_mean_absolute_error", groups=patient)`. For any other model, write the comparison yourself.
This example does so for a model in plain numpy. Every patient's age has nothing to do with the features, and the only difference between the two functions is
how they split the rows:

```python
age = rng.normal(50, 10, size=40)[patient]


def fit_and_predict(X, y, new_X):  # put your own model here
    weights = np.linalg.solve(X.T @ X + 10 * np.eye(X.shape[1]), X.T @ (y - y.mean()))
    return y.mean() + new_X @ weights


def score(X, y, fold):
    errors = [np.abs(fit_and_predict(X[fold != i], y[fold != i], X[fold == i]) - y[fold == i]).mean() for i in range(5)]
    return -np.mean(errors)  # negative, so that higher means better


def split_rows(X, y):  # leak: rows of one patient land in training and test
    return score(X, y, rng.permutation(160) % 5)


def whole_patients(X, y):  # the same model and score, but each patient stays in one fold
    number = np.unique(patient, return_inverse=True)[1]  # any IDs, as 0, 1, 2, ...
    return score(X, y, rng.permutation(number.max() + 1)[number] % 5)


result = audit(split_rows, voice, age, groups=patient, chance=whole_patients)
print(result.verdict, round(result.inflation, 1))  # inflated 5.8
```

`inflation` is in the units of the score: on shuffled ages, the leaky split looks 5.8 years better than the trusted one. Without `shuffle`, scikit-learn's `KFold`
takes the rows as they stand, so a table sorted by person can hide this leak until someone reorders it.

The same mistake with scikit-learn models, once for F1 and once for an error:

```python
def split_f1(X, y):  # leak: single rows are split
    return cross_val_score(LogisticRegression(), X, y, cv=new_split(StratifiedKFold), scoring="f1").mean()


def split_ridge(X, y):  # the same leak
    return cross_val_score(Ridge(), X, y, cv=new_split(KFold), scoring="neg_mean_absolute_error").mean()


trusted_f1 = trusted_cv(LogisticRegression(), scoring="f1", groups=patient)
trusted_ridge = trusted_cv(Ridge(), scoring="neg_mean_absolute_error", groups=patient)
print(audit(split_f1, voice, rare, groups=patient, chance=trusted_f1).verdict)  # inflated
print(audit(split_ridge, voice, age, groups=patient, chance=trusted_ridge).verdict)  # inflated
```

## Neural networks

Create and train a **new** network inside the function on every call, with early stopping and the choice of settings inside it too. A network trained beforehand
has already seen the outcomes, and the audit cannot check that. With 20 shuffles, expect 21 runs of your function, and 20 of the trusted one if you pass one. So
try a small network or part of the data first.

## Tuning with GridSearchCV

`best_score_` is the best of several scores, so it is too high even when nothing is there. Audit it like any other score:

```python
person_rows, half = rng.normal(size=(80, 20)), np.repeat([0, 1], 40)


def best_of_nine(X, y):
    search = GridSearchCV(SVC(), {"C": [0.1, 1, 10], "gamma": [0.001, 0.01, 0.1]}, scoring="roc_auc", cv=new_split(StratifiedKFold))
    return search.fit(X, y).best_score_


result = audit(best_of_nine, person_rows, half, check_groups=False, chance=0.5)
print(result.verdict, round(result.inflation, 2))  # inflated 0.05
```

The repair is to score the whole search on rows it has not seen: `cross_val_score(search, X, y, ...)`. That search is also what belongs in `trusted_cv`.

## More than two classes

There is no default for `chance` then. Balanced accuracy has 1 / classes, and an AUC of one class against the rest has 0.5. For other scores, use `trusted_cv`.

```python
stage = patient % 3


def predict_stage(X, y):  # leak: single rows are split
    return cross_val_score(LogisticRegression(), X, y, cv=new_split(StratifiedKFold), scoring="balanced_accuracy").mean()


print(audit(predict_stage, voice, stage, groups=patient, chance=1 / 3).verdict)  # inflated
```

## Several sites or batches

If one hospital has more cases and also another scanner, a model can recognise the hospital and not the disease. Nothing leaks from test to training data, so
a plain audit clears it:

```python
site = np.repeat(np.arange(4), 50)
case = (rng.random(200) < np.array([0.2, 0.4, 0.6, 0.8])[site]).astype(int)  # sites differ in how often they have cases
scan = rng.normal(size=(4, 30))[site] + rng.normal(size=(200, 30))  # and in their scanner. Nothing else is there to find


def diagnose(X, y):
    return cross_val_score(LogisticRegression(), X, y, cv=new_split(StratifiedKFold), scoring="roc_auc").mean()


print(audit(diagnose, scan, case, check_groups=False, chance=0.5))
```

```text
no inflation found: 0.505 on average over 20 shuffles, where chance is 0.500. Real labels: 0.655 (p = 0.048).
With 20 shuffles, the average inflation on this table is at most about +0.026 (one-sided 95% limit).
This trusts that every row is a different individual. Several rows of one individual would hide a leak.
This also trusts that the score is 0.500 without signal. Too high a number hides a leak.
For an AUC that scores the predictions of all folds together, as leaving out one individual at a time needs, 0.5 is too high. Then pass
trusted_cv(..., pooled=True, folds=N) as `chance`, with the folds of your analysis: N is the number of individuals if you leave out one at a time, and
KFold and GroupKFold need balanced=False.
Neighbouring rows look alike, as in a table sorted by site, or with several rows of one person. If one person has several rows, this result is
worthless: pass `groups`. Folds that take the rows in blocks, such as cv=5, can hide a leak too. If yours do, shuffle them and run the audit again. But
if the rows follow each other in time, pass `order` instead.
The real labels do score better. A feature that gives the outcome away does that too, and this audit cannot see it. So does a step that used the
outcome before the audit, such as choosing features or training the model beforehand.
So does a batch or site. If rows come from several, pass them as `strata`.
```

With `strata`, outcomes only move within a site. What is left of the score is what the site alone gives. As `chance`, pass a baseline that **splits the sites as your analysis does**,
so that the site helps both alike:

```python
trusted = trusted_cv(LogisticRegression(), scoring="roc_auc")  # splits single rows, as `diagnose` does. With several rows per person, add groups=person
result = audit(diagnose, scan, case, strata=site, check_groups=False, chance=trusted, seed=1)
print(result.verdict, round(result.null_scores.mean(), 2), round(result.real_score, 2), result.p_value > 0.05)  # no inflation found 0.63 0.6 True
```

So nothing leaks here, but shuffled outcomes score far above 0.5, and the real ones not clearly better. The model recognises the site. With `seed=0`, this very table is called `inflated`: that is the 1 in 20 that
chance allows, and why a small excess deserves a second `seed`.

- **Do not hold out whole sites in the baseline unless your analysis does.** The site then helps only your analysis, and sound ones are called `inflated` ([how often](VALIDATION.md#sites-several-series-and-changing-outcomes)).
- **With `chance=0.5`, the answer here is always `cannot tell`, unless every site has the same share of each outcome.** Even then only a leak is reported, and nothing is cleared: shuffling within sites can
  push sound scores below 0.5, which hides a leak.
- **Read `p_value` for signal beyond the site.** If it is large, there is no evidence of any.
- To know how well the model works in a new hospital, keep whole sites apart in your own cross-validation. The audit does not tell you that.
- With several rows per person, pass `groups=person` as well. A person cannot belong to two sites.

In 100 simulated tables with a batch effect and no true signal, the plain p-value was at most 0.05 in 44, and in 4 when shuffling within the batch
(`results/kill_test.json`).

## An outcome that changes within a person

`groups` needs one outcome per person. For before and after treatment, or blood pressure at each visit, pass the person as `strata`, with `check_groups=False`:

```python
treated = np.tile([0, 1], 80)  # two rows before and two after treatment for each patient


def leaky(X, y):
    X = SelectKBest(k=20).fit_transform(X, y)
    return cross_val_score(LogisticRegression(), X, y, cv=5, scoring="roc_auc").mean()


print(audit(leaky, genes, treated, strata=patient, check_groups=False, chance=0.5).verdict)  # inflated
```

A fixed `chance` can expose a leak here but never clears an analysis. To clear one, first make sure that **your analysis keeps each patient in one fold**, and pass a baseline that does so too:

```python
def whole(X, y):
    return trusted_cv(model, scoring="roc_auc", groups=patient, seed=1)(X, y)  # another seed than the baseline, so other folds


print(audit(whole, genes, treated, strata=patient, check_groups=False, chance=trusted_cv(model, scoring="roc_auc", groups=patient)).verdict)  # no inflation found
```

- **If your analysis splits the rows of one patient, change that first.** Its score can then fall below chance on shuffled outcomes, which can hide even a large leak from both kinds of `chance`.
- Overlap of patients shows only if they differ in how often they have the outcome. With a fixed `chance`, an excess is then `cannot tell`.
- **If some people have many more rows than others**, use `trusted_cv` as the analysis, as above. scikit-learn's `StratifiedGroupKFold` hardly changes its folds here, even with `shuffle=True`, and
  15% to 18% of sound analyses were called inflated ([how often](VALIDATION.md#few-or-uneven-individuals-with-the-ready-made-baseline)).
- Do not forget the `groups` of `trusted_cv` here. `strata` can also be sites, so `audit` cannot refuse a baseline without them.
- **This ignores the order of the visits.** For at least 10 rows per person, `order` with `groups` keeps it.

## Leaving out one person or site at a time

`LeaveOneGroupOut` has only one way to make its folds, so a sound analysis scores exactly like its baseline. Give `trusted_cv` as many folds as there are people. `audit` then knows
that equal scores are no accident, and can clear the analysis:

```python
from sklearn.model_selection import LeaveOneGroupOut


def one_out(X, y):
    return cross_val_score(LogisticRegression(), X, y, groups=patient, cv=LeaveOneGroupOut(), scoring="accuracy").mean()


def one_out_leaky(X, y):
    return one_out(SelectKBest(k=20).fit_transform(X, y), y)  # leak: the selection sees the person left out


trusted = trusted_cv(LogisticRegression(), scoring="accuracy", groups=patient, folds=40)  # 40 patients
print(audit(one_out, genes, rare, groups=patient, chance=trusted).verdict)  # no inflation found
print(audit(one_out_leaky, genes, rare, groups=patient, chance=trusted).verdict)  # inflated
```

Leaving out one site at a time works the same way, with `strata=site` and `groups=site` in `trusted_cv`. If the strata are people and each fold leaves out only one row or visit, equal
scores still give `cannot tell`: analysis and baseline would then share the leak.

**ROC AUC, R², F1 and average precision need different outcomes in every fold.** So when one person with one outcome is left out at a time, people score the predictions of all folds together. `trusted_cv` refuses to average these scores then. The RMSE and the median absolute error of all predictions together need `pooled=True` too, and nothing stops you if you forget it. Accuracy and the mean absolute error are the same both
ways if everybody has the same number of rows. Add `pooled=True`, keep `folds` at the number of people, and do not pass 0.5:

```python
def one_out_auc(X, y):
    guess = cross_val_predict(LogisticRegression(), X, y, groups=patient, cv=LeaveOneGroupOut(), method="predict_proba")[:, 1]
    return roc_auc_score(y, guess)


trusted = trusted_cv(LogisticRegression(), scoring="roc_auc", groups=patient, folds=40, pooled=True)
print(audit(one_out_auc, genes, rare, groups=patient, chance=trusted).verdict)  # no inflation found
```

## One training and one test set

If the rows for training and testing come in two files, join them into one table and split them again inside the function:

```python
training = np.arange(160) < 120  # in your data: the rows that came from the training file


def score_on_test_set(X, y):
    X = SelectKBest(k=20).fit_transform(X, y)  # leak: the selection sees the test rows
    fitted = LogisticRegression().fit(X[training], y[training])
    return roc_auc_score(y[~training], fitted.predict_proba(X[~training])[:, 1])


print(audit(score_on_test_set, genes, patient % 2, groups=patient, chance=0.5, n_null=100, min_inflation=0.02).verdict)  # inflated
```

- The split never changes, so it can sit slightly off chance on its own. That is why the example has 100 shuffles and [`min_inflation`](#folds-shuffles-and-min_inflation).
- For other scores, pass a function as `chance` that uses the same split and that you trust.
- With `groups`, the audit also shows whether patients in both files inflate the score.

## Time series

`order` takes the time or position of each row, as numbers, dates or text like 2024-01-31. Outcomes are rotated along it, so episodes stay whole and leaks between
neighbouring times show up.

```python
def drift(series):
    """Each step keeps 90% of the last."""
    for step in range(1, len(series)):
        series[step] += 0.9 * series[step - 1]
    return series


day = np.arange(400)
weather, demand = drift(rng.normal(size=(400, 5))), drift(rng.normal(size=400))  # they have nothing to do with each other
busy = (demand > np.median(demand)).astype(int)
nearest = KNeighborsClassifier(10)


def mixed_days(X, y):  # leak: the days before and after a test day are in the training data
    return cross_val_score(nearest, X, y, cv=new_split(KFold), scoring="roc_auc").mean()


def past_only(X, y):  # trains on earlier days, and leaves out the 30 days before each test period
    return cross_val_score(nearest, X, y, cv=TimeSeriesSplit(3, gap=30), scoring="roc_auc").mean()


print(audit(mixed_days, weather, busy, order=day, check_groups=False, chance=0.5).verdict)  # cannot tell
print(audit(mixed_days, weather, busy, order=day, check_groups=False, chance=past_only).verdict)  # inflated
```

- **With a fixed chance level, an excess gives `cannot tell`.** Rotated outcomes keep daily cycles and each individual's own rate, so real signal can cause it too. To tell them
  apart, pass a forecast you trust that trains on the past only, as `past_only` above. `trusted_cv` without groups mixes past and future, so `audit` refuses it here.
- **Leave the same gap before the test period in both.** A forecast of the next day scores better than one that skips 30 days, and against a baseline with that gap even a sound one is called `inflated`.
  The gap in your analysis must be as long as it takes until an outcome is known: 10 days if the outcome is "ill within 10 days". If yours is shorter, that is a leak, and a baseline with the same
  short gap hides it.
- **Cut both at the same kind of points.** If your cut points are drawn at random, draw those of the baseline in the same way.
- **If features and outcome both change slowly, sound forecasts are flagged even then too often**,
  [10.5% and 12.6% of the time in our simulations](VALIDATION.md#more-shuffles-and-fixed-splits) instead of about 5%, and [more often with more shuffles](VALIDATION.md#slow-series-and-more-shuffles).
- **It treats all rows as one series that behaves the same way throughout.** With several machines or people, pass `groups` too. Each then needs at least 10 rows, and its outcome may change.
- The end of a series is joined to its start, so each rotation can create one change of outcome that was never there. With one short series there are few different rotations, and
  very small p-values mean nothing. If the outcome changes slowly, or a single series has fewer than about 60 rows, [p is somewhat too small](VALIDATION.md#p-values-along-time).

**Several series**, such as machines that each have their own level: train the baseline on each one's past if your analysis does, and draw new cut points on every call in both. A baseline that
holds out whole series does not know a machine's level, so it calls sound forecasts `inflated`:

```python
rng = np.random.default_rng(0)
machine, hour = np.repeat(np.arange(12), 80), np.tile(np.arange(80), 12)
load = 2 * rng.normal(size=12)[machine] + rng.normal(size=960)
sensors = np.column_stack([np.eye(12)[machine], rng.normal(size=(960, 3))])  # which machine it is, and noise


def error_after(X, y, train, test):
    return np.abs(Ridge().fit(X[train], y[train]).predict(X[test]) - y[test]).mean()


def from_the_past(X, y):  # three new cut points on every call, with a gap of 10 hours before each test period
    return -np.mean([error_after(X, y, hour < cut - 10, (hour >= cut) & (hour < cut + 15)) for cut in rng.integers(30, 65, size=3)])


def my_forecast(X, y):  # put your own here, with cut points drawn the same way
    return from_the_past(X, y)


print(audit(my_forecast, sensors, load, groups=machine, order=hour, chance=from_the_past).verdict)  # no inflation found
print(audit(my_forecast, sensors, load, groups=machine, order=hour, chance=trusted_cv(Ridge(), scoring="neg_mean_absolute_error", groups=machine)).verdict)  # inflated
```

**Does a forecast use later outcomes?** `check_future`, which is experimental, looks at the predictions themselves, one per row, with `nan` where there is none:

```python
def predict_mixed(X, y):
    return cross_val_predict(nearest, X, y, cv=KFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]


def predict_from_past(X, y):
    predicted = np.full(len(y), np.nan)
    for train, test in TimeSeriesSplit(5).split(X):
        predicted[test] = nearest.fit(X[train], y[train]).predict_proba(X[test])[:, 1]
    return predicted


print(check_future(predict_mixed, weather, busy, order=day).uses_future)  # True
print(check_future(predict_from_past, weather, busy, order=day).uses_future)  # False
```

`True` is evidence that later outcomes were used. **`False` never clears a forecast.** For example, if an outcome covers the next ten days, the last training outcomes are not
known yet when the test period starts. `check_future` cannot see that leak. `audit` with `order` can. With several series, a leak through the average, spread or range of a whole
series can stay unseen as well. And it calls only your function: features that were scaled or built from later outcomes before that are not checked.
**`True` can be wrong with 10 series or fewer** if the forecast holds out whole series, above all with balanced class weights ([how often](VALIDATION.md#forecasts-that-use-later-outcomes)). The result says so.
**Fix the random numbers of the forecast**, as `random_state=0` does here. Then `check_future` can change only later outcomes and see whether earlier predictions move, which finds
far more ([how often](VALIDATION.md#forecasts-that-use-later-outcomes)). A forecast that gives other predictions on the same outcomes gets a weaker check, and the result says so.
The same happens if no prediction has two later rows in its series, as with two visits per patient. Times are compared between series, so measure all of them on the same clock. If a training period can hold only one class after a shuffle, return `nan` for the rows it would predict. Switch off any cache of earlier answers: it hides random numbers that are not fixed.

## Single-cell data

Cells of one donor resemble each other. If they are in both training and test, a model can recognise the donor and not the disease. So pass the donor
as `groups`. This example reads an [AnnData](https://anndata.readthedocs.io) file (`pip install anndata`). Change the file, `donor`, `disease` and
`sick` to the names in your data:

```python
import anndata
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from deadsalmon import audit, trusted_cv

cells = anndata.read_h5ad("my_cells.h5ad")
donor = cells.obs["donor"].astype(str).to_numpy()
sick = (cells.obs["disease"] == "sick").astype(int).to_numpy()
model = make_pipeline(TruncatedSVD(30), StandardScaler(), LogisticRegression(max_iter=1000))


def predict_disease(X, y):  # put your own analysis here
    return trusted_cv(model, scoring="roc_auc", groups=donor)(X, y)


print(audit(predict_disease, cells.X, sick, groups=donor, chance=0.5))
```

Here `trusted_cv` is the analysis itself. It keeps each donor in one fold and makes new folds for every shuffle, also when donors have very different numbers of
cells. scikit-learn's `StratifiedGroupKFold` places the large donors first, so its folds hardly change then.

- **Donors count, not cells.** Thousands of cells from six donors still say little about a seventh. With 5 donors or fewer, or two against four, the outcomes can be handed out in fewer
  than 20 ways. An excess then gives `cannot tell`. A clean result is still printed as such, and says very little. With fewer than 20 donors, folds that never
  change were flagged [up to 22% of the time](VALIDATION.md#few-or-uneven-individuals-with-the-ready-made-baseline).
- **Get the real donor IDs.** The library's guess kept no donor of our womb cells whole.
- Choosing genes by comparing sick and healthy cells uses the outcome, so it belongs inside the function.
- This checks predictions about the donor, such as sick or healthy. It does not check clusters or cell type labels.
- The function runs 21 times. Start with about 100 cells per donor.

## If you have no IDs

Without `groups`, `audit` can still find a leak such as feature selection before splitting, but it never clears a pipeline. It warns when many rows look like repeats of each other.
Weaker resemblance [goes unnoticed](VALIDATION.md#how-often-repeats-are-noticed) and can still inflate a score: in one of our simulations, by +0.21 AUC on average
without ever being noticed. `groups="inferred"` audits with guessed groups, and `find_groups(X)` returns the guess on its own.

- **A clear flag on guessed groups points to a leak.** Rows that only share a batch, or have similar categories, can also cause one. Counting only inflation of
  0.05 or more, none of 78 sound scripts written by AI agents was flagged. Of the leaky ones, all 45 that split single rows were, but only 12 of 21 that had tried
  to group samples ([table](VALIDATION.md#on-scripts-written-by-ai-agents)).
- **Rows from one tissue, cell type or batch look like repeats too.** If every row is a different individual, pass `check_groups=False`.
- **Two very different classes can be taken for two individuals.** The shuffled labels are then the real ones, and a flag becomes `cannot tell`.
- **Repeats are hard to spot** when individuals barely resemble themselves, or when strong factors are shared by all rows.
- **No flag proves nothing**, because the guess can be wrong. The verdict is then `cannot tell`.
- **Do not check a pipeline with the same guess that it was built on.** The audit is then blind to everything the guess missed. In our tests, up to +0.25 of
  inflation was left while the check showed about 0.

So the guess is a good way to find a leak and only a partial way to repair one. For that, get the real IDs. The guess needs at least 20 rows and 20 features, checks at most 5,000 rows,
and is less reliable below 60. [How well it works](VALIDATION.md#guessing-the-groups) on real data varies a lot: it kept 96-98% of individuals whole on blood chemistry and
none on womb cells. If you made groups of your own and they mix outcomes, `audit` refuses them. Only `groups="inferred"` splits such groups.

With IDs, you can also check directly whether one individual is in both training and test. The audit adds how much that inflates the score, and finds leaks that have nothing to
do with individuals. There are no shuffles for graphs or networks of related rows.

## Features that give the outcome away

The audit cannot see these: a drug that is only given after the diagnosis, a code written at discharge, or gaps where nobody measured the healthy. On shuffled outcomes such a column is worth
nothing. This lists the ten columns that separate the two outcomes best on their own, as an AUC over individuals. **Ask of each: would I have this value before the outcome is known?**

```python
import pandas as pd


def alone(X, y, person):
    """Two outcomes: how well each column alone ranks the individuals, as an AUC. y is a pandas column of True for the cases."""
    person = pd.Series(person).to_numpy()  # by position, whatever the row names are
    other = X.select_dtypes(exclude=["number", "bool"])  # text and dates: the 50 most common values of each, and all as numbers
    common = other.apply(lambda column: column.astype(object).where(column.isin(column.value_counts().index[:50])))
    numbers = other.apply(pd.to_numeric, errors="coerce").astype(float).where(other.notna()).add_suffix(" as a number")
    values = pd.get_dummies(pd.concat([X.select_dtypes(["number", "bool"]), common], axis=1), dtype=float)
    columns = pd.concat([values, numbers, X.isna().astype(float).add_suffix(" is missing")], axis=1)
    means = columns.groupby(person).mean()
    ranks = means.fillna(means.median()).rank()  # a gap counts as a middle value
    case = y.groupby(person).first().astype(bool)
    return (0.5 + (ranks[case].mean() - ranks[~case].mean()).abs() / len(ranks)).nlargest(10)


ill = pd.Series(np.arange(100) % 2 == 1)
ward = pd.DataFrame(np.random.default_rng(0).normal(size=(100, 50))).add_prefix("lab ")
ward["days in bed"] = 3.0 * ill + np.random.default_rng(1).normal(size=100)  # known only afterwards
print(alone(ward, ill, person=ward.index).round(2).head(3).to_string())
```

```text
days in bed    0.99
lab 49         0.67
lab 44         0.62
```

- **It never clears a table.** A good biomarker is at the top too, and a leak can be missing: a weak one, one that needs two columns together, one where high and low values both mean ill, text
  that differs in nearly every row, one that is mostly empty, or one among many real features that are just as strong. A column of text or dates can take several of the ten places. With 12 people and 2,000 columns, chance fills the list. [How often it works](VALIDATION.md#one-column-that-gives-the-outcome-away).
- **It needs a pandas column of True and False**, such as `table["disease"] == "yes"`. Drop rows without an outcome first: `== "yes"` counts them as healthy. The words themselves give only `nan`. With several outcomes, run it once for each. It also needs one outcome per person, and
  takes the first if there are several.
- For a number as outcome, end the function with `return ranks.corrwith(y.groupby(person).first().rank()).abs().nlargest(10)`, which gives rank correlations.
- With an AnnData object, pass `cells.to_df()` as `X`, and `(cells.obs["disease"] == "sick")` as `y`.
- **Dropping a column because of this list uses the outcome.** Drop it because you would not have it in time, and say so.

## Check a script from the command line

The script must run as `python analysis.py INPUT.csv OUTPUT.json` and write its score, such as `{"auc": 0.87}`. For example, this `analysis.py` ignores that patients
have several rows:

```python
import json
import sys

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate

table = pd.read_csv(sys.argv[1])
X, y = table.filter(regex="^gene"), table["outcome"]
folds = StratifiedKFold(5, shuffle=True)
found = cross_validate(LogisticRegression(max_iter=1000), X, y, cv=folds, scoring=["roc_auc", "average_precision"])
json.dump({"auc": found["test_roc_auc"].mean(), "average_precision": found["test_average_precision"].mean()}, open(sys.argv[2], "w"))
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

The outcome column is called `outcome` unless you pass `--outcome NAME`:

```sh
deadsalmon replay analysis.py data.csv --groups patient_id
```

Its folds are random, so your numbers will differ a little:

```text
INFLATED. AUC 0.952 on the outcomes as given, 0.974 on average when they are shuffled between `patient_id` (chance is 0.5).
Look first for a step that used the outcomes before the split, such as choosing features on all rows, and for rows of one individual in both training and test.
The real labels score about as well as shuffled ones. A leak does that when there is little signal, and so does a mix-up: Does the script
read the input file it is given?
If your folds follow from the outcomes in a fixed way, as those of cv=5 do for a classifier without shuffling, or with a fixed random_state, this can happen without a leak,
above all if the table is sorted by site, batch or person. Shuffle them and run the audit again.
```

**Another score** needs `--score KEY` and its level without signal: `--chance NUMBER`, or better `--baseline SCRIPT`, a second script that writes the same score from a
cross-validation you trust. This is `baseline.py`:

```python
import json
import sys

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score

table = pd.read_csv(sys.argv[1])
X, y = table.filter(regex="^gene"), table["outcome"]
scores = cross_val_score(LogisticRegression(max_iter=1000), X, y, groups=table["patient_id"], cv=StratifiedGroupKFold(5), scoring="average_precision")
json.dump({"average_precision": scores.mean()}, open(sys.argv[2], "w"))
```

```sh
deadsalmon replay analysis.py data.csv --groups patient_id --score average_precision --baseline baseline.py
```

**Many scripts:** `--json` prints everything a grader needs, with the settings, the version and fingerprints of the script and the data. A script that cannot be audited gives exit code 2:

```sh
for script in scripts/*.py; do
    deadsalmon replay "$script" data.csv --groups patient_id --json > "$script.json" || echo "$script could not be audited"
done
```

- [Every key of the JSON](API.md#the-json-output) is listed with its type.
- In the JSON, `inflated` is the verdict INFLATED. `above_chance` only says that the excess is clear, whatever its size or cause.
- To see all results in one table: `pandas.DataFrame([json.loads(path.read_text()) | {"script": path.stem} for path in Path("scripts").glob("*.json")])[["script", "verdict", "real_score", "inflation"]]`,
  where a script that could not be audited left an empty file, so delete those first.
- A script is called INFLATED when its excess is clear **and** at least `--min-inflation`. That is 0.05 by default for the score `auc`, and 0 with any other `--score`, even an AUC under another name, because it can have any unit. If the folds of
  such a script never change, set a margin yourself, such as 5% of the error. In Python, `min_inflation` is 0 by default.
- `--strict` gives exit code 1 for a script that is inflated, and also when the audit cannot tell. `--fail-if-inflated` does so only for an inflated one. Without either, 0 means audited, whatever the verdict.
- `--checkpoint FILE` keeps the finished scores, so that the same command goes on after a stop. It refuses the file once the script or the data has changed.
- **An error, where lower is better**, needs `--score rmse --lower-is-better`. The result shows its negative, so that higher is better.
- The script runs in a new folder. If it imports or reads files that lie beside it, name each with `--with FILE`. A table with the same outcomes is refused there, if the column has the same name: a script that opens it by name would read the real outcomes on every run,
  and look inflated whatever it does. It has to open `sys.argv[1]`.
- `--infer-groups` guesses the IDs. `--no-repeats` says that every row is a different individual. Without `--groups` or that, a script is never cleared.
  With `--groups`, `--no-repeats` says that every ID is a different individual, which turns off the warning about IDs that look alike.
- `--hide patient_id` keeps a column from the script. It hides it from the baseline script too, so do not hide a column that the baseline needs.
- `--strata COLUMN` and `--order COLUMN` work as in Python. **Without `--baseline`, `--order` never says INFLATED, and `--strata` only does when every stratum has the same
  share of each outcome.** `--strata` never clears a script without it either. An excess gives "Cannot tell" and exit code 0. The size is still shown.
- **For R, or a script that reads a fixed file name**, write a small Python script around it that reads `sys.argv[1]` and writes `sys.argv[2]`. For `analysis.R`, that is
  `import subprocess, sys` and `subprocess.run(["Rscript", "analysis.R", *sys.argv[1:]], check=True)`, called with `--with analysis.R`.
- From Python, use [`deadsalmon.agents.replay_audit`](API.md#replay_audit).

Scripts run without network access and can only write to their own folder, but **they can still read your files**, and [the security of this has not been reviewed](../SECURITY.md). It
uses `sandbox-exec` on macOS and [bubblewrap](https://github.com/containers/bubblewrap) on Linux. Without either, nothing runs unless you pass `--no-sandbox`, which is
meant for a container that has no network. If bubblewrap is installed but "the sandbox cannot start here", the system may forbid it to ordinary users, as Ubuntu 24.04 does. Then use a container too:

    docker run --rm --network none -v "$PWD":/work -w /work YOUR_IMAGE deadsalmon replay analysis.py data.csv --no-sandbox

`.github/workflows/tests.yml` tests both on every push to `main`: `sandbox-exec` on macOS and bubblewrap on Ubuntu. The tests only try a few direct ways to write outside the folder or reach the network.

## Folds, shuffles and min_inflation

- **Let the folds change between calls if you can.** One fixed split can sit slightly off 0.5, and more shuffles then flag it
  [more often, not less](VALIDATION.md#more-shuffles-and-fixed-splits). New numbers for the patients give new folds only when patients have similar numbers of rows. If the split has to stay fixed, use `min_inflation=0.02` with 100 shuffles or more.
- **Before scikit-learn 1.8**, which needs Python 3.11, `StratifiedGroupKFold(shuffle=True)` did not keep the outcomes balanced, so a fold can end up with one class and no AUC. Renumber the
  groups instead, as `whole_patients` does in [regression](#regression-and-models-outside-scikit-learn), or use `trusted_cv`.
- **Do not make folds from the same number as the `seed` of `audit`.** The first shuffle can then line up with them.
- **Leave-one-out folds cannot change.** Pass a `trusted_cv` with as many folds as there are people or sites: see [above](#leaving-out-one-person-or-site-at-a-time).
- **20 shuffles find large leaks.** More (`n_null`) narrow down what a clean result can still hide. `p_value` cannot be smaller than 1 / (1 + `n_null`), so 20 shuffles give
  0.048 at best.
- **`alpha`** is how often a sound pipeline may be flagged, 0.05 by default. If you audit 20 sound pipelines, expect one flag.
- **Several models:** if you report the best of them, choose it inside your function, and audit that once. The audit then also counts the choice. If you audit *m* of them one by one and correct for that,
  use `alpha=0.05 / m` for the verdicts, and for `p_value` at least 20 *m* - 1 shuffles, such as 99 for five. A stricter `alpha` misses more small leaks, and more shuffles make up for it.
- **Pooling the predictions of all folds** puts an AUC below 0.5 without signal, which can hide a leak. `audit` says `cannot tell` only when that is clear. Average the score over the folds, or pass
  `trusted_cv(..., pooled=True, folds=N)` as `chance`: see [scores other than AUC](#scores-other-than-auc).
- **A small excess that surprises you:** run the audit once more with `n_null=100` and another `seed`, let that run decide, and report both. Do not go on until you like the answer.
  **Not for a series that changes slowly:** in slow series of 800 rows most false alarms survived such a second run, and 100 shuffles from the start [raised them](VALIDATION.md#slow-series-and-more-shuffles) from about 1 in 10 to 1 in 4. A longer series helps somewhat.

## Running faster

Set one thread per process before Python starts. Small models can be slower with many threads, and parallel runs compete for them:

    OMP_NUM_THREADS=1 python my_audit.py

`mapper` runs the shuffles. With processes, everything must be defined at the top level of a file:

```python
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

from deadsalmon import audit


def analysis(X, y):
    # new folds for each shuffle, and the same ones in any process and every time you run this
    folds = StratifiedKFold(5, shuffle=True, random_state=zlib.crc32(y.tobytes()))
    return cross_val_score(LogisticRegression(), X, y, cv=folds, scoring="roc_auc").mean()


if __name__ == "__main__":
    X, y = np.random.default_rng(0).normal(size=(200, 10)), np.repeat([0, 1], 100)
    with ProcessPoolExecutor(2) as pool:
        print(audit(analysis, X, y, check_groups=False, chance=0.5, mapper=pool.map).null_scores.shape)  # (20,)
```

Do not share one random generator between processes, and do not rely on numpy's own: on Linux, processes can start as copies of each other and then make the same folds. The `seed` of `audit` picks the shuffles, not your folds. Folds that follow from the outcomes, as above, are new for each shuffle and repeatable. `trusted_cv` makes its folds like that. If your outcome is text, turn it into numbers first, as in `(y == "case").astype(int)`.

**On a cluster, `mapper` can be any function that runs the shuffles and returns the scores.** It gets a scoring function and the list of shuffles, and has to wait for the results, because futures are refused. With joblib:

```python
from joblib import Parallel, delayed


def with_joblib(score, shuffles):
    return Parallel(2)(delayed(score)(shuffle) for shuffle in shuffles)


careful = trusted_cv(model, scoring="roc_auc", groups=patient)  # put your own analysis here
print(audit(careful, genes, rare, groups=patient, chance=0.5, n_null=4, mapper=with_joblib).null_scores.shape)  # (4,)
```

With dask, the function returns `client.gather(client.map(score, shuffles))`.

**For separate jobs, such as a job array,** let every job make the shuffles of the audit itself: with one generator, `shuffle_labels` gives the same ones in the same order. Each job scores its own, and at the end `mapper` hands the finished scores over:

```python
from deadsalmon import shuffle_labels

rng = np.random.default_rng(0)  # the `seed` of the audit
shuffles = [shuffle_labels(rare, rng, groups=patient) for _ in range(4)]
finished = [careful(genes, shuffled) for shuffled in shuffles]  # in real use, job number i scores shuffles[i] and saves the result
result = audit(careful, genes, rare, groups=patient, chance=0.5, n_null=4, seed=0, mapper=lambda score, tasks: finished)
```

Only the score on the real outcomes is then worked out in this call. A baseline would be handed over in the same way, but `mapper` is called for it too, so this short form needs a number as `chance`.

**If an audit takes hours**, pass `checkpoint="my_audit.jsonl"`. Every finished score goes into that file at once, also from several processes. If the audit stops, the same call goes on where it ended. Use a new file after
any change to your function or your baseline: a file from other data, groups or another seed is refused, but a change in the code goes unnoticed. If `X` holds something that cannot be compared, a warning says so. If `X` is row numbers, file names or a dataset that loads its files later, use a new file after any change in those files. The baseline is tried once before
the long part, so a mistake in it shows early. A failure on shuffled outcomes says on which shuffle it happened. To see how far a slow audit is:

```python
def with_progress(function, shuffles):
    for done, task in enumerate(shuffles, 1):
        yield function(task)
        print(f"{done} of {len(shuffles)} shuffles", flush=True)


careful = trusted_cv(model, scoring="roc_auc", groups=patient)  # put your own analysis here
result = audit(careful, genes, rare, groups=patient, chance=0.5, n_null=3, mapper=with_progress)
```

```text
1 of 3 shuffles
2 of 3 shuffles
3 of 3 shuffles
```

With a function as `chance`, the baseline is counted on its own, so an audit takes 41 runs in all instead of 21. Three shuffles are only for this example. The repeat check at the start takes about 10 seconds and 3 GB of memory for 5,000
rows and 2,000 columns, and about 1.5 minutes and 6.5 GB for 20,000 columns. `check_groups=False` skips it, and then only looks for exact copies, which is quick. With `groups`, only the averages of the groups are compared and exact copies looked for, which is faster too, above all with few groups.

Each running shuffle needs its own copy of `X`. With processes it is also sent to each of them, which threads avoid. If memory is short, use fewer workers.

**With threads, make the model inside your function, or `clone` it there.** Threads that fit one shared object overwrite each
other's fit in the middle of a run. That can make a leak look smaller, or stop the audit with an error. `cross_val_score` and `trusted_cv` clone the model themselves. A function that calls `fit` must do it on its own:

```python
from concurrent.futures import ThreadPoolExecutor

from sklearn.base import clone
from sklearn.metrics import roc_auc_score

people, half = np.random.default_rng(0).normal(size=(200, 10)), np.repeat([0, 1], 100)
shared = LogisticRegression()


def by_hand(X, y):
    train = np.random.default_rng().permutation(len(y)) < len(y) * 0.7
    own = clone(shared).fit(X[train], y[train])  # not shared.fit(...)
    return roc_auc_score(y[~train], own.decision_function(X[~train]))


with ThreadPoolExecutor(2) as pool:
    result = audit(by_hand, people, half, check_groups=False, chance=0.5, mapper=pool.map)
```

The same holds for anything else that your function changes outside itself, such as a list, a file or a random generator.

## In automated tests

```python
from deadsalmon.testing import assert_not_inflated

fixed = trusted_cv(model, scoring="roc_auc", groups=patient)  # put your own analysis here, with fixed random numbers
assert_not_inflated(audit(fixed, genes, rare, groups=patient, chance=0.5, n_null=40, alpha=0.01))
```

- It fails when the verdict is `inflated`, and also for `cannot tell`, because then nothing was checked. `allow_cannot_tell=True` lets that pass. The error shows the whole result.
- `slightly above chance` passes. You chose that margin as `min_inflation`.
- **With `n_null=40, alpha=0.01`, a sound analysis fails in about 1 of 50 cases** ([measured](VALIDATION.md#in-automated-tests)), or 1 of 25 with 10 people and one fixed split. With the defaults it is about 1 of 10: about 5% are called
  inflated by chance, and about 5% score below chance by luck and get `cannot tell`. A forecast of a slow series fails more often. The price is that a leak which the defaults would find in less than half of all cases is found a little less often.
- **Fix the random numbers**, so that the answer stays the same as long as the data and the analysis do.
- **If it fails, look for a leak first.** Then run it once more with `n_null=100`, the default `alpha` and the same seed, and let that decide. Do not go on after that, and do not try other seeds until it passes. If your folds
  never change, add `min_inflation=0.02`. For a slow series, do not add shuffles.
- **Do not put a `checkpoint` into a test.** After a change to the analysis, the old scores would still be used, and a new leak would pass.
- `assert audit(...)` is an error, because a result is neither true nor false.

## How it works

1. **Shuffle.** The outcomes are handed out again at random: between rows, between whole groups, within strata, or rotated along `order`. The features stay as they are.
2. **Rerun.** Your function scores each of the `n_null` shuffled versions. If `chance` is a function, it scores the same ones.
3. **Compare.** For each shuffle, *d* is your score minus chance. Their mean is the `inflation`, and *s* their standard deviation. The excess is clear if
   mean(*d*) − *t* · *s* / √`n_null` is above 0, where *t* is the 1 − `alpha` quantile of Student's *t* with `n_null` − 1 degrees of freedom. A sound function passes that by chance in about
   `alpha` of audits.

`p_value` is separate. It is the share of shuffles, counting the real outcomes as one, that score at least as well as the real outcomes. It asks whether there is signal beyond the inflation.

| What was found | Verdict |
|---|---|
| Nobody gave `chance` | `cannot tell` |
| A clear excess of at least `min_inflation` | `inflated` |
| The same, but real signal, too few arrangements, a function that ignores `y`, or people with very different numbers of rows could cause it | `cannot tell` |
| A clear excess below `min_inflation`, unless you passed `strata` and a number as `chance`, the score never changes, or repeats may be hidden: no `groups`, guessed or look-alike ones, or exact copies | `slightly above chance` |
| `strata` with a number as `chance`, and no excess of at least `min_inflation` | `cannot tell` |
| No clear excess, but something could hide a leak: no `groups`, guessed or look-alike ones, exact copies of a row (in another group, if you passed `groups`), scores below chance even at their upper bound, the same scores as the baseline, a score that never changes, or one that is nearly always above chance although the average is unclear | `cannot tell` |
| No clear excess, and none of these | `no inflation found` |

## Common messages

| Message | What it means, and what to do |
|---|---|
| "Nothing says which rows come from the same individual" | You passed no `groups`. If every row is a different individual, pass `check_groups=False`. If not, pass the IDs. |
| "of rows look like repeats of another row" | They may come from one person, batch, tissue or cell type. Find out which, then do the same. |
| "of your `groups` look like another one" | One individual may have two IDs, which hides a leak. Compare the pair that the warning names. Squares and products of a few standardised columns can look like this too. If all are different, pass `check_groups=False` as well as `groups`. [What it notices](VALIDATION.md#one-individual-with-two-ids). |
| "If your folds follow from the outcomes in a fixed way" | If you use scikit-learn's `cv=5` for a classifier, or a fixed `random_state`, a sound analysis can be flagged, above all with [fewer than 20 individuals](VALIDATION.md#few-individuals) or in a [sorted table](VALIDATION.md#sorted-tables). Let the folds change and audit again. If they already do, ignore this. |
| "Look first for" | The usual leaks. Move every step that uses the outcome inside the folds, and keep each individual in one fold. |
| "The groups are a guess" | You passed `groups="inferred"`. A batch, tissue or cell type can look like one individual, and then a sound analysis can be flagged. Pass the real IDs. |
| "0.5 is too high" | Only for one AUC of the predictions of all folds together. Then pass `trusted_cv(..., pooled=True, folds=N)` as `chance`, with the folds of your analysis: `N` is the number of people if you leave out one at a time. If you average the AUC over the folds, ignore this. |
| "rows are exact copies of" | A copy in training and its twin in test is a leak that the audit cannot see, unless both have the same ID. The rows are equal in every column except your `groups` or `strata`, row numbers, and text that no two individuals share, such as an e-mail address. Numbers are compared to about seven digits, because one entry can be stored less precisely. Leave those columns out and round when you look for them. Failed samples or blanks that were filled in column by column, such as with the median, are equal too: drop them. Columns of lists, arrays or dicts are not compared. Drop the copies, or give each pair one value in `groups`. If they really are different individuals, pass `check_groups=False` together with `groups`. With one row per individual, that is `groups=np.arange(len(y))`. If your `strata` are the individuals, `chance=trusted_cv(..., groups=strata)` says so, and copies then get one value in `strata`. |
| "could not be looked for" | Exact copies of a row need a table of numbers or a DataFrame in memory, of up to 5,000 rows or 10 million cells. For images, lists of texts and larger tables, drop duplicates first, such as with `table.drop_duplicates()`. |
| "In this table that can be chance, or failed samples" | In this table, different individuals could agree by chance, as with yes/no answers, or it is mostly zeros, such as word counts or fingerprints. Or the rows differ only in a time or whole number that no two individuals share, which can be a time of entry or an ID. So nothing was decided. Look at those rows. If one individual was entered twice, drop the copy or give both one value in `groups`. |
| "Exact copies were not looked for" | `check_groups=False` together with `groups` turns off both that search and the comparison of groups. Leave it out, or drop duplicates first. |
| "names the same rows as" | Two pandas or AnnData inputs have the same row names in another order, and rows are matched by their place. First find out which case is yours. If one table was numbered anew after you sorted or picked its rows, as by `reset_index` or by putting scaled values into a new table, the order is right: pass the other input with `.to_numpy()`. Otherwise outcomes would belong to other rows: put one in the order of the other, for example with `y.loc[X.index]`. If `X` has no such names, such as after a scaler, only you can know whether `y` or `groups` is in the order of `X`: change the other one. If names repeat, such as one name for all visits of a person, do not sort: that can mix up the visits, and then nothing looks wrong any more. Take all inputs from one table instead. |
| "very different numbers of rows" | An AUC over rows counts people with many rows more often. If one outcome is rare, a score that only follows how many rows each one has can lie above 0.5 on shuffled outcomes, without a leak. Pass `chance=trusted_cv(model, scoring="roc_auc", groups=person, folds=5)`, with the same model and number of folds as yours: it meets the same shuffled outcomes. If your analysis is a `trusted_cv` too, give this one `seed=1`. For balanced accuracy, use that as `scoring`. If your folds do not balance the classes, as those of `GroupKFold`, add `balanced=False`. If that stops because a fold has only one class, use folds that balance them in both, such as those of `StratifiedGroupKFold`. If your score counts each person once, numbers of rows cannot be the cause: pass one row per person to `audit`, or that baseline ([how often](VALIDATION.md#people-with-very-different-numbers-of-rows)). |
| "so 0.5 was assumed" | You did not pass `chance`. For ROC AUC, or balanced accuracy with two classes, pass `chance=0.5`. For others, see [scores other than AUC](#scores-other-than-auc). |
| "trusted_cv has groups in which several rows share one outcome" | You passed `groups` to `trusted_cv`, but told `audit` with `check_groups=False` that all rows are different individuals. Pass the same `groups` to both. |
| "The baseline has" ... "folds" | Your analysis needs the same number of folds, balanced in the same way: `KFold` and `GroupKFold` do not balance the classes. The same goes for `pooled=True`, which is for a score of all predictions together. If all of it matches, ignore this. |
| "A clean result says very little then" | Too few individuals. More shuffles do not help. More individuals do. |
| "If features and outcome change slowly" | See [time series](#time-series). |
| "the baseline splits single rows" | You passed `groups` to `audit` but not to `trusted_cv`. Pass the same ones to both. |
| "trusted_cv deals single rows into random folds" | It mixes past and future. Pass a forecast that trains on the past, as in [time series](#time-series). |
| "A baseline with other folds or another way of averaging can cause this too" | Compare the number of folds, their balancing, and pooling or averaging. For a forecast, compare the gap, the cut points and the training series. See [scores other than AUC](#scores-other-than-auc). |
| "If your folds never change, as with cv=5" | Shuffle the folds and audit again, best with new ones on every call. This matters most in a [sorted table](VALIDATION.md#sorted-tables). |
| "Neighbouring rows look alike" | Either one person has several rows, or the table is sorted, by site for example. **First look for several rows per person.** If there are, pass `groups`: shuffled folds do not help then. If every row, or every group, is another person, make sure that your folds are shuffled. If they are, ignore this. If the rows follow each other in time, pass `order` instead. |
| "The commonest outcome makes up" | If your score is accuracy, 0.5 is the wrong level: always giving the commonest answer already scores more. Use balanced accuracy, or pass `trusted_cv`. |
| "Is `chance` right?" | Before you look for a leak, check that number. 0.5 is wrong for accuracy with unequal classes, and for balanced accuracy if some folds lack a class. The share of cases is not right for average precision. See [scores other than AUC](#scores-other-than-auc). |
| "Shuffling within strata can push sound scores below chance" | You passed `strata` and a number as `chance`. Pass a baseline that splits as your analysis does: see [several sites](#several-sites-or-batches). |
| "This trusts that every row is a different individual" | Not an error. You said so with `check_groups=False`. If one person has several rows, pass `groups`. |
| "For a few visits per person" | A series needs at least 10 rows. See [an outcome that changes within a person](#an-outcome-that-changes-within-a-person). |
| "chance must be a number or a function" | You passed a model. Pass `trusted_cv(model, scoring=...)`. |
| "The null scores lie about" ... "below chance" | A leak of that size could hide. In 1 of 20 sound analyses this is luck, and more shuffles (`n_null=100`) show it, except with very few individuals: the answer then says what helps. If it stays, see "The null scores are clearly below chance". |
| "return them as negative numbers in both", "which is negative, but the pipeline returned" | Your scores are above 0 and those of the baseline below. scikit-learn makes errors negative, so do the same. |
| "could not be compared" | You have fewer than 20 or more than 5,000 individuals, fewer than 20 usable columns, a time series, or data that is not a table of numbers in memory, such as images. Check by hand that nobody has two IDs. |
| "The baseline averages its score over the folds" | If your analysis does too, as `cross_val_score(...).mean()` does, only the folds have to match: `KFold` and `GroupKFold` need `balanced=False`, or weak leaks can stay hidden. If it scores the predictions of all folds together, as after `cross_val_predict`, pass `pooled=True` to `trusted_cv`, with the number of folds of your analysis, and `balanced=False` for `KFold` and `GroupKFold`. |
| "which is far below any score of your analysis" | R² averaged over folds of a few rows can be -200, while R² of all predictions together is near 0. That is no leak. Pass `pooled=True` to `trusted_cv`. |
| "the outcomes are all the same, and the average of" ... "says little" | Such a fold has no useful R², F1 or average precision, as when one person is left out at a time. Score the predictions of all folds together, and pass `pooled=True` to `trusted_cv`: see [that recipe](#leaving-out-one-person-or-site-at-a-time). |
| "X holds something that cannot be copied", "a file that is open for writing" | See [data as you have it](#data-as-you-have-it). |
| "a leak that both share stays hidden" | Not an error. Make sure that the baseline has every step inside its folds. |
| "chance has no default unless the outcome has exactly two values" | See [more than two classes](#more-than-two-classes) or [regression](#regression-and-models-outside-scikit-learn). |
| "The real labels score about as well as shuffled ones" | Either the score is mostly leak, or the function does not use the `y` it gets. Look for a global variable or a file with the real outcomes. |
| "Most scores are exactly 0" | For F1, precision and recall: the outcome is rare, and the model nearly always predicts the commoner one, so a leak can stay hidden. Audit `average_precision` or `roc_auc` instead. For errors as negative numbers, 0 is perfect: on shuffled outcomes that is a leak. |
| "The score did not change when the labels were shuffled" | The function ignores its `y`, or its model always gives the same answer, such as the commoner class. Try a score that uses probabilities, such as AUC. |
| "The shuffled labels can still carry some of the real ones" | With `order` or unequal strata, real signal can cause the excess too. Pass a trusted cross-validation as `chance`. |
| "ways to hand out these outcomes", "only more individuals help" | Too few individuals, or strata that are too small. More shuffles do not help. More individuals do. |
| "The null scores are clearly below chance" | Return errors as negative numbers. For an AUC, average over the folds, or pass `trusted_cv(..., pooled=True, folds=N)` as `chance`. If you did, check that the number of folds and their balancing match. For other scores, pass a function as `chance`. With `strata`, check that your analysis splits like the baseline: shuffle the folds if the table is sorted by site, and keep each person in one fold. |
| "The pipeline gave exactly the same scores as the baseline" | They are the same code with the same folds. If you trust both, let the folds change. If both come from `trusted_cv`, give one of them another `seed`. If you leave out one person at a time, see [that recipe](#leaving-out-one-person-or-site-at-a-time). If you leave out one site at a time with the sites as `strata`, pass the individuals as `groups`. |
| "but the scores vary too much for a" | A few extreme scores blur the average, as R² can on small folds. Use fewer folds, an error instead of R², or more shuffles. |
| `pos_label=1 is not a valid label`, from scikit-learn | F1, precision, recall and average precision need the outcome as 0 and 1. Pass `(y == "yes").astype(int)`, with your own word. |
| "gave a non-finite score on" | On the real outcomes: often `roc_auc` with [three or more classes](#more-than-two-classes), missing values or text in `X`, a fold with one class, as when [one person is left out at a time](#leaving-out-one-person-or-site-at-a-time), or text where the score needs 0 and 1. On shuffles: a fold had only one class. See [folds](#folds-shuffles-and-min_inflation), or use fewer folds. |
| "labels vary within a group" | The outcome changes within a person. See [the recipe](#an-outcome-that-changes-within-a-person). If it should not, check the IDs. |
| "a group belongs to more than one stratum" | One person has rows from two sites. Give each person one site, or drop those rows. If everyone is in several, leave out `strata`. |
| "of rows are in" ... "where every label is the same" | Those rows cannot be shuffled within their site or series, so they still carry real signal. |
| "pipeline must be a function of (X, y)" | You passed a model or a score. Wrap it: `lambda X, y: cross_val_score(model, X, y, scoring="roc_auc").mean()`. |
| "must return one number" | Often a missing `.mean()`, a missing `return`, or a dict of scores. |
| "If the columns of X are the samples, transpose it first" | `X` and `y` have different numbers of rows. |
| "the average inflation on this table is at most about" | Not an error. The true average on this table lies below that number in about 95% of all audits. Among clean results alone it can be less: a leak just too small to be flagged is cleared most often when the scores happen to come out low. It says nothing about other tables. If the number is too large for you, use more shuffles. |
| "gives the outcome away does that too" | Not an error. Ask of each feature whether you would have it before you know the outcome. [A short list to start with](#features-that-give-the-outcome-away). |
| "So does a batch or site" | Not an error. See [several sites](#several-sites-or-batches). |
| `'numpy.ndarray' object has no attribute 'loc'` or `'iloc'` | Your function gets `y` as a numpy array, not a pandas column. Use `y[rows]`, or make it a column again: `pd.Series(y, index=X.index)`. |
| `Can't pickle` or `AttributeError` with a process pool | The function is not at the top level of a file. See [running faster](#running-faster). |
| "The script runs in an empty folder" | Command line: it must read `sys.argv[1]` and write `sys.argv[2]`, not a fixed file name. Name other files that it needs with `--with`. |
| "script wrote no usable" | Command line: its JSON lacks the key, or the value is not a number. For anything but `auc`, pass `--score`. |
| "The script ran on the outcomes as given, but not on shuffled ones" | Command line: most often a fold with one class. See [folds](#folds-shuffles-and-min_inflation). |
| "the baseline: " before an error | Command line: the error is in the script you passed as `--baseline`. |
| "no sandbox found" | Command line: install bubblewrap, or use a container without a network and `--no-sandbox`. |
| "the sandbox cannot start here" | Command line: this shell is probably inside a sandbox already. If that one is enough, pass `--no-sandbox`. |

## Can your check fail?

A clean result is only worth something if the same check would have caught a leak. So break your pipeline on purpose and audit that:

```python
def broken(X, y):  # the same analysis, but with single rows split
    return cross_val_score(LogisticRegression(), X, y, cv=new_split(StratifiedKFold), scoring="roc_auc").mean()


print(audit(broken, voice, patient % 2, groups=patient, chance=0.5).verdict)  # inflated
```

- **If the broken version is not flagged, your check cannot see repeats in this table.** Either the IDs are wrong, or rows of one person are no more alike than others.
- **If it is flagged, you know only that the check sees the repeats you declared.** A person with two IDs can still go unnoticed. `audit` only warns when many groups are clearly alike.

## For your paper

`methods()` writes the sentences. Put the name of your score and your individuals in place of the general words:

```python
def sound(X, y):
    return trusted_cv(LogisticRegression(), scoring="roc_auc", groups=patient)(X, y)


print(audit(sound, voice, patient % 2, groups=patient, chance=0.5, n_null=100).methods())
```

```text
To check for leakage, the whole analysis was rerun 100 times with outcomes shuffled between 40 groups of rows (deadsalmon 0.5.2, seed 0). The mean
score on these outcomes was 0.500, where 0.500 was expected without signal, a fixed value (one-sided 95% confidence bounds 0.481 and 0.518). The score
on the real outcomes was 0.491 (permutation p = 0.53). Verdict: no inflation found. This check holds for this table. It does not cover a feature that
gives the outcome away, or a step that used the outcome before the audit.
```

- Report what was inside the function, what counts as one individual, the number of shuffles, the average score on shuffled outcomes with its bounds, the chance level and where it comes from, and the version.
- **Report every audit you ran**, also the ones that did not say what you hoped, and why you ran each. If you audited, found a leak and repaired it, say so, and report the repaired score, not the first one minus the inflation.
- "No inflation found" is not proof that a model works. It says nothing about new hospitals, about outcomes hidden in a feature, or about the meaning of the result.
- `result.plot()` draws the shuffled scores beside the real one (needs matplotlib), and `result.to_dict()` gives everything for a supplementary file.

[REFORMS](https://arxiv.org/abs/2308.07832), a checklist for science that uses machine learning, asks in items 6a and 6b whether pre-processing and modelling use only the training data, and how
dependencies between training and test data, such as several samples from one patient, are handled. An audit gives evidence for both, for steps that use the outcome. Steps that never use it, such as scaling or PCA on all rows, are not tested.
Nor is item 6c, whether each feature is legitimate for the task.
