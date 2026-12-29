# Tutorial: a real analysis, from suspicion to repair

[Back to the library](../README.md) · [Guide](GUIDE.md)

The data are the first 100 of 442 diabetes patients in a table that comes with scikit-learn. It has ten measurements for each patient, and how far the disease had
progressed one year later. Can the measurements predict who gets worse than most?

You need `deadsalmon` and `scikit-learn` ([how to install them](../README.md#install)). No data is downloaded, and all steps together take a few seconds.

## 1. A good result

Ten measurements may be too few, so we add their squares and products, choose the ten best of the 65 columns, and fit a logistic regression:

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from deadsalmon import audit

measured, progression = load_diabetes(return_X_y=True)
X = PolynomialFeatures(2, include_bias=False).fit_transform(StandardScaler().fit_transform(measured[:100]))
y = (progression[:100] > np.median(progression[:100])).astype(int)
print(X.shape)

best = SelectKBest(k=10).fit_transform(X, y)
model = make_pipeline(StandardScaler(), LogisticRegression())
print(f"AUC {cross_val_score(model, best, y, cv=5, scoring='roc_auc').mean():.2f}")
```

```text
(100, 65)
AUC 0.79
```

The model was tested on patients it had not seen. So this looks fine.

## 2. Audit it

Put everything that used `y` into one function. That includes choosing the columns, which is easy to forget because it happened before the cross-validation.
`check_groups=False` says that every row is a different patient, and `chance=0.5` is right for an AUC:

```python
def analysis(X, y):
    best = SelectKBest(k=10).fit_transform(X, y)
    return cross_val_score(model, best, y, cv=5, scoring="roc_auc").mean()


print(audit(analysis, X, y, check_groups=False, chance=0.5))
```

```text
inflated: 0.645 on average over 20 shuffles, where chance is 0.500. Real labels: 0.786 (p = 0.048).
Look first for a step that used the outcomes before the split, such as choosing features on all rows, and for rows of one individual in both training
and test.
Is `chance` right? It is 0.5 for ROC AUC, and 1 / classes for balanced accuracy if every fold has all classes. For accuracy, F1, average precision and most others, pass a
cross-validation you trust as `chance`.
If your folds follow from the outcomes in a fixed way, as those of cv=5 do for a classifier without shuffling, or with a fixed random_state, this can
happen without a leak, above all if the table is sorted by site, batch or person. Shuffle them and run the audit again.
```

With outcomes that mean nothing, the same analysis still gets 0.65. It finds signal where there is none.

## 3. Find the leak

Ask of every step: did it see the outcome of a patient who was tested later? The columns were chosen with the outcomes of all 100 patients, test patients included. Among 65
columns, some fit any outcome by chance, also in the test patients.

To check a suspicion, change only that step and audit again. Here we give up choosing:

```python
def all_columns(X, y):
    return cross_val_score(model, X, y, cv=5, scoring="roc_auc").mean()


print(audit(all_columns, X, y, check_groups=False, chance=0.5).verdict)
```

```text
no inflation found
```

So the choice of columns was the leak.

## 4. Repair it, and audit the repair

The choice moves inside the folds, so each fold chooses with its training patients only. The folds are also new on every call, so that the audit does not depend on
one lucky split:

```python
rng = np.random.default_rng(0)


def repaired(X, y):
    inside = make_pipeline(SelectKBest(k=10), StandardScaler(), LogisticRegression())
    folds = StratifiedKFold(5, shuffle=True, random_state=int(rng.integers(1e9)))
    return cross_val_score(inside, X, y, cv=folds, scoring="roc_auc").mean()


result = audit(repaired, X, y, check_groups=False, chance=0.5, n_null=100)
print(result)
```

```text
no inflation found: 0.494 on average over 100 shuffles, where chance is 0.500. Real labels: 0.722 (p = 0.0099).
With 100 shuffles, the average inflation on this table is at most about +0.006 (one-sided 95% limit).
This trusts that every row is a different individual. Several rows of one individual would hide a leak.
This also trusts that the score is 0.500 without signal. Too high a number hides a leak.
For an AUC that scores the predictions of all folds together, as leaving out one individual at a time needs, 0.5 is too high. Then pass
trusted_cv(..., pooled=True, folds=N) as `chance`, with the folds of your analysis: N is the number of individuals if you leave out one at a time, and
KFold and GroupKFold need balanced=False.
The real labels do score better. A feature that gives the outcome away does that too, and this audit cannot see it. So does a step that used the
outcome before the audit, such as choosing features or training the model beforehand.
So does a batch or site. If rows come from several, pass them as `strata`.
```

- **There is signal, but less than it seemed.** The AUC is 0.72, not 0.79, and no shuffled version scored as high (0.0099 is the smallest p that 100 shuffles can give).
- **The honest score is not the first one minus the inflation.** That would be 0.64. A leak helps more when there is nothing to find, so repair it and score again.
- With 100 patients, 0.72 is itself uncertain. The audit does not measure that.
- The last line is a reminder. The table does not say whether these patients came from several clinics.

## 5. Write it down

```python
print(result.methods())
```

```text
To check for leakage, the whole analysis was rerun 100 times with outcomes shuffled between rows (deadsalmon 0.5.0, seed 0). The mean score on these
outcomes was 0.494, where 0.500 was expected without signal, a fixed value (one-sided 95% confidence bounds 0.482 and 0.506). The score on the real
outcomes was 0.722 (permutation p = 0.0099). Verdict: no inflation found. This check holds for this table. It does not cover a feature that gives the
outcome away, or a step that used the outcome before the audit.
```

Name your score and your individuals, and say that you repaired a leak. The [guide](GUIDE.md#for-your-paper) lists what else to report.

**Would more patients have helped?** The same mistake does less harm with all 442, but it does not go away:

```python
X_all = PolynomialFeatures(2, include_bias=False).fit_transform(StandardScaler().fit_transform(measured))
y_all = (progression > np.median(progression)).astype(int)
print(f"{audit(analysis, X_all, y_all, check_groups=False, chance=0.5).inflation:+.2f}")
```

```text
+0.07
```

## 6. If each patient has several rows

Then there is a second way to leak: rows of one patient in both training and test. The table above has one row per patient, so here is a made-up one, with 40 patients, four visits each, and
measurements that say who somebody is but nothing about the outcome. The IDs can be any text:

```python
patient = np.repeat([f"P{number:03}" for number in range(40)], 4)
visits = 2 * rng.normal(size=(40, 60)).repeat(4, axis=0) + rng.normal(size=(160, 60))
worse = np.repeat(rng.permutation(40) % 2, 4)


def split_rows(X, y):
    folds = StratifiedKFold(5, shuffle=True, random_state=int(rng.integers(1e9)))
    return cross_val_score(model, X, y, cv=folds, scoring="roc_auc").mean()


print(f"AUC {split_rows(visits, worse):.2f}")
print(audit(split_rows, visits, worse, groups=patient, chance=0.5).verdict)
```

```text
AUC 0.97
inflated
```

`groups=patient` moves the four outcomes of a patient together. The model still recognises the patients, so the score stays high on outcomes that mean nothing. The repair keeps each patient in one fold.
`trusted_cv` does that for any scikit-learn model:

```python
from deadsalmon import trusted_cv


def whole_patients(X, y):
    return trusted_cv(model, scoring="roc_auc", groups=patient)(X, y)


print(f"AUC {whole_patients(visits, worse):.2f}")
print(audit(whole_patients, visits, worse, groups=patient, chance=0.5, n_null=100).verdict)
```

```text
AUC 0.50
no inflation found
```

The repair gets 100 shuffles again. With 20, this one gives `cannot tell`: its scores happen to lie below chance, which can hide a leak. That happens to about 1 in 20 sound
analyses by luck, and more shuffles settle it.

For accuracy, F1 or a number to predict, 0.5 is not the right `chance`. The guide has [a recipe](GUIDE.md#scores-other-than-auc).

## What this did not show

- The audit does not know whether these 100 patients are like yours, or whether a column secretly holds the outcome.
- The audit believes your IDs. If one patient has two, or if you say `check_groups=False` although patients have several rows, it can clear a leaky analysis. With `check_groups=False` and no IDs, it only notices rows that are exact copies.
- We took the first 100 patients to make the leak easy to see. The size of the inflation depends on the table, so audit your own analysis and do not reuse these numbers.
