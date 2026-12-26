# deadsalmon

**Does your machine learning pipeline find signal in data that has none?** `deadsalmon` reruns the whole pipeline on shuffled labels, where a
sound one scores at chance. A score above chance means that some of the result comes from the method and not from the data: test rows
seen during feature selection, or the same patient in training and test.

Use it when you predict something from a table and the result looks good, above all with many features, few individuals or several rows per individual.
It works with any Python function that returns a score, and from the command line with scripts you did not write.

The name comes from a [2009 study](https://doi.org/10.1016/S1053-8119%2809%2971202-9) that put a dead salmon in a brain
scanner. Without correcting for multiple comparisons, the scan showed brain activity.

[Quick start](#quick-start) · [Reading the result](#reading-the-result) · [No IDs?](#if-you-have-no-ids) ·
[Command line](#check-a-script-from-the-command-line) · [Limits](#limits) · [How well it works](docs/VALIDATION.md) ·
[AI agent benchmark](docs/BENCHMARK.md)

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

The function you pass must include every step that saw the labels. A step left out cannot be checked. It gets a copy of `X`, and `y` as a
numpy array.

## Reading the result

`print(result)` says it in words. `result.verdict` is one of these:

- **`inflated`**: the pipeline scores above chance on labels that mean nothing. Find the leak and fix it. Do not just subtract
  `result.inflation` from your score. A sound pipeline is flagged by chance in about 5% of audits (`alpha`).
- **`no inflation found`**: nothing clear at this number of shuffles. The result also says how much inflation is still possible, from
  `upper_bound`. More shuffles (`n_null`) narrow that down.
- **`cannot tell`**: no inflation showed, but repeats could be hiding a leak. The groups were guessed, many rows look like repeats, or the
  data could not be checked for them (for example, it has fewer than 20 columns). Pass the real IDs as `groups`. If every row is a different
  individual, say so with `check_groups=False`.
- **`slightly above chance`**: only with `min_inflation`. The excess is clear, but too small to say that it exceeds what you chose to ignore.

`p_value` answers another question: does the real score beat the scores on shuffled labels? It cannot be smaller than
1 / (1 + `n_null`), so 20 shuffles give 0.048 at best.

## Options

`help(audit)` describes all of them. The ones that matter most:

- `groups`: rows that belong together (a patient) keep one shared label. **Pass this whenever individuals have several rows.** Without it, the
  usual row-by-row shuffle hides the leak.
- `chance`: the default 0.5 is only right for ROC AUC and balanced accuracy. scikit-learn scores plain accuracy unless you pass
  `scoring`. For anything else, see [Scores other than AUC](#scores-other-than-auc), or a sound pipeline gets flagged.
- `strata`: labels only move within a batch or site. Scores above chance then mean leakage **or** that
  the batch predicts the label, so compare the real score with the null scores (`p_value`).
- `order`: time or position. Labels are rotated along it, so episodes stay whole and leaks between neighbouring times
  show up. It assumes the series behaves the same way throughout. If the outcome is periodic (day and night) or has only a few episodes,
  real signal can look like inflation, and `audit` warns when it notices that. If features and outcome both change slowly, sound forecasts
  are flagged [too often](docs/VALIDATION.md#more-shuffles-and-fixed-splits), 11-17% of the time in our simulations.
- `min_inflation`: the excess you are willing to ignore. **Let the folds change between calls if you can**, as above. One fixed split can sit
  slightly off 0.5, and more shuffles then flag it [more often, not less](docs/VALIDATION.md#more-shuffles-and-fixed-splits). If it has to
  stay fixed, use 0.02.
- `mapper`: pass an executor's `map` to run shuffles in parallel. With a process pool, the pipeline must be a function at the top
  level of a file.

### If you have no IDs

Without `groups`, `audit` warns when many rows look like repeats of each other. `groups="inferred"` audits with guessed
groups, and `find_groups(X)` returns the guess on its own.

- **A clear flag on guessed groups points to a leak.** Rows that only share a batch, or have similar categories, can also cause one. With an
  inflation of at least 0.05, none of 78 sound scripts written by AI agents was flagged, and 57 of 66 leaky ones were.
- **Rows from one tissue, cell type or batch look like repeats too.** `audit` then says `cannot tell` although nothing is wrong. If
  every row is a different individual, pass `check_groups=False`.
- **No flag proves nothing**, because the guess can be wrong. The verdict is then `cannot tell`.
- **Do not check a pipeline with the same guess that it was built on.** The audit is then blind to everything the guess missed. In our tests, up
  to +0.25 of inflation was left while the check showed about 0.

So the guess is a good way to find a leak and only a partial way to fix one. To fix it, get the real IDs. It needs at least 20 rows
and 20 features, checks at most 5,000 rows, and is less reliable below 60. [How well the guess works](docs/VALIDATION.md#guessing-the-groups)
on real data varies a lot: it kept 96-97% of individuals whole on blood chemistry and none on womb cells.

### Scores other than AUC

For accuracy, the simplest choice is `scoring="balanced_accuracy"`, which has a chance level of 0.5. Otherwise pass a
function that scores a model without features. It is scored on the same shuffled labels:

```python
from sklearn.dummy import DummyClassifier


def accuracy(model):
    return lambda X, y: cross_val_score(model, X, y, cv=5).mean()


rare = (np.arange(160) % 10 == 0).astype(int)  # 10% cases
result = audit(accuracy(LogisticRegression()), X, rare, chance=accuracy(DummyClassifier()))
print(result.verdict, round(result.chance, 2))  # no inflation found 0.9
```

**A dummy model needs folds that keep the class shares equal**, such as `cv=5` here or `StratifiedGroupKFold`. With `GroupKFold` or plain `KFold` on
balanced classes it scores below chance, and sound pipelines get flagged. The opposite can happen with R²: a model that overfits scores
below the dummy on shuffled labels, which can hide a leak.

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

The label column is called `outcome` unless you pass `--outcome NAME`:

    pip install -e ".[replay]"
    deadsalmon replay analysis.py data.csv --groups patient_id

It is rerun on shuffled outcomes, so its own mistakes show up whoever or whatever wrote it. On a simulated table without
signal, with four rows per patient:

    INFLATED. AUC 0.968 on the outcomes as given, 0.957 on average when they are shuffled between `patient_id` (chance is 0.5).

- Without IDs, `--infer-groups` guesses them. `--strata COLUMN` and `--order COLUMN` work as in Python, and `--hide patient_id` keeps a
  column from the script. `--order` needs numbers or dates like 2024-01-31.
- If every row is a different individual, `--no-repeats` says so.
- A script is called INFLATED when it is flagged **and** its inflation is at least `--min-inflation`, 0.05 by default.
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
[docs/VALIDATION.md](docs/VALIDATION.md) has the details, the group guesses on real data and a comparison with bioLeak.

### Similar tools

Rerunning a pipeline on shuffled labels is not new, and neither is moving whole patients.

- [bioLeak](https://github.com/selcukorkmaz/bioLeak) (R) does both, and has checks that deadsalmon lacks. We
  [compared the two](docs/VALIDATION.md#compared-with-bioleak-041-r) on the same data.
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
- **`order` joins the end of a series to its start**, so each rotation can create one change of outcome that was never there.
- **Pooling predictions across folds** can push an AUC below 0.5 and hide a leak of similar size. `audit` warns when that is clear.
- **`groups` cannot describe an outcome that changes within an individual**, such as before and after treatment. Use `strata` for the
  individual, or `order` for a series.
- No nulls for graphs. The flag rates above and the bioLeak comparison use simulated data only.

## Do AI agents report signal that is not there?

This library was built for a benchmark of prediction scripts written by five AI models, in 568 counted runs.

- **Agents handle a problem that the data names, but often miss it when they have to discover it.** On eight real datasets without signal, 0 of
  115 scripts had an inflated AUC when a column named the individual, and 55 of 115 when it was missing. Five of those datasets were a
  fresh test with rules fixed beforehand, and all five agreed (p = 0.03).
- **Giving agents this library helped, but did not prevent the errors.** With the ID missing, 22 of 40 scripts were inflated without help and 13
  of 40 with `deadsalmon` (p = 0.016). The tool, then at version 0.0.1, had told all 13 "No inflation found". That is why it now says
  `cannot tell`.

[docs/BENCHMARK.md](docs/BENCHMARK.md) has all results and their [limits](docs/BENCHMARK.md#limits-of-the-benchmark). The rules
were written down before each stage was run, with every later change logged, in [PROTOCOL.md](PROTOCOL.md).

## Citing

If you use the library or the benchmark, please cite this repository. [CITATION.cff](CITATION.cff) has the details, and GitHub shows them
under "Cite this repository". Name the version you used (`deadsalmon --version`).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md), and [CHANGELOG.md](CHANGELOG.md) for what changed. The project was first called `nullaudit`. `PROTOCOL.md`
and one file in `results/` keep that name, because they are records.

## Licence

[MIT](LICENSE), for the code and the saved results. It does not cover the datasets, or the rows from them
that appear in transcripts. Those keep their own terms (see [Datasets](docs/BENCHMARK.md#datasets)).
