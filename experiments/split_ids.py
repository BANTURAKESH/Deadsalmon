"""What if one individual has two IDs? `audit` believes the groups it is given, and says when some of them look alike.

    python experiments/split_ids.py       # about 10 minutes; saves results/split_ids.txt. The second table needs the datasets

Some people get a second ID for half of their rows, as after a second visit.

1. Simulated: 50 people with 4 rows each, 200 features and no signal. `Share` is how much of each feature's variance belongs to the person. The pipeline
   keeps the given IDs together, so these people still land in training and test. The true inflation is measured with the true IDs.
   "Cleared before" is where 0.2.0 said "no inflation found". "Cleared" is where this version does. It compares the averages of the groups, and
   also clears nothing when even the upper bound is below chance.
2. Real: how often `audit` warns about look-alike groups on the benchmark's datasets, in new tables. With complete IDs every warning is false.

3. Simulated, uneven: 40 people with very different numbers of rows, with complete IDs and with 10 of them under two. An average of few rows is noisier, and that alone
   can make people look alike. Since a reviewer found this, `audit` looks a second time, at the ranks of the averages, when some have more than twice as many rows as others, and
   warns only if both looks agree. "First look" is what it would say without that. The values are normal, with a person SD of 0.5 against noise of 1, or counts with an average
   of about 0.4 (sparse) or 0.1 (very sparse) and a person effect of the same SD on the log scale. Rows per person are drawn evenly from the range.

Limits set before the first run, for the first two tables: with complete IDs, warnings in at most 10% of the tables of each dataset, and with 10 of 50 people under two IDs and a
share of 50%, warnings in at least 80%. The third table was added later, without a limit. The second look was chosen on other tables of the same kinds, except the very sparse ones.
"""

import os
import sys
import warnings
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"  # before numpy loads: one worker per core is enough

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]

from agent_tasks import make_real_task  # noqa: E402

from deadsalmon import __version__, audit, find_groups, trusted_cv  # noqa: E402
from deadsalmon.core import _averages  # noqa: E402
from deadsalmon.groups import _numbers  # noqa: E402

TABLES, SAVED = 200, ROOT / "results/split_ids.txt"
FIRST_SEED = {"voice": 900, "mouse": 1000, "blood": 1100, "brain": 1400, "heart": 1500, "drugs": 1600, "chemistry": 1700, "womb": 1800}
PARTS = (0, 0.1, 0.2, 0.4)
ROWS = ((4, 4), (1, 7), (1, 20), (1, 100), (20, 200))
LEVEL = {"sparse": -1.5, "very sparse": -3.0}  # the log of the typical count


def second_ids(person, chosen):
    """The later half of the rows of each chosen person gets another ID."""
    given = person.copy()
    for one in chosen:
        rows = np.flatnonzero(person == one)
        given[rows[len(rows) // 2:]] = person.max() + 1 + one
    return given


def simulated(share, twice, table):
    """Cleared by 0.2.0, cleared now, flagged with the true IDs, and the true inflation."""
    rng = np.random.default_rng([int(100 * share), twice, table])
    person = np.repeat(np.arange(50), 4)
    y = rng.permutation(np.arange(50) % 2)[person]
    X = np.sqrt(1 - share) * rng.normal(size=(200, 200)) + np.sqrt(share) * rng.normal(size=(50, 200))[person]
    given = second_ids(person, range(twice))
    pipeline = trusted_cv(LogisticRegression(), scoring="roc_auc", groups=given)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        before, now, true = (audit(pipeline, X, y, groups=groups, seed=table, chance=0.5, check_groups=check)
                             for groups, check in ((given, False), (given, True), (person, False)))
    return not (before.flagged or before.below_chance), now.verdict == "no inflation found", true.flagged, true.inflation


def real(dataset, seed):
    """Whether each share of split individuals gives a warning, on one table."""
    task = make_real_task(seed, dataset=dataset)
    X = task.data.drop(columns=["sample_id", "outcome"]).to_numpy(float)
    person = np.unique(task.patient, return_inverse=True)[1]
    rng = np.random.default_rng([seed, 3])
    return [warns(X, second_ids(person, rng.permutation(person.max() + 1)[: round(part * (person.max() + 1))])) for part in PARTS]


def warns(X, given):
    """Whether `audit` says that some of these groups look alike."""
    y = np.arange(given.max() + 1)[given]  # any outcome does, because only the comparison of the groups is wanted
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return audit(lambda X, y: float(y[0]), X, y, groups=given, chance=0.0, n_null=2).alike_groups > 0


def uneven(kind, rows, features, table):
    """With complete IDs and with 10 people under two IDs: does `audit` warn, and would its first look alone?"""
    rng = np.random.default_rng([2030, list(LEVEL).index(kind) if kind in LEVEL else 9, *rows, features, table])
    size = rng.integers(rows[0], rows[1] + 1, 40)
    size[:10] = np.maximum(size[:10], 2)  # one row cannot have two IDs
    person = np.repeat(np.arange(40), size)
    effect = 0.5 * rng.normal(size=(40, features))
    X = rng.poisson(np.exp(rng.normal(LEVEL[kind], 1, features) + effect)[person]).astype(float) if kind in LEVEL else effect[person] + rng.normal(size=(len(person), features))
    found = []
    for twice in (0, 10):
        given = np.unique(second_ids(person, range(twice)), return_inverse=True)[1]
        found += [warns(X, given), find_groups(_averages(_numbers(X), given)).suspicious]
    return found


def report():
    lines = [f"deadsalmon {__version__}", f"1. Simulated, {TABLES} tables per row, 20 shuffles",
             f"{'share':>6} {'two IDs':>9} {'cleared before':>15} {'cleared':>8} {'flagged with the true IDs':>26} {'true inflation':>15}"]
    for share, twice in ((0.5, 0), (0.5, 5), (0.5, 10), (0.5, 20), (0.2, 10), (0.2, 20)):
        before, now, flagged, inflation = np.sum(Parallel(4)(delayed(simulated)(share, twice, table) for table in range(TABLES)), axis=0)
        lines.append(f"{share:6.0%} {f'{twice} of 50':>9} {before:15.0f} {now:8.0f} {flagged:26.0f} {inflation / TABLES:+15.3f}")
        print(lines[-1], flush=True)
    lines += ["2. Real, 50 tables per row (voice 1, because its tables all have the same rows): share of tables with a warning",
              f"{'dataset':10} " + " ".join(f"{f'{part:.0%} with two IDs' if part else 'complete IDs':>18}" for part in PARTS)]
    for dataset, first in FIRST_SEED.items():
        seeds = range(first + 50, first + (51 if dataset == "voice" else 100))
        shares = np.mean(Parallel(4)(delayed(real)(dataset, seed) for seed in seeds), axis=0)
        lines.append(f"{dataset:10} " + " ".join(f"{share:18.0%}" for share in shares))
        print(lines[-1], flush=True)
    lines += [f"3. Simulated, 40 people with uneven numbers of rows, {TABLES} tables per number: tables with a warning (with the first look alone)",
              f"{'values':12} {'rows each':>9} {'features':>8} {'complete IDs':>14} {'10 of 40 with two IDs':>23}"]
    for kind in ("normal", *LEVEL):
        for rows in ROWS:
            for features in (100, 300, 1000):
                false, false_first, true, true_first = np.sum(Parallel(4)(delayed(uneven)(kind, rows, features, table) for table in range(TABLES)), axis=0)
                lines.append(f"{kind:12} {f'{rows[0]}-{rows[1]}':>9} {features:8} {f'{false} ({false_first})':>14} {f'{true} ({true_first})':>23}")
                print(lines[-1], flush=True)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    SAVED.write_text(report())
