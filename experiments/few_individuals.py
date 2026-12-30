"""How many individuals does an audit need?

    python experiments/few_individuals.py       # a few minutes; saves results/few_individuals_VERSION.txt

Pipelines on 10 rows per individual, half of the individuals with each outcome, 20 shuffles. `Sound` keeps individuals together, with new folds on every
call or with the same folds every time. `Leaky` splits single rows. With real signal, a shuffle that repeats the real labels
scores high, so a sound pipeline can look inflated. `audit` refuses to call anything inflated when the labels can be handed out in fewer
than 20 ways (5 individuals or fewer), because no result could then reach p = 0.05.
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
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deadsalmon import __version__, audit, trusted_cv  # noqa: E402

TABLES, SAVED = 400, ROOT / f"results/few_individuals_{__version__}.txt"
KINDS = ("sound, new folds", "sound, same folds", "leaky")


def one(people, signal, kind, table):
    """The verdict, and whether the null scores were clearly above chance."""
    rng = np.random.default_rng([people, signal, table])
    person = np.repeat(np.arange(people), 10)
    y = person % 2
    X = rng.normal(size=(len(y), 20)) + rng.normal(size=(people, 20))[person] * 0.5
    X[:, 0] += 4 * signal * y
    model, folds = LogisticRegression(), min(5, people // 2)
    pipeline = {
        "sound, new folds": trusted_cv(model, scoring="roc_auc", groups=person, folds=folds),
        "sound, same folds": lambda X, y: cross_val_score(model, X, y, groups=person, cv=StratifiedGroupKFold(folds), scoring="roc_auc").mean(),
        "leaky": lambda X, y: cross_val_score(model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=int(rng.integers(2**31))), scoring="roc_auc").mean(),
    }[kind]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            found = audit(pipeline, X, y, groups=person, seed=table, chance=0.5)
        except ValueError:  # a fold with one class
            return "refused", False
    return found.verdict, found.flagged


def report():
    lines = [f"deadsalmon {__version__}, {TABLES} tables per row: null scores clearly above chance / called inflated / refused. "
             f"About {TABLES // 20} clear excesses are expected by chance.",
             f"{'individuals':>11} {'signal':>7} " + " ".join(f"{kind:>19}" for kind in KINDS)]
    for people in (4, 6, 8, 10, 16, 30):
        for signal in (0, 1):
            cells = []
            for kind in KINDS:
                found = Parallel(6)(delayed(one)(people, signal, kind, table) for table in range(TABLES))
                cells.append(" / ".join(str(sum(each)) for each in (
                    [flag for _, flag in found], [verdict == "inflated" for verdict, _ in found], [verdict == "refused" for verdict, _ in found])))
            lines.append(f"{people:11} {'strong' if signal else 'none':>7} " + " ".join(f"{cell:>19}" for cell in cells))
            print(lines[-1], flush=True)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    SAVED.write_text(report())
