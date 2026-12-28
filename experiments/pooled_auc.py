"""An AUC that scores the predictions of all folds together lies below 0.5 without signal. Does chance=0.5 then hide a leak, and does `pooled=True` help?

    python experiments/pooled_auc.py       # about 8 minutes; saves results/pooled_auc_VERSION.txt

100 tables without signal per row of the result, 20 shuffles. The leaky analysis first chooses features on all rows, the sound one inside each fold.
Part 1: 3 rows per patient, 8 of 12 features, one patient left out at a time. The pooled baseline has as many folds as there are patients, or the 5 that it has by default.
Part 2: 60 people with one row, 14 of 20 features, and 5 folds from KFold or StratifiedKFold. The pooled baseline has folds that balance the classes, or not.
No limits were set: AI reviews had found this, and this measures it.
"""

import os
import sys
import warnings
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"  # before numpy loads: one worker per core is enough

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.feature_selection import SelectKBest, f_classif  # noqa: E402
from sklearn.linear_model import RidgeClassifier  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import KFold, LeaveOneGroupOut, StratifiedKFold, cross_val_predict  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deadsalmon import __version__, audit, trusted_cv  # noqa: E402

TABLES, SAVED = 100, ROOT / f"results/pooled_auc_{__version__}.txt"
VERDICTS = ("inflated", "cannot tell", "no inflation found")


def one(patients, table):
    """The verdict and the average null score of the sound and the leaky analysis, against 0.5 and against pooled baselines."""
    warnings.simplefilter("ignore")
    rng = np.random.default_rng([2041, patients, table])
    patient = np.repeat(np.arange(patients), 3)
    X, y = rng.normal(size=(patients, 12))[patient] + rng.normal(size=(3 * patients, 12)), patient % 2
    sound = make_pipeline(SelectKBest(f_classif, k=8), RidgeClassifier(10.0))

    def left_out(model, X, y):
        return roc_auc_score(y, cross_val_predict(model, X, y, groups=patient, cv=LeaveOneGroupOut(), method="decision_function"))

    def leaky(X, y):
        return left_out(RidgeClassifier(10.0), SelectKBest(f_classif, k=8).fit_transform(X, y), y)

    found = []
    for analysis in (lambda X, y: left_out(sound, X, y), leaky):
        for chance in (0.5, *(trusted_cv(sound, scoring="roc_auc", groups=patient, folds=folds, pooled=True) for folds in (patients, 5))):
            result = audit(analysis, X, y, groups=patient, chance=chance, seed=table, check_groups=False)
            found.append((result.verdict, result.null_scores.mean()))
    return found


def in_five_folds(kind, table):
    """The same for five folds that balance the classes or not, against pooled baselines that do or do not."""
    warnings.simplefilter("ignore")
    rng = np.random.default_rng([2042, table])
    X, y = rng.normal(size=(60, 20)), np.arange(60) % 2
    sound = make_pipeline(SelectKBest(f_classif, k=14), RidgeClassifier(100.0))

    def score(model, X, y):
        return roc_auc_score(y, cross_val_predict(model, X, y, cv=kind(5, shuffle=True, random_state=int(rng.integers(1e9))), method="decision_function"))

    found = []
    for analysis in (lambda X, y: score(sound, X, y), lambda X, y: score(RidgeClassifier(100.0), SelectKBest(f_classif, k=14).fit_transform(X, y), y)):
        for balanced in (True, False):
            chance = trusted_cv(sound, scoring="roc_auc", pooled=True, balanced=balanced)
            result = audit(analysis, X, y, chance=chance, seed=table, check_groups=False)
            found.append((result.verdict, result.null_scores.mean()))
    return found


def cells(rows, columns):
    return [" / ".join(str(sum(row[i][0] == verdict for row in rows)) for verdict in VERDICTS) for i in columns]


def report():
    parallel = Parallel(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
    lines = [f"deadsalmon {__version__}, {TABLES} tables without signal per row. Verdicts: {' / '.join(VERDICTS)}",
             f"{'patients':>8} {'analysis':8} {'null AUC':>8} {'chance=0.5':>14} {'pooled, folds=N':>16} {'pooled, 5 folds':>16}"]
    for patients in (20, 30, 40):
        rows = parallel(delayed(one)(patients, table) for table in range(TABLES))
        for name, first in (("sound", 0), ("leaky", 3)):
            level, (fixed, same, five) = np.mean([row[first][1] for row in rows]), cells(rows, range(first, first + 3))
            lines.append(f"{patients:8} {name:8} {level:8.3f} {fixed:>14} {same:>16} {five:>16}")
            print(lines[-1], flush=True)
    lines += ["", f"{'folds':>16} {'analysis':8} {'null AUC':>8} {'balanced=True':>14} {'balanced=False':>16}"]
    for kind in (KFold, StratifiedKFold):
        rows = parallel(delayed(in_five_folds)(kind, table) for table in range(TABLES))
        for name, first in (("sound", 0), ("leaky", 2)):
            level, (balanced, not_balanced) = np.mean([row[first][1] for row in rows]), cells(rows, range(first, first + 2))
            lines.append(f"{kind.__name__:>16} {name:8} {level:8.3f} {balanced:>14} {not_balanced:>16}")
            print(lines[-1], flush=True)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    SAVED.write_text(report())
