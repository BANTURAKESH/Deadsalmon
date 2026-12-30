"""R2, F1 and average precision of the predictions of all folds together, against a baseline that averages over the folds and one that pools as well.

    python experiments/pooled_scores.py       # about 2 minutes; saves results/pooled_scores_VERSION.txt

100 tables without signal per row of the result, 20 shuffles. The leaky analysis first chooses 8 of 30 features on all rows, the sound one inside each fold.
Part 1: 90 people with one row each, and 5 folds from KFold. Part 2: 30 people with 3 rows each, one left out at a time.
Where the outcomes are classes, 30% are cases. A baseline that refuses to average is counted as "refused".
No limits were set: an AI review had found this, and this measures it.
"""

import os
import sys
import warnings
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"  # before numpy loads: one worker per core is enough

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.feature_selection import SelectKBest, f_classif, f_regression  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.metrics import average_precision_score, f1_score, r2_score  # noqa: E402
from sklearn.model_selection import KFold, LeaveOneGroupOut, cross_val_predict  # noqa: E402
from sklearn.naive_bayes import GaussianNB  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deadsalmon import __version__, audit, trusted_cv  # noqa: E402

TABLES, SAVED = 100, ROOT / f"results/pooled_scores_{__version__}.txt"
VERDICTS = ("inflated", "cannot tell", "no inflation found", "refused")
SCORES = {"r2": (r2_score, "predict"), "f1": (f1_score, "predict"), "average_precision": (average_precision_score, "predict_proba")}


def one(scoring, people, rows, table):
    """The verdicts on the sound and the leaky analysis, each against the averaged and the pooled baseline."""
    warnings.simplefilter("ignore")
    rng = np.random.default_rng([2051, sorted(SCORES).index(scoring), people, table])
    person = np.repeat(np.arange(people), rows)
    X = rng.normal(size=(people, 30))[person] + (rng.normal(size=(people * rows, 30)) if rows > 1 else 0)
    y = (rng.normal(size=people) if scoring == "r2" else (rng.permutation(people) < 0.3 * people).astype(int))[person]
    score, method = SCORES[scoring]
    model, choose = (Ridge(), SelectKBest(f_regression, k=8)) if scoring == "r2" else (GaussianNB(), SelectKBest(f_classif, k=8))

    def together(model, X, y):
        cv = LeaveOneGroupOut() if rows > 1 else KFold(5, shuffle=True, random_state=int(rng.integers(1e9)))
        guess = cross_val_predict(model, X, y, groups=person, cv=cv, method=method)
        return score(y, guess[:, 1] if method == "predict_proba" else guess)

    found = []
    for analysis in (lambda X, y: together(make_pipeline(choose, model), X, y), lambda X, y: together(model, choose.fit_transform(X, y), y)):
        for pooled in (False, True):
            chance = trusted_cv(make_pipeline(choose, model), scoring=scoring, groups=person, folds=people if rows > 1 else 5, pooled=pooled, balanced=False)
            try:
                found.append(audit(analysis, X, y, groups=person, chance=chance, seed=table, check_groups=False).verdict)
            except ValueError as error:
                assert "all the same" in str(error)
                found.append("refused")
    return found


def report():
    parallel = Parallel(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
    lines = [f"deadsalmon {__version__}, {TABLES} tables without signal per row. Verdicts: {' / '.join(VERDICTS)}",
             f"{'folds':>16} {'score':>17} {'analysis':8} {'averaged baseline':>18} {'pooled=True':>18}"]
    for folds, people, rows in (("KFold(5)", 90, 1), ("one person out", 30, 3)):
        for scoring in SCORES:
            answers = parallel(delayed(one)(scoring, people, rows, table) for table in range(TABLES))
            for name, first in (("sound", 0), ("leaky", 2)):
                averaged, pooled = (" / ".join(str(sum(row[i] == verdict for row in answers)) for verdict in VERDICTS) for i in (first, first + 1))
                lines.append(f"{folds:>16} {scoring:>17} {name:8} {averaged:>18} {pooled:>18}")
                print(lines[-1], flush=True)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    SAVED.write_text(report())
