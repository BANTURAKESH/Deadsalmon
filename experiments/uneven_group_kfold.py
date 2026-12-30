"""People with very different numbers of rows, and an analysis with scikit-learn's GroupKFold. How often is a sound analysis called inflated, and does `trusted_cv` settle it?

    python experiments/uneven_group_kfold.py    # about 3 minutes; saves results/uneven_group_kfold_VERSION.txt

The same tables as the first part of uneven_rows.py: 100 without signal per line, 80 people, 50 shuffles, and one feature that follows how many rows a person has. The sound
analysis has GroupKFold(5), which does not balance the classes. The leaky one also chooses 4 of the 12 features on all rows first. Both are audited against 0.5, and against
trusted_cv(..., balanced=False), which the pages advise. "Stopped" counts audits that end with an error, because a fold had only one class. No limits were set: a
review had noticed that the advice was never tested, and this tests it.
"""

import sys
import warnings

import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold, cross_val_score
from uneven_rows import MODEL, PEOPLE, ROOT, ROWS

from deadsalmon import __version__, audit, trusted_cv

TABLES, SAVED = 100, ROOT / f"results/uneven_group_kfold_{__version__}.txt"
DESIGNS = [("5 each", 0.5), ("5 each", 0.2), ("2 to 8", 0.5), ("2 to 8", 0.2), ("1 to 30", 0.5), ("1 to 30", 0.2), ("1 to 100", 0.5), ("1 to 100", 0.2)]


def one(rows, share, table):
    """For the sound and the leaky analysis, against 0.5 and against trusted_cv: 1 for inflated, 2 for "cannot tell", 3 for stopped, 0 for the rest."""
    warnings.simplefilter("ignore")
    rng = np.random.default_rng([2061, table])
    count = ROWS[rows](rng)
    person = np.repeat(np.arange(PEOPLE), count)
    X = rng.normal(size=(PEOPLE, 12))[person] + rng.normal(size=(len(person), 12))
    X[:, 0] = np.log(count)[person] + 0.3 * rng.normal(size=len(person))
    y = (rng.permutation(PEOPLE) < round(share * PEOPLE)).astype(int)[person]

    def sound(X, y):
        return cross_val_score(MODEL, X, y, groups=person, cv=GroupKFold(5), scoring="roc_auc").mean()

    def leaky(X, y):
        return sound(X[:, np.argsort(-np.abs(np.corrcoef(X.T, y)[-1, :-1]))[:4]], y)

    found = []
    for analysis in (sound, leaky):
        for chance in (0.5, trusted_cv(MODEL, scoring="roc_auc", groups=person, balanced=False)):
            try:
                verdict = audit(analysis, X, y, groups=person, chance=chance, n_null=50, seed=table, check_groups=False).verdict
            except ValueError:
                verdict = "stopped"
            found.append(["inflated", "cannot tell", "stopped"].index(verdict) + 1 if verdict != "no inflation found" else 0)
    return found


def report():
    lines = [f"deadsalmon {__version__}, {TABLES} tables without signal per line, {PEOPLE} people, 50 shuffles, GroupKFold(5): inflated / cannot tell / stopped",
             f"{'rows':8} {'cases':>5} {'sound, 0.5':>15} {'sound, trusted_cv':>18} {'leaky, 0.5':>15} {'leaky, trusted_cv':>18}"]
    for rows, share in DESIGNS:
        each = np.array(Parallel(int(sys.argv[1]) if len(sys.argv) > 1 else 6)(delayed(one)(rows, share, table) for table in range(TABLES)))
        counts = [" / ".join(str((column == kind).sum()) for kind in (1, 2, 3)) for column in each.T]
        lines.append(f"{rows:8} {share:5.0%} {counts[0]:>15} {counts[1]:>18} {counts[2]:>15} {counts[3]:>18}")
        print(lines[-1], flush=True)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    SAVED.write_text(report())
