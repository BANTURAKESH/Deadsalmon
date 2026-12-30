"""`groups` in trusted_cv but not in `audit`, with check_groups=False: how much does that hide, and does the refusal stop sound calls?

    python experiments/groups_in_baseline_alone.py [WORKERS]    # about a minute; saves results/groups_in_baseline_alone_VERSION.txt

First, 100 tables with a leak: 50 people with 4 rows each, no signal, and an analysis whose folds split people. The baseline is wrapped in a function here, so that
the audit cannot see its groups and answers. Then, how often the audit refuses, on 1,000 tables per line. People with several visits should be refused. Pairs of
relatives among people who are otherwise unrelated should not, because then most rows are different individuals. The limit of a third of the groups was chosen on
other tables. It decides the first three kinds of pairs by itself (14% to 25% of the groups are pairs). In the last three it is 33% to 67%.
"""

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

from deadsalmon import __version__, audit, trusted_cv

SAVED = Path(__file__).resolve().parents[1] / f"results/groups_in_baseline_alone_{__version__}.txt"
MODEL = LogisticRegression(max_iter=1000)
VERDICTS = ["inflated", "cannot tell", "no inflation found"]
VISITS = {"4 visits each": (100, 4, 4), "1 to 3 visits": (100, 1, 3), "1 or 2 visits": (100, 1, 2)}
PAIRS = {f"{people} people, {pairs} pairs of relatives, {share:.0%} cases": (people, pairs, share)
         for people, pairs in ((100, 12), (100, 20), (200, 25), (100, 25), (100, 30), (100, 40)) for share in (0.05, 0.2)}


def leaky(table):
    warnings.simplefilter("ignore")
    rng = np.random.default_rng([2071, table])
    person = np.repeat(np.arange(50), 4)
    X = rng.normal(size=(50, 20))[person] + 0.5 * rng.normal(size=(200, 20))
    y = rng.permutation(np.repeat([0, 1], 25))[person]

    def splits_people(X, y):
        return cross_val_score(MODEL, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=int(rng.integers(1e9))), scoring="roc_auc").mean()

    baseline = trusted_cv(MODEL, scoring="roc_auc", groups=person)
    alone = audit(splits_people, X, y, chance=lambda X, y: baseline(X, y), check_groups=False)
    both = audit(splits_people, X, y, chance=baseline, groups=person)
    return VERDICTS.index(alone.verdict), VERDICTS.index(both.verdict)


def refused(job):
    warnings.simplefilter("ignore")
    name, table = job
    rng = np.random.default_rng([2072, table])
    if name in VISITS:
        people, least, most = VISITS[name]
        names = np.repeat(np.arange(people), rng.integers(least, most + 1, people))
        y = rng.permutation(np.arange(people) % 2)[names]
    else:
        rows, pairs, share = PAIRS[name]
        names = np.r_[np.arange(rows - pairs), np.arange(pairs)]
        y = (rng.permutation(rows) < round(share * rows)).astype(int)
    try:
        audit(lambda X, y: rng.random(), np.zeros((len(y), 1)), y, chance=trusted_cv(MODEL, scoring="accuracy", groups=names), n_null=2, check_groups=False)
    except ValueError as error:
        return "Pass the same `groups` to audit" in str(error)
    return False


def report(workers):
    with ProcessPoolExecutor(workers) as pool:
        found = np.array(list(pool.map(leaky, range(100), chunksize=5)))
        lines = [f"deadsalmon {__version__}. 100 leaky tables: " + " / ".join(VERDICTS)]
        for name, column in zip(("groups hidden in the baseline alone", "groups in both"), found.T):
            lines.append(f"{name:52} " + " / ".join(str((column == kind).sum()) for kind in range(3)))
        lines.append("Refused, of 1,000 tables")
        for name in [*VISITS, *PAIRS]:
            lines.append(f"{name:52} {sum(pool.map(refused, [(name, table) for table in range(1000)], chunksize=50)):5}")
    print("\n".join(lines))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    SAVED.write_text(report(int(sys.argv[1]) if len(sys.argv) > 1 else 6))
