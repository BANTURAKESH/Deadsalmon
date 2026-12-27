"""How often does `find_groups` notice repeats as they resemble each other less, and how much do they still inflate a score?

    python experiments/repeat_detection.py [WORKERS]

Simulated tables without signal: 40 people with 4 rows each. `share` is how much of each feature's variance belongs to the person.
The pipeline is `patient_overlap` of kill_test.py: it picks 20 features inside each fold, fits a logistic regression, and splits single
rows. Its inflation is measured with the true people. Other models can gain more or less from the same repeats.
"""

import sys
import warnings
from itertools import product
from pathlib import Path

from kill_test import make_data, make_pipelines  # first, because it limits the threads and finds the library

import numpy as np
from joblib import Parallel, delayed

from deadsalmon import __version__, audit, find_groups

SAVED = Path(__file__).resolve().parents[1] / f"results/repeat_detection_{__version__}.txt"
FEATURES, SHARES = (50, 200, 500, 2000), (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6)
TABLES, AUDITED = 200, 50


def look(features, share, table):
    """Whether the repeats of one table are noticed and, for the first tables, the true inflation and whether it is flagged."""
    warnings.simplefilter("ignore")
    seed = [31_000 + table, features, round(100 * share)]
    d = make_data(seed, p=features, icc=share, signal=0.0)
    if table >= AUDITED:
        return find_groups(d.X).suspicious, np.nan, np.nan
    result = audit(make_pipelines(d.patient, 31_000 + table)["patient_overlap"], d.X, d.y, groups=d.patient, seed=[*seed, 1])
    return find_groups(d.X).suspicious, result.inflation, result.flagged


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    lines = [f"deadsalmon {__version__}. Repeats noticed in {TABLES} tables. True inflation and flags in the first {AUDITED}, with the IDs."]
    with Parallel(n_jobs=workers) as run:
        for features, share in product(FEATURES, SHARES):
            noticed, inflation, flagged = np.array(run(delayed(look)(features, share, table) for table in range(TABLES)), dtype=float).T
            error = np.nanstd(inflation, ddof=1) / np.sqrt(AUDITED)
            lines.append(f"{features:4} features, share {share:4.2f}: noticed {noticed.sum():3.0f} of {TABLES}, inflation "
                         f"{np.nanmean(inflation):+.3f} (standard error {error:.3f}), flagged with IDs {np.nansum(flagged):2.0f} of {AUDITED}")
            print(lines[-1], flush=True)
    SAVED.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
