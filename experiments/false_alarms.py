"""How often does `find_groups` see repeats where there are none, and does it find a few individuals with many rows each?

Tissues, or cell types, are the hard case: from the features alone, unrelated rows of one tissue look like one individual.

Simulated tables with new random numbers. Run from the project folder: python experiments/false_alarms.py [WORKERS]
"""

import os
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"  # before numpy loads: one worker per core is enough

from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

from deadsalmon import find_groups  # noqa: E402

TABLES = 200


def noise(rng, rows, features=500):
    return rng.normal(size=(rows, features))


def factors(rng, rows, features=500):
    """Unrelated rows whose features move together, as genes do, with skewed values."""
    return np.exp((noise(rng, rows, features) + rng.normal(size=(rows, 8)) @ rng.normal(size=(8, features))) / 2)


def rare(rng, rows, features=500):
    """0/1 columns that are 3% ones, such as fingerprints or dummy columns."""
    return (rng.random((rows, features)) < 0.03).astype(float)


def few_rare(rng, rows, features=40):
    """The same with 40 columns that are 15% ones."""
    return (rng.random((rows, features)) < 0.15).astype(float)


def minority(rng, rows, features=500):
    """15% of the rows differ from the rest, as cases may differ from controls."""
    return noise(rng, rows, features) + (np.arange(rows) < 0.15 * rows)[:, None] * rng.normal(size=features)


def tissues(rng, rows, features=500):
    """Unrelated rows from four tissues."""
    return noise(rng, rows, features) + rng.normal(size=(4, features))[rng.integers(0, 4, rows)]


def people(rng, rows, features=500, each=20):
    person = np.repeat(np.arange(rows // each), each)
    return noise(rng, len(person), features) + rng.normal(size=(rows // each, features))[person]


CASES = [(kind, rows) for kind in (noise, factors, rare, few_rare, minority, tissues) for rows in (20, 30, 40, 60, 100, 200)]
CASES += [(people, rows) for rows in (60, 100, 200)]


def suspicious(case):
    kind, rows, seed = case
    return find_groups(kind(np.random.default_rng([2026, rows, seed]), rows)).suspicious


if __name__ == "__main__":
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as pool:
        for kind, rows in CASES:
            found = sum(pool.map(suspicious, [(kind, rows, seed) for seed in range(TABLES)], chunksize=10))
            wanted = "should find repeats" if kind is people else "has none"
            print(f"{kind.__name__:8} {rows:4} rows, {wanted}: repeats seen in {found:3} of {TABLES}")
