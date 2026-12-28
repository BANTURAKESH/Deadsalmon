"""Are unrelated rows taken for repeats if some rows are noisier than others, or have fewer reads?

    python experiments/uneven_noise.py [FOLDER]      # about 5 minutes; saves results/uneven_noise_VERSION.txt

FOLDER is another version's `deadsalmon` folder, to compare with. 40 tables per row of the result, with new random numbers.

`find_groups` removes factors that all rows share before it compares them. Up to 0.3.0, a noisy row made up much of a factor, so removing it took a piece of that row out
of every other one, and unrelated rows became alike. An AI review found this. 0.4.0 takes that likeness away again. Of two ways to do that, the one that never adds likeness
was chosen after a look at the project's real tables, because the other one gave 3 false alarms in 20 brain tables. So those tables are no independent test of it. The tables
here have new random numbers, but the method was tried on tables of these kinds while it was made.
"""

import os
import sys
import warnings
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"  # before numpy loads: one worker per core is enough

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from compare_versions import load_version  # noqa: E402

import deadsalmon  # noqa: E402

TABLES, SAVED = 40, ROOT / f"results/uneven_noise_{deadsalmon.__version__}.txt"
SIZES = [(60, 200), (60, 2000), (100, 2000), (200, 2000), (200, 500), (400, 100)]


def table(kind, rows, columns, rng, person):
    """Rows of the same person share half of their variance, except in the noise."""
    who = rng.normal(size=(person.max() + 1, columns))[person] if person is not None else 0.0
    share = 0.5 if person is not None else 0.0
    size = np.arange(rows) if person is None else person
    if kind == "counts":  # 2,000 reads per row on average, uneven between rows
        depth = np.exp(rng.normal(0, 0.4, size=rows))[size] * 2000 / columns
        level = np.exp(rng.normal(0, 1.5, size=columns) + 0.5 * share * who)
        counts = rng.poisson(depth[:, None] * level)
        return np.log1p(1e4 * counts / np.maximum(counts.sum(axis=1, keepdims=True), 1))
    noise = rng.normal(size=(rows, columns)) * np.exp(rng.normal(0, float(kind), size=rows))[size][:, None]
    return np.sqrt(share) * who + np.sqrt(1 - share) * noise


def one(folder, kind, rows, columns, seed):
    """For each version: repeats seen in unrelated rows, repeats seen where there are some, and a false warning of one person with two IDs."""
    warnings.simplefilter("ignore")
    found, person = [], np.repeat(np.arange(rows // 4), 4)
    for library in ([load_version(folder)] if folder else []) + [deadsalmon]:
        rng = np.random.default_rng([2042, rows, columns, seed])
        alone, repeated = table(kind, rows, columns, rng, None), table(kind, rows, columns, rng, person)
        level = iter([0.5, 0.49, 0.51])
        result = library.audit(lambda X, y, level=level: next(level), repeated, person % 2, groups=person, chance=0.5, n_null=2)
        found.append([library.find_groups(alone).suspicious, library.find_groups(repeated).suspicious, result.alike_groups > 0])
    return found


def report():
    folder = sys.argv[1] if len(sys.argv) > 1 else None
    versions = ([load_version(folder).__version__] if folder else []) + [deadsalmon.__version__]
    lines = [f"deadsalmon {' / '.join(versions)}, {TABLES} tables per row. Noise: log SD of its size between rows, or counts of uneven depth",
             f"{'noise':>6} {'rows':>5} {'columns':>8} {'false repeats':>14} {'true repeats seen':>18} {'false two IDs':>14}"]
    for kind in ("0", "0.1", "0.3", "1", "counts"):
        for rows, columns in SIZES:
            seen = np.sum(Parallel(4)(delayed(one)(folder, kind, rows, columns, seed) for seed in range(TABLES)), axis=0)
            cells = [" / ".join(map(str, column)) for column in seen.T]
            lines.append(f"{kind:>6} {rows:5} {columns:8} {cells[0]:>14} {cells[1]:>18} {cells[2]:>14}")
            print(lines[-1], flush=True)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    SAVED.write_text(report())
