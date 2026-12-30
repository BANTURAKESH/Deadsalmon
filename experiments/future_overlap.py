"""The leak that only `audit` with `order` sees, once more with the current code. The first run of this table is in future_labels.txt.

    python experiments/future_overlap.py       # under a minute; saves results/future_overlap_VERSION.txt

The tables and the forecast are those of `overlap` in future_labels.py: the outcome covers the next 10 steps, and the forecast is refitted at every step.
"""

import numpy as np
from future_labels import ROOT, overlap  # first, because it limits the threads and finds the library
from joblib import Parallel, delayed

from deadsalmon import __version__

TABLES, SAVED = 100, ROOT / f"results/future_overlap_{__version__}.txt"


def report():
    lines = [f"deadsalmon {__version__}, {TABLES} tables without signal per row, 20 shuffles", f"{'memory':>6} {'gap':>4} {'check_future':>13} {'audit, order':>13} {'true excess':>12}"]
    for memory in (0.9, 0.98):
        for gap in (10, 0):
            accused, excess, extra = np.sum(Parallel(4)(delayed(overlap)(memory, gap, table) for table in range(TABLES)), axis=0)
            lines.append(f"{memory:6} {gap:4} {accused:13.0f} {excess:13.0f} {extra / TABLES:+12.2f}")
            print(lines[-1], flush=True)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    SAVED.write_text(report())
