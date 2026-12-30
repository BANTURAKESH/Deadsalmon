"""How often does the short list in the guide show a column that gives the outcome away?

    python experiments/one_column.py [WORKERS]    # about 2 minutes; saves results/one_column_VERSION.txt

Runs the function `alone` exactly as docs/GUIDE.md prints it. 100 tables per line, each with one planted column that alone ranks the individuals with an AUC of 0.98, 0.9 or
0.8 on average where it is filled in, among columns of noise. Counts the tables in which it is among the ten listed. Two lines differ. "Cases at both ends" are that much
further from the middle, so the column's own AUC is about 0.5. "A number to predict" has the correlation that belongs to that AUC with as many cases as controls. No limits were set. An outside critique asked for a check of this
blind spot. Earlier forms of the function had failed on mostly empty columns, on cells such as <0.5 and on a planted
column with gaps, so all are here.
"""

import re
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from deadsalmon import __version__

ROOT = Path(__file__).resolve().parents[1]
SAVED = ROOT / f"results/one_column_{__version__}.txt"
STRENGTHS = (0.98, 0.9, 0.8)
LINES = {  # individuals, rows each, columns, share of cases, what is special
    "plain": (100, 1, 200, 0.5, ""),
    "2,000 columns": (100, 1, 2000, 0.5, ""),
    "40 people, 4 rows each, 2,000 columns": (40, 4, 2000, 0.5, ""),
    "12 people, 2,000 columns": (12, 1, 2000, 0.5, ""),
    "10% cases": (100, 1, 200, 0.1, ""),
    "20 columns filled in for 3 people each": (100, 1, 200, 0.5, "nearly empty"),
    "one cell <0.5 in the column": (100, 1, 200, 0.5, "text cell"),
    "the gaps give it away": (100, 1, 200, 0.5, "gaps"),
    "half of the column is empty": (100, 1, 200, 0.5, "half empty"),
    "half of it is empty, 2,000 columns": (100, 1, 2000, 0.5, "half empty"),
    "a number to predict": (100, 1, 200, 0.5, "number"),
    "20 copies of a real feature at 0.97": (100, 1, 200, 0.5, "copies"),
    "a tenth of the columns real, at 0.8": (100, 1, 200, 0.5, "many real"),
    "cases at both ends": (100, 1, 200, 0.5, "both ends"),
}


def recipe():
    """The function from the guide, and the same with the last line that the guide gives for a number."""
    page = (ROOT / "docs/GUIDE.md").read_text()
    code = re.search(r"(def alone\(.*?nlargest\(10\)\n)", page, flags=re.S)[1]
    last = re.search(r"end the function with `(return ranks.*?)`", page)[1]
    found = {}
    exec(code, {"pd": pd}, found)
    exec(re.sub(r"    case = .*", f"    {last}\n", code, flags=re.S), {"pd": pd}, numbers := {})
    return found["alone"], numbers["alone"]


def listed(job):
    warnings.simplefilter("ignore")
    name, strength, table = job
    people, each, columns, share, special = LINES[name]
    rng = np.random.default_rng([2073, table])
    case = rng.permutation(people) < round(share * people)
    person = np.repeat(np.arange(people), each)

    def ranks_with(auc, count=1):
        return np.sqrt(2) * norm.ppf(auc) * case[:, None] + rng.normal(size=(people, count))

    X = rng.normal(size=(people, columns))
    planted = ranks_with(strength)[:, 0]
    if special == "copies":
        X[:, :20] = ranks_with(0.97) + 0.1 * rng.normal(size=(people, 20))
    if special == "many real":
        X[:, :columns // 10] = ranks_with(0.8, columns // 10)
    if special == "both ends":
        planted = np.where(case, rng.choice([-1, 1], people) * 2 * norm.ppf(strength), 0) + rng.normal(size=people)
    if special == "nearly empty":
        for column in range(20):
            X[rng.permutation(people)[3:], column] = np.nan
    if special == "half empty":
        planted[rng.permutation(people)[: people // 2]] = np.nan
    if special == "gaps":  # missing with this AUC: a share of the cases, and of nobody else
        planted = np.where(case & (rng.random(people) < 2 * strength - 1), np.nan, rng.normal(size=people))
    frame = pd.DataFrame(X[person] + (0.5 * rng.normal(size=(len(person), columns)) if each > 1 else 0)).add_prefix("noise ")
    frame["planted"] = planted[person]
    outcome = pd.Series(case[person])
    if special == "text cell":
        frame["planted"] = frame["planted"].astype(object)
        frame.loc[rng.integers(len(frame)), "planted"] = "<0.5"
    if special == "number":
        apart = norm.ppf(strength) / np.sqrt(2)  # half the distance between cases and controls in the other lines
        outcome = pd.Series(rng.normal(size=people))
        frame["planted"] = (apart * outcome + rng.normal(size=people)) / np.sqrt(1 + apart**2)
    top = recipe()[special == "number"](frame, outcome, person)
    return any(str(column).startswith("planted") for column in top.index)


def report(workers):
    lines = [f"deadsalmon {__version__}. The planted column is among the ten listed, of 100 tables", f"{'AUC of the planted column':40}" + "".join(f"{each:>6}" for each in STRENGTHS)]
    with ProcessPoolExecutor(workers) as pool:
        for name in LINES:
            counts = [sum(pool.map(listed, [(name, strength, table) for table in range(100)], chunksize=5)) for strength in STRENGTHS]
            lines.append(f"{name:40}" + "".join(f"{count:6}" for count in counts))
            print(lines[-1], flush=True)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    SAVED.write_text(report(int(sys.argv[1]) if len(sys.argv) > 1 else 6))
