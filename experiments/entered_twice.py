"""Some people are in the table twice, and the user says that every row is another person. How often is the analysis cleared?

    python experiments/entered_twice.py    # about 8 minutes; saves results/entered_twice_VERSION.txt

100 tables without signal per line, or 20 of the largest: some people are there once more at the end, with the same outcome. A model of the 3 nearest neighbours, 5 folds
that split single rows and are new on every call, 20 shuffles. "0.4.0" is the answer with groups=np.arange(len(y)) and check_groups=False, which counts no copies, as
check_groups=False alone did before 0.5.0. No limits were set: a review had found this, and this measures it.

The first three kinds have 20 features. "large" is the same as "measured" with 6,000 people. "answers as text" are 12 questions of 4 answers beside 4 numbers that all pupils of a school
share. "text ID" and "row number" are "measured" with one more column, which gives the second entry another name and which the analysis leaves out. In "failed samples", 8 people have
zeros for every measurement, and sex as text. "yes and no" are 14 questions with a column for each answer. "clinical" has age, sex, BMI, blood pressure and 10 diagnoses. "rare diagnoses" has 5 measured values and 40 diagnoses that 5% have.
"""

import os
import sys
import warnings
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"  # before numpy loads: one worker per core is enough

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.compose import make_column_selector, make_column_transformer  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_score  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deadsalmon import __version__, audit  # noqa: E402

TABLES, SAVED = 100, ROOT / f"results/entered_twice_{__version__}.txt"


def pupils(rng, people):
    school = pd.DataFrame(rng.normal(size=(12, 4))[np.arange(people) % 12])
    return pd.concat([school, pd.DataFrame(rng.choice(["never", "rarely", "often", "always"], (people, 12)))], axis=1).set_axis([f"c{i}" for i in range(16)], axis=1)


def clinical(rng, people):
    return np.column_stack([rng.integers(18, 90, people), rng.integers(0, 2, people), rng.normal(27, 5, people).round(1), rng.normal(130, 18, people).round(), rng.random((people, 10)) < 0.15])


def failed(rng, people):
    values = rng.normal(size=(people, 20))
    values[-8:] = 0
    return pd.DataFrame(values).assign(sex=rng.choice(["f", "m"], people))


def yes_and_no(rng, people):
    yes = rng.integers(0, 2, (people, 14)).astype(float)
    return np.hstack([yes, 1 - yes])


KINDS = {  # how many tables, how many people, and how many of them are entered twice in each line
    "measured": (TABLES, 120, (0, 6, 30), lambda rng, people: rng.normal(size=(people, 20))),
    "rounded to 0.1": (TABLES, 120, (0, 6, 30), lambda rng, people: rng.normal(size=(people, 20)).round(1)),
    "0 to 3": (TABLES, 120, (0, 6, 30), lambda rng, people: np.clip(rng.normal(size=(people, 20)).round() + 1, 0, 3)),
    "large": (20, 6000, (0, 300), lambda rng, people: rng.normal(size=(people, 20))),
    "answers as text": (TABLES, 120, (0, 30), pupils),
    "text ID": (TABLES, 120, (0, 30), lambda rng, people: rng.normal(size=(people, 20))),
    "row number": (TABLES, 120, (0, 30), lambda rng, people: rng.normal(size=(people, 20))),
    "failed samples": (TABLES, 120, (0, 30), failed),
    "yes and no": (TABLES, 200, (0, 50), yes_and_no),
    "clinical": (TABLES, 200, (0, 50), clinical),
    "rare diagnoses": (TABLES, 200, (0, 50), lambda rng, people: np.hstack([rng.normal(size=(people, 5)), rng.random((people, 40)) < 0.05]))}
MODEL = make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown="ignore", sparse_output=False), make_column_selector(dtype_include=object)), remainder=StandardScaler()), KNeighborsClassifier(3))


def one(kind, copied, table):
    warnings.simplefilter("ignore")
    rng = np.random.default_rng([2051, copied, table])
    _, people, _, make = KINDS[kind]
    X, y = pd.DataFrame(make(rng, people)), rng.permutation(people) % 2
    X, y = pd.concat([X, X[:copied]], ignore_index=True), np.r_[y, y[:copied]]
    if kind in ("text ID", "row number"):
        X["name"] = [f"P{i}" for i in range(len(y))] if kind == "text ID" else np.arange(len(y)) + 1

    def analysis(X, y):
        folds = StratifiedKFold(5, shuffle=True, random_state=int(rng.integers(2**31)))
        X = X.drop(columns="name", errors="ignore").rename(columns=str)
        return cross_val_score(MODEL, X, y, cv=folds, scoring="roc_auc").mean()

    before, now = (audit(analysis, X, y, chance=0.5, seed=table, check_groups=False, **named) for named in ({"groups": np.arange(len(y))}, {}))
    return [now.real_score, before.verdict == "no inflation found", now.verdict == "no inflation found", now.verdict == "cannot tell", now.shared_copies > 0]


def report():
    lines = [f"deadsalmon {__version__}, tables without signal, check_groups=False",
             f"{'values':15} {'tables':>6} {'people':>6} {'entered twice':>13} {'real AUC':>9} {'cleared by 0.4.0':>17} {'cleared now':>12} {'cannot tell now':>16} {'copies noticed':>15}"]
    for kind, (tables, people, twice, _) in KINDS.items():
        for copied in twice:
            auc, before, cleared, unclear, noticed = np.sum(Parallel(int(sys.argv[1]) if len(sys.argv) > 1 else 6)(delayed(one)(kind, copied, table) for table in range(tables)), axis=0)
            lines.append(f"{kind:15} {tables:6} {people:6} {copied:13} {auc / tables:9.3f} {before:17.0f} {cleared:12.0f} {unclear:16.0f} {noticed:15.0f}")
            print(lines[-1], flush=True)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    SAVED.write_text(report())
