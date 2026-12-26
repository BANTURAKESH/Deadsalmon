"""If a pipeline keeps the guessed groups together, how much of the leak is left, and can the guess itself show it?

    python experiments/guessed_groups_fix.py

One simple model on two no-signal tables of each real dataset. Its cross-validation splits single rows, guessed groups or true
individuals. Inflation is measured with the true individuals, and once more with the guess that the split was built on.
"""

import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]

FIRST_SEED = {name: 2950 + i for i, name in enumerate(("voice", "mouse", "blood", "brain", "heart", "drugs", "chemistry", "womb"))}


def measure(job):
    from agent_tasks import make_real_task
    from sklearn.feature_selection import SelectKBest
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from deadsalmon import audit, find_groups

    warnings.simplefilter("ignore")
    name, table = job
    task = make_real_task(FIRST_SEED[name] + 100 * table, dataset=name)
    X, y = task.data.drop(columns=["sample_id", "outcome"]).to_numpy(float), task.data["outcome"].to_numpy()
    guess = find_groups(X).groups
    model = make_pipeline(SimpleImputer(), StandardScaler(), SelectKBest(k=50), LogisticRegression(max_iter=500))
    rng = np.random.default_rng(0)

    def inflation(split_by, shuffle_by):
        def pipeline(X, y):
            folds = (StratifiedKFold if split_by is None else StratifiedGroupKFold)(5, shuffle=True, random_state=int(rng.integers(1e9)))
            return cross_val_score(model, X, y, groups=split_by, cv=folds, scoring="roc_auc").mean()

        return round(audit(pipeline, X, y, groups=shuffle_by, n_null=40).inflation, 3)

    return {
        "dataset": name, "table": table,
        "individuals_kept_whole": round(float(np.mean([len(set(guess[task.patient == p])) == 1 for p in np.unique(task.patient)])), 2),
        "split_rows": inflation(None, task.patient), "split_guessed_groups": inflation(guess, task.patient),
        "split_guessed_groups_checked_with_the_guess": inflation(guess, "inferred"), "split_individuals": inflation(task.patient, task.patient),
    }


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        for row in pool.map(measure, product(FIRST_SEED, range(2))):
            print(json.dumps(row), flush=True)
