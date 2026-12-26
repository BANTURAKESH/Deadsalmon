"""Export datasets for compare_bioleak.R and run deadsalmon on exactly the same data.

Usage: python experiments/compare_bioleak.py <dir> [--jobs 6]     then run compare_bioleak.R <dir> ...
       python experiments/compare_bioleak.py summary              both measures for both tools, from the saved results

clean / patient_overlap : first 200 features
selection_leak          : 20 features picked from all 2,000 using every row, before any split
genuine_signal          : 20 features fixed in advance that really do differ, no selection, no leak
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from kill_test import N_SELECTED, cv_auc, make_data, make_pipelines
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import StratifiedGroupKFold

from deadsalmon import audit

RESULTS = Path(__file__).parents[1] / "results"
DATASETS = {"clean": 24, "patient_overlap": 24, "selection_leak": 40, "genuine_signal": 40}
FIRST_SEED = 10_000


def genuine_features(d, seed):
    return make_data(seed, p=N_SELECTED, icc=0.4, signal=0.0).X + 0.85 * d.y[:, None].astype(np.float32)


def run(seed, name, out):
    d = make_data(seed)
    pipelines = make_pipelines(d.patient, seed)
    if name == "genuine_signal":
        X = genuine_features(d, seed)
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=np.random.RandomState(seed))
        pipeline = lambda X, y: cv_auc(X, y, cv.split(X, y, d.patient), select=False)  # noqa: E731
        exported = X
    elif name == "selection_leak":
        X, pipeline = d.X, pipelines[name]
        exported = SelectKBest(f_classif, k=N_SELECTED).fit_transform(d.X, d.y)
    else:
        X, pipeline = d.X[:, :200], pipelines[name]
        exported = X
    exported.astype("<f4").T.tofile(out / f"{seed}_{name}.bin")
    pd.DataFrame({"y": d.y, "patient": d.patient}).to_csv(out / f"{seed}_meta.csv", index=False)
    r = audit(pipeline, X, d.y, groups=d.patient, seed=[seed, 1])
    return dict(seed=seed, pipeline=name, real=r.real_score, null_mean=r.null_scores.mean(), p=r.p_value, flagged=r.flagged)


def summary():
    """One line per case: scores, then how often each tool's p-value and its null scores raise the alarm."""
    ours, bioleak = pd.read_csv(RESULTS / "compare_nullaudit.csv"), pd.read_csv(RESULTS / "compare_bioleak.csv")
    ours = ours.rename(columns={"flagged": "null_above_chance"})
    for case, n in DATASETS.items():
        print(f"{case}, {n} datasets" + (" (NOT LIKE FOR LIKE: bioLeak got the chosen features)" if case == "selection_leak" else ""))
        for tool, table in (("bioLeak", bioleak), ("deadsalmon", ours)):
            rows = table[table.pipeline == case]
            assert len(rows) == n
            print(f"  {tool:10} real {rows.real.mean():.2f}, shuffled {rows.null_mean.mean():.2f}, p <= 0.05 in {(rows.p <= 0.05).sum():2},"
                  f" shuffled scores above chance in {rows.null_above_chance.sum():2}")


if __name__ == "__main__":
    if sys.argv[1:] == ["summary"]:
        sys.exit(summary())
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = Parallel(args.jobs)(
        delayed(run)(FIRST_SEED + i, name, args.out) for name, n in DATASETS.items() for i in range(n)
    )
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "compare_nullaudit.csv", index=False)
    table["significant"] = table.p <= 0.05
    print(table.groupby("pipeline")[["real", "null_mean", "significant", "flagged"]].mean().round(3))
