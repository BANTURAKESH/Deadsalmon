"""Kill test: do structured nulls catch leaks that plain row shuffling misses?

The thresholds in CRITERIA were fixed before the first full run and have not changed.
Run 1 used one fixed CV split, which biased the null scores (see diagnose_fixed_split.py).
Splits now change on every call, and the datasets use fresh seeds.
Usage: python experiments/kill_test.py [--datasets 200] [--jobs 6]
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import binomtest, rankdata
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deadsalmon import __version__, audit  # noqa: E402

N_NULL = 20
N_SELECTED = 20

# (pipeline, null): (direction, threshold on the share of datasets flagged)
CRITERIA = {
    ("clean", "patient"): ("at most", 0.10),
    ("selection_leak", "patient"): ("at least", 0.80),
    ("patient_overlap", "patient"): ("at least", 0.80),
    ("patient_overlap", "row"): ("at most", 0.10),
}


def verdict(flag_rate):
    return {
        key: flag_rate[key] <= limit if direction == "at most" else flag_rate[key] >= limit
        for key, (direction, limit) in CRITERIA.items()
    }


def make_data(seed, n_patients=40, visits=4, p=2000, icc=0.4, signal=0.5, batch_shift=0.0):
    """Repeated visits per patient, far more features than rows.

    icc: share of feature variance that is stable within a patient.
    signal: label shift, in SDs, on the first 10 features.
    batch_shift: shift on features 10-59 in batch 1, where 80% of cases sit.
    """
    rng = np.random.default_rng(seed)
    half = n_patients // 2
    label = np.repeat([0, 1], half)
    batch = np.where(np.tile(np.arange(half) < 0.8 * half, 2), label, 1 - label)
    X = np.sqrt(icc) * rng.standard_normal((n_patients, p))
    X[:, :10] += signal * label[:, None]
    X[:, 10:60] += batch_shift * batch[:, None]
    patient = np.repeat(np.arange(n_patients), visits)
    X = X[patient] + np.sqrt(1 - icc) * rng.standard_normal((len(patient), p))
    return SimpleNamespace(X=X.astype(np.float32), y=label[patient], patient=patient, batch=batch[patient])


def auc(y, scores):
    """Same value as sklearn's roc_auc_score, without its per-call overhead."""
    n_pos = y.sum()
    return (rankdata(scores)[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * (len(y) - n_pos))


def cv_auc(X, y, splits, select):
    steps = [SelectKBest(f_classif, k=N_SELECTED)] if select else []
    model = make_pipeline(*steps, StandardScaler(), LogisticRegression())
    return np.mean(
        [
            auc(y[test], model.fit(X[train], y[train]).decision_function(X[test]))
            for train, test in splits
        ]
    )


def make_pipelines(patient, seed):
    rng = np.random.RandomState(seed)
    by_patient = StratifiedGroupKFold(5, shuffle=True, random_state=rng)
    by_row = StratifiedKFold(5, shuffle=True, random_state=rng)

    def clean(X, y):
        return cv_auc(X, y, by_patient.split(X, y, patient), select=True)

    def selection_leak(X, y):
        X = SelectKBest(f_classif, k=N_SELECTED).fit_transform(X, y)
        return cv_auc(X, y, by_patient.split(X, y, patient), select=False)

    def patient_overlap(X, y):
        return cv_auc(X, y, by_row.split(X, y), select=True)

    return {"clean": clean, "selection_leak": selection_leak, "patient_overlap": patient_overlap}


def run_one(experiment, setting, pipeline, null, seed, data_args, label_column=False):
    d = make_data(seed, **data_args)
    noise = np.random.default_rng(seed).normal(0, 0.05, len(d.y))
    X = np.c_[d.X, d.y + noise] if label_column else d.X
    result = audit(
        make_pipelines(d.patient, seed)[pipeline],
        X,
        d.y,
        chance=0.5,
        groups=None if null == "row" else d.patient,
        strata=d.batch if null == "patient within batch" else None,
        n_null=N_NULL,
        seed=[seed, 1],
    )
    return dict(
        experiment=experiment, setting=setting, pipeline=pipeline, null=null, seed=seed,
        real=result.real_score, null_mean=float(result.null_scores.mean()),
        flagged=result.flagged, verdict=getattr(result, "verdict", None),  # 0.0.1 has none
        significant=result.p_value <= 0.05,
    )


def build_tasks(n):
    """Full replication for the cells that decide the verdict, less for the rest."""
    tasks = [("main", "", pipe, null, seed, {}) for pipe, null in CRITERIA for seed in range(10_000, 10_000 + n)]
    few = range(11_000, 11_000 + max(n // 5, 2))
    tasks += [("main", "", pipe, "row", s, {}) for pipe in ("clean", "selection_leak") for s in few]
    for icc in (0.01, 0.03, 0.1, 0.2):
        tasks += [("weak overlap", f"icc={icc}", "patient_overlap", "patient", s, {"icc": icc}) for s in few]
    for p in (25, 50, 100, 400):
        tasks += [("weak selection", f"p={p}", "selection_leak", "patient", s, {"p": p}) for s in few]
    some = range(12_000, 12_000 + max(n // 2, 2))
    batch_only = {"signal": 0.0, "batch_shift": 1.0}
    for null in ("patient", "patient within batch"):
        tasks += [("batch only", "", "clean", null, s, batch_only) for s in some]
    tasks += [("label hidden in a feature", "", "clean", "patient", s, {}, True) for s in few]
    return tasks


def summarize(rows):
    cells = defaultdict(list)
    for r in rows:
        cells[r["experiment"], r["setting"], r["pipeline"], r["null"]].append(r)
    summary = []
    for (experiment, setting, pipeline, null), rs in cells.items():
        k, n = sum(r["flagged"] for r in rs), len(rs)
        ci = binomtest(k, n).proportion_ci(method="wilson")
        summary.append(
            dict(
                experiment=experiment, setting=setting, pipeline=pipeline, null=null, datasets=n,
                real=np.mean([r["real"] for r in rs]), null_mean=np.mean([r["null_mean"] for r in rs]),
                flag_rate=k / n, flag_low=ci.low, flag_high=ci.high,
                significant_rate=np.mean([r["significant"] for r in rs]),
            )
        )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", type=int, default=200)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / f"kill_test_{__version__}.json")
    args = parser.parse_args()

    start = time.time()
    tasks = build_tasks(args.datasets)
    rows = Parallel(n_jobs=args.jobs)(delayed(run_one)(*t) for t in tasks)
    summary = summarize(rows)

    print(f"{'experiment':26}{'setting':10}{'pipeline':17}{'null':22}{'n':>4}{'real':>7}{'null':>7}{'flagged':>9}  {'95% CI':15}{'p<=.05':>6}")
    for s in summary:
        print(
            f"{s['experiment']:26}{s['setting']:10}{s['pipeline']:17}{s['null']:22}{s['datasets']:4}"
            f"{s['real']:7.3f}{s['null_mean']:7.3f}{s['flag_rate']:9.1%}  "
            + f"{s['flag_low']:.1%}-{s['flag_high']:.1%}".ljust(15) + f"{s['significant_rate']:6.0%}"
        )
    rates = {(s["pipeline"], s["null"]): s["flag_rate"] for s in summary if s["experiment"] == "main"}
    checks = verdict(rates)
    print()
    for key, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'}  {key[0]} / {key[1]} null: flagged {rates[key]:.1%}, needs {CRITERIA[key][0]} {CRITERIA[key][1]:.0%}")
    print("VERDICT:", "continue" if all(checks.values()) else "kill the idea", f"({time.time() - start:.0f}s, {len(tasks)} audits)")

    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1, default=float))


if __name__ == "__main__":
    main()
