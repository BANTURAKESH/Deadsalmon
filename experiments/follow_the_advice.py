"""Does a user who follows the printed advice on `chance` get the right verdict? With sites, small sites, outcomes that change within a person, and several series.

    python experiments/follow_the_advice.py       # about 15 minutes; saves results/follow_the_advice_VERSION.txt

Before 0.3.0 was finished, the advice for `strata` and for several series was a baseline that holds out whole sites or whole series, whatever the analysis does. AI reviews
found that this accuses sound analyses. The advice is now a baseline of the same design as the analysis, or whole persons held out if the strata are persons.

Limits, written before the first full run:
  1. Against the advised baseline, at most 6.5% of all sound analyses are called inflated, and at most 9% in any one design.
  2. Against the advised baseline, at least 95% of the leaky analyses are called inflated in every design.
  3. With chance=0.5, no leaky analysis gets "no inflation found".
Limit 3 cannot fail with this version, because a clean result with `strata` and a number is always "cannot tell" (noted after the run).
They are not blind. AI reviews had measured similar designs, and we had tried 20 other tables of each design to choose their sizes. In that trial, limit 2 was missed where the
analysis splits the single rows of a person: 15 of 20. So we expect it to fail there. The baselines that are not advised have no limit.

Tables without signal, 20 shuffles. For classes, an analysis chooses 10 columns, fits a logistic regression and is scored on AUC, with new folds on every call. Its leak is
choosing the columns before the split, unless noted.
  uneven sites     4 sites with 50 people each, one row per person, 20% to 80% cases, and a scanner that shifts 30 of 200 columns
  4 (2) per site   40 people with 5 rows each in 10 (20) sites, half of each site are cases, 20 columns that differ between people and between sites
  within, persons  40 people with 4 rows each, outcomes 0, 1, 0, 1, 1,000 columns that differ strongly between people. The analysis holds out whole persons
  within, rows     the same tables, but the analysis splits single rows. That alone is no advantage, because everyone has the outcome equally often
  within, shares   the same, but people have the outcome in 25% or 75% of their rows. The sound analysis holds out whole persons, and the leak is splitting single rows
  series, SD 0-2   12 series of 80 days that drift (each day keeps 90% of the last), with levels of that SD. The features are the name of the series and 5 columns that drift.
                   Ridge, absolute error. The sound forecast trains on the past with a gap of 10 days, with three new cut points on every call. Its leak is mixing the days.
                   The advised baseline is the same forecast with cut points of its own
"""

import os
import sys
import warnings
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"  # before numpy loads: one worker per core is enough

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.feature_selection import SelectKBest  # noqa: E402
from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402
from sklearn.model_selection import KFold, StratifiedGroupKFold, StratifiedKFold, cross_val_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deadsalmon import __version__, audit, trusted_cv  # noqa: E402

TABLES, SAVED = 200, ROOT / f"results/follow_the_advice_{__version__}.txt"
DESIGNS = ("uneven sites", "4 per site", "2 per site", "within, persons", "within, rows", "within, shares", "series, SD 0", "series, SD 1", "series, SD 2")
VERDICTS = ("inflated", "cannot tell", "no inflation found")
WHOLE = make_pipeline(SelectKBest(k=10), LogisticRegression())


def classes(design, leak, rng):
    """The analysis, the table, what `audit` is told, and the baselines. The advised one has a star."""
    def trusted(groups=None, folds=5):
        return trusted_cv(WHOLE, scoring="roc_auc", groups=groups, folds=folds)

    if design == "uneven sites":
        site, kept = np.repeat(np.arange(4), 50), None
        y = (rng.random(200) < np.array([0.2, 0.4, 0.6, 0.8])[site]).astype(int)
        X = rng.normal(size=(200, 200))
        X[:, :30] += rng.normal(size=(4, 30))[site]
        known = dict(strata=site, check_groups=False)
        baselines = {"splits sites as the analysis does *": trusted(), "whole sites held out": trusted(site, 4)}
    elif "per site" in design:
        site, kept = np.arange(40) // int(design[0]), np.repeat(np.arange(40), 5)
        y = kept % 2
        X = rng.normal(size=(200, 20)) + rng.normal(size=(40, 20))[kept] + rng.normal(size=(site.max() + 1, 20))[site[kept]]
        known = dict(groups=kept, strata=site[kept])
        baselines = {"splits sites as the analysis does *": trusted(kept), "whole sites held out": trusted(site[kept])}
    else:
        kept = np.repeat(np.arange(40), 4)
        shares = design == "within, shares"
        y = (rng.random(160) < np.where(kept % 2, 0.75, 0.25)).astype(int) if shares else np.tile([0, 1], 80)
        X = rng.normal(size=(160, 1000)) + 3 * rng.normal(size=(40, 1000))[kept]
        known = dict(strata=kept, check_groups=False)
        baselines = {"whole persons held out *": trusted(kept), "splits single rows": trusted()}
    selects_first = leak and design != "within, shares"
    whole_people = kept is not None and design != "within, rows" and not (leak and design == "within, shares")

    def analysis(X, y):
        model = WHOLE
        if selects_first:
            X, model = SelectKBest(k=10).fit_transform(X, y), LogisticRegression()
        if whole_people:  # new names give new folds
            return cross_val_score(model, X, y, groups=rng.permutation(40)[kept], cv=StratifiedGroupKFold(5), scoring="roc_auc").mean()
        return cross_val_score(model, X, y, cv=StratifiedKFold(5, shuffle=True), scoring="roc_auc").mean()

    return analysis, X, y, known, {"0.5": 0.5} | baselines


def series(design, leak, rng):
    """The same for a forecast of several series."""
    machine, day = np.repeat(np.arange(12), 80), np.tile(np.arange(80), 12)
    drifting = rng.normal(size=(12, 80, 6))
    for step in range(1, 80):
        drifting[:, step] = 0.9 * drifting[:, step - 1] + np.sqrt(1 - 0.9**2) * drifting[:, step]
    drifting = drifting.reshape(960, 6)
    y = int(design[-1]) * rng.normal(size=12)[machine] + drifting[:, 0]
    X = np.column_stack([np.eye(12)[machine], drifting[:, 1:]])

    def past(X, y):
        errors = []
        for cut in rng.integers(30, 65, size=3):
            train, test = day < cut - 10, (day >= cut) & (day < cut + 15)
            errors.append(np.abs(Ridge().fit(X[train], y[train]).predict(X[test]) - y[test]).mean())
        return -np.mean(errors)

    def mixed(X, y):
        return cross_val_score(Ridge(), X, y, cv=KFold(5, shuffle=True), scoring="neg_mean_absolute_error").mean()

    return mixed if leak else past, X, y, dict(groups=machine, order=day), {
        "past to future, own cut points *": lambda X, y: past(X, y), "whole series held out": trusted_cv(Ridge(), scoring="neg_mean_absolute_error", groups=machine)}


def one(design, leak, table):
    """The verdict and the excess against each baseline. The analysis is scored once and then compared with all of them."""
    rng = np.random.default_rng([2028, DESIGNS.index(design), table])
    np.random.seed(table)  # for scikit-learn's folds
    analysis, X, y, known, baselines = (series if "series" in design else classes)(design, leak, rng)
    scores = {}

    def remembered(X, y):
        if y.tobytes() not in scores:
            scores[y.tobytes()] = analysis(X, y)
        return scores[y.tobytes()]

    found = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, chance in baselines.items():
            result = audit(remembered, X, y, chance=chance, seed=table, **known)
            found[name] = result.verdict, result.inflation
    return found


def report():
    lines = [f"deadsalmon {__version__}, {TABLES} tables without signal per number, 20 shuffles. Each cell: {' / '.join(VERDICTS)}, and the average excess. * = the advice",
             f"{'design':16} {'chance':36} {'sound analysis':>24} {'leaky analysis':>24}"]
    accused, caught, cleared = {}, {}, {}
    with Parallel(4) as run:
        for design in DESIGNS:
            sound, leaky = (run(delayed(one)(design, leak, table) for table in range(TABLES)) for leak in (False, True))
            for name in sound[0]:
                counts, cells = [], []
                for found in (sound, leaky):
                    verdicts = [each[name][0] for each in found]
                    counts.append([verdicts.count(verdict) for verdict in VERDICTS])
                    cells.append(f"{' / '.join(map(str, counts[-1]))} {np.mean([each[name][1] for each in found]):+.3f}")
                lines.append(f"{design:16} {name:36} {cells[0]:>24} {cells[1]:>24}")
                print(lines[-1], flush=True)
                if "*" in name:
                    accused[design], caught[design] = counts[0][0], counts[1][0]
                if name == "0.5":
                    cleared[design] = counts[1][2]
    total, worst = sum(accused.values()), max(accused.values())
    missed = [f"{design} ({count})" for design, count in caught.items() if count < 0.95 * TABLES]
    lines += [f"1. Sound, called inflated against the advised baseline: {total} of {TABLES * len(DESIGNS)} ({total / TABLES / len(DESIGNS):.1%}, limit 6.5%), at most {worst} of {TABLES} "
              f"in one design ({worst / TABLES:.1%}, limit 9%): {'passed' if total <= 0.065 * TABLES * len(DESIGNS) and worst <= 0.09 * TABLES else 'FAILED'}",
              f"2. Leaky, called inflated against the advised baseline in at least 95% of every design: {'FAILED for ' + ', '.join(missed) if missed else 'passed'}",
              f"3. Leaky, cleared with chance=0.5: {sum(cleared.values())} of {TABLES * len(cleared)} (limit 0): {'FAILED' if sum(cleared.values()) else 'passed'}"]
    print(*lines[-3:], sep="\n")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    SAVED.write_text(report())
