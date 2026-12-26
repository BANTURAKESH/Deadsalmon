"""Is `find_groups` better than simpler ways to find repeat samples?

    python experiments/compare_groups.py [WORKERS]

The simpler ways join rows whose correlation passes a limit, which is also what DBSCAN does when two points are
enough for a cluster. "Best limit" and "best cut" (average-linkage clustering) are chosen for each table using the
true individuals, so nobody could use them in practice: they show how far the simpler ways can get.

"Removed" means that 10 factors shared by all rows are taken out first, as `find_groups` also does (it tries 5, 10, 20 and 40).
Tables with fewer than 41 rows get a quarter of their rows instead, rounded down to stay below it.

Tables are tried as agents saw them, and then with one sample per individual, where nothing should be found. The voice
data are one table, because every seed gives the same rows. The first two seeds of brain, heart, drugs, chemistry and womb,
and all of mouse and blood, are tables of the benchmark.
"""

import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]

from agent_tasks import make_real_task, make_task  # noqa: E402
from check_groups import pair_scores  # noqa: E402

from deadsalmon import __version__, find_groups  # noqa: E402
from deadsalmon.groups import GroupCheck, _numbers  # noqa: E402

SEEDS = {"simulated": range(800, 806), "voice": [900]} | {
    name: range(first, first + 5) for name, first in
    (("mouse", 1000), ("blood", 1100), ("brain", 1400), ("heart", 1500), ("drugs", 1600), ("chemistry", 1700), ("womb", 1800))
}
LIMITS = np.arange(0.01, 1.0, 0.01)


def correlation(X, remove=0):
    """Correlation between rows after standardising each column and removing the strongest shared factors."""
    values = _numbers(X)
    values = (values - values.mean(axis=0)) / values.std(axis=0)
    k = min(remove, (min(values.shape) - 1) // 4)
    left, size, right = np.linalg.svd(values, full_matrices=False)
    return np.corrcoef(values - (left[:, :k] * size[:k]) @ right[:k])


def join_above(similarity, limit):
    similar = similarity > limit
    np.fill_diagonal(similar, False)
    return GroupCheck(connected_components(similar)[1], float(similar.any(axis=1).mean()))


def f1(groups, truth):
    recall, precision = pair_scores(groups, truth)
    return 2 * recall * precision / max(recall + precision, 1e-9)


def best_limit(similarity, truth):
    return max((join_above(similarity, limit).groups for limit in LIMITS), key=lambda groups: f1(groups, truth))


def best_cut(similarity, truth):
    distance = 1 - similarity
    np.fill_diagonal(distance, 0)
    tree = linkage(squareform((distance + distance.T) / 2, checks=False), "average")
    return max((fcluster(tree, 1 - limit, "distance") for limit in LIMITS), key=lambda groups: f1(groups, truth))


def try_table(name, seed):
    task = make_task(seed, patient_id="unlabelled") if name == "simulated" else make_real_task(seed, dataset=name)
    X, truth = task.data.drop(columns=["sample_id", "outcome"]).to_numpy(float), task.patient
    order = np.random.default_rng(seed).permutation(len(X))
    single = X[order[np.unique(truth[order], return_index=True)[1]]]
    found = {"find_groups": (find_groups(X), find_groups(single))}
    tuned = {}
    for note, remove in (("", 0), ("removed, ", 10)):
        many, one = correlation(X, remove), correlation(single, remove)
        found |= {f"{note}limit {limit}": (join_above(many, limit), join_above(one, limit)) for limit in (0.3, 0.5, 0.7, 0.9)}
        tuned |= {f"{note}best limit": best_limit(many, truth), f"{note}best cut": best_cut(many, truth)}
    rows = {way: (check.suspicious, alarm.suspicious, check.groups) for way, (check, alarm) in found.items()}
    rows |= {way: (None, None, groups) for way, groups in tuned.items()}
    return name, {
        way: (hit, alarm, *pair_scores(groups, truth), f1(groups, truth)) for way, (hit, alarm, groups) in rows.items()
    }


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    tables = Parallel(n_jobs=workers)(delayed(try_table)(name, seed) for name, seeds in SEEDS.items() for seed in seeds)
    print(f"deadsalmon {__version__}")
    print(f"{'data':10} {'method':19} {'tables':>6} {'found':>6} {'false alarms':>13} {'joined':>7} {'correct':>8} {'F1':>5}")
    for name in SEEDS:
        chosen = [ways for table, ways in tables if table == name]
        for way in chosen[0]:
            hits, alarms, recall, precision, score = zip(*(ways[way] for ways in chosen))
            hits, alarms = ("-" if counts[0] is None else sum(counts) for counts in (hits, alarms))
            print(f"{name:10} {way:19} {len(chosen):6} {hits:>6} {alarms:>13} {np.mean(recall):7.2f}"
                  f" {np.mean(precision):8.2f} {np.mean(score):5.2f}")


if __name__ == "__main__":
    main()
