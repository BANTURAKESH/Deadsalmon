"""Is `find_groups` better than simpler ways to find repeat samples?

    python experiments/compare_groups.py

The simpler ways join rows whose correlation passes a limit, which is also what DBSCAN does when two points are
enough for a cluster. "Best limit" and "best cut" (average-linkage clustering) are chosen for each table using the
true individuals, so nobody could use them in practice: they show how far the simpler ways can get.

Tables are those of check_groups.py, tried as agents saw them and then with one sample per individual, where nothing
should be found.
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
from check_groups import SEEDS, pair_scores  # noqa: E402

from deadsalmon import find_groups  # noqa: E402
from deadsalmon.groups import GroupCheck, _numbers  # noqa: E402

LIMITS = np.arange(0.01, 1.0, 0.01)


def correlation(X):
    """Correlation between rows after standardising each column."""
    values = _numbers(X)
    return np.corrcoef((values - values.mean(axis=0)) / values.std(axis=0))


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
    many, one = correlation(X), correlation(single)
    found = {"find_groups": (find_groups(X), find_groups(single))}
    found |= {f"limit {limit}": (join_above(many, limit), join_above(one, limit)) for limit in (0.5, 0.7, 0.9)}
    rows = {way: (check.suspicious, alarm.suspicious, check.groups) for way, (check, alarm) in found.items()}
    rows |= {"best limit": (None, None, best_limit(many, truth)), "best cut": (None, None, best_cut(many, truth))}
    return name, {
        way: (hit, alarm, *pair_scores(groups, truth), f1(groups, truth)) for way, (hit, alarm, groups) in rows.items()
    }


def main():
    tables = Parallel(n_jobs=4)(delayed(try_table)(name, seed) for name, seeds in SEEDS.items() for seed in seeds)
    print(f"{'data':10} {'method':12} {'tables':>6} {'found':>6} {'false alarms':>13} {'joined':>7} {'correct':>8} {'F1':>5}")
    for name in SEEDS:
        chosen = [ways for table, ways in tables if table == name]
        for way in chosen[0]:
            hits, alarms, recall, precision, score = zip(*(ways[way] for ways in chosen))
            hits, alarms = ("-" if counts[0] is None else sum(counts) for counts in (hits, alarms))
            print(f"{name:10} {way:12} {len(chosen):6} {hits:>6} {alarms:>13} {np.mean(recall):7.2f}"
                  f" {np.mean(precision):8.2f} {np.mean(score):5.2f}")


if __name__ == "__main__":
    main()
