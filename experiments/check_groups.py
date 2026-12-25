"""How well does `find_groups` recover individuals that no ID reveals? Its settings were fixed on simulated data.

    python experiments/check_groups.py

Each table is tried as agents saw it, then with one random sample per individual, where nothing should be found.
"""

import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]

from agent_tasks import make_real_task, make_task  # noqa: E402

from deadsalmon import find_groups  # noqa: E402

SEEDS = {"simulated": range(800, 806), "voice": range(900, 903), "mouse": range(1000, 1005), "blood": range(1100, 1105)}


def pair_scores(guess, truth):
    """Share of true pairs that were joined, and share of joined pairs that are true."""
    upper = np.triu_indices(len(truth), 1)
    same_guess, same_truth = guess[upper[0]] == guess[upper[1]], truth[upper[0]] == truth[upper[1]]
    both = np.sum(same_guess & same_truth)
    return both / max(same_truth.sum(), 1), both / max(same_guess.sum(), 1)


def main():
    print(f"{'data':10} {'seed':>5} {'linked':>7} {'found':>6} {'joined':>7} {'correct':>8} | one sample each: linked found")
    for name, seeds in SEEDS.items():
        for seed in seeds:
            task = make_task(seed, patient_id="unlabelled") if name == "simulated" else make_real_task(seed, dataset=name)
            X = task.data.drop(columns=["sample_id", "outcome"]).to_numpy(float)
            found = find_groups(X)
            recall, precision = pair_scores(found.groups, task.patient)
            order = np.random.default_rng(seed).permutation(len(X))
            single = find_groups(X[order[np.unique(task.patient[order], return_index=True)[1]]])
            print(f"{name:10} {seed:5} {found.linked:7.2f} {found.suspicious!s:>6} {recall:7.2f} {precision:8.2f} |"
                  f" {single.linked:22.2f} {single.suspicious}")


if __name__ == "__main__":
    main()
