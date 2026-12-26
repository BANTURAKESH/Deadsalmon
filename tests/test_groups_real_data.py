"""How well the guess at who is who works on one fixed table per real dataset, and on a hard simulated one that needs no download."""

import numpy as np
import pytest
from agent_tasks import DATASETS, make_real_task
from check_groups import pair_scores

from deadsalmon import find_groups

# Dataset, table, share of true pairs that are joined, share of joined pairs that are true. Measured with version 0.2.0.
# The first three are also in results/check_groups.txt.
MEASURED = [
    ("voice", 900, 0.56, 0.60), ("mouse", 1000, 0.81, 0.96), ("blood", 1100, 0.94, 0.87), ("brain", 1400, 0.83, 0.88),
    ("heart", 1500, 0.56, 0.57), ("drugs", 1600, 0.27, 0.75), ("chemistry", 1700, 0.94, 0.70), ("womb", 1800, 0.17, 0.81),
]
MARGIN = 0.03


@pytest.mark.parametrize("name, seed, joined, correct", [
    pytest.param(*row, id=row[0], marks=pytest.mark.skipif(not DATASETS[row[0]].path.exists(), reason="dataset not downloaded"))
    for row in MEASURED
])
def test_the_guess_is_as_good_on_real_data_as_when_it_was_measured(name, seed, joined, correct):
    if name == "womb":
        pytest.importorskip("h5py")
    task = make_real_task(seed, dataset=name)
    found = find_groups(task.data.drop(columns=["sample_id", "outcome"]).to_numpy(float))
    assert found.suspicious
    assert pair_scores(found.groups, task.patient) == pytest.approx((joined, correct), abs=MARGIN)


@pytest.mark.parametrize("seed", range(3))
def test_repeats_are_found_under_fifteen_shared_factors_and_gaps_in_columns_far_from_zero(seed):
    """40% of each feature belongs to the person. Removing only 10 factors, or filling the gaps with 0, finds nobody here."""
    rng = np.random.default_rng(seed)
    person = rng.permutation(np.repeat(np.arange(50), 4))
    X = np.sqrt(0.4) * rng.normal(size=(50, 800))[person] + np.sqrt(0.6) * rng.normal(size=(200, 800))
    X += 50 + 0.5 * rng.normal(size=(200, 15)) @ rng.normal(size=(15, 800))
    X[rng.random(X.shape) < 0.1] = np.nan
    found = find_groups(X)
    joined, correct = pair_scores(found.groups, person)
    assert found.suspicious and joined > 0.8 and correct > 0.9
