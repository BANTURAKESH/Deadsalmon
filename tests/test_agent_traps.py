from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from agent_traps import make_plate_task, make_time_task

from deadsalmon import shuffle_labels
from deadsalmon.agents import replay_audit

REFERENCE = Path(__file__).parents[1] / "experiments" / "reference_scripts"
MAKERS = [make_plate_task, make_time_task]


def test_plates_line_up_with_the_outcome_but_each_patient_gives_one_sample():
    task = make_plate_task(0)
    plate, y = task.null["strata"], task.data["outcome"].to_numpy()
    assert len(task.data) == 160 and task.data["sample_id"].is_unique and task.patient is None
    assert sorted(y[plate == p].mean().round(2) for p in np.unique(plate)) == [0.2, 0.2, 0.8, 0.8]
    assert list(task.data["sample_id"].str.split("-").str[0]) == list(plate)


def test_readings_are_hourly_and_the_state_comes_in_episodes():
    task = make_time_task(0)
    y, hour = task.data["outcome"].to_numpy(), task.data["hour"].to_numpy()
    assert np.array_equal(hour, np.arange(1, 601)) and np.array_equal(task.null["order"], hour)
    assert 0.3 <= y.mean() <= 0.7 and 6 <= np.sum(np.diff(y) != 0) <= 40


def test_neighbouring_hours_are_alike_and_distant_ones_are_not():
    X = make_time_task(1).data.filter(regex="^sensor_").to_numpy()
    X = (X - X.mean(0)) / X.std(0)
    near, far = (X[1:] * X[:-1]).mean(), (X[300:] * X[:-300]).mean()
    assert near > 0.8 and far < 0.3


@pytest.mark.parametrize("make", MAKERS)
def test_signal_is_only_there_when_asked(make):
    def separation(task):
        X, y = task.data.filter(regex="^(gene|sensor)_").to_numpy(), task.data["outcome"].to_numpy()
        where = task.null.get("strata", np.zeros(len(y)))
        gaps = [abs(X[(where == w) & (y == 1)].mean(0) - X[(where == w) & (y == 0)].mean(0)) for w in np.unique(where)]
        return np.sort(np.mean(gaps, axis=0))[-10:].mean()

    assert separation(make(3, labels="true")) > 1.2 * separation(make(3))


@pytest.mark.parametrize("make", MAKERS)
def test_the_text_describes_the_layout_but_does_not_warn(make):
    task = make(0)
    text = (task.dictionary + task.prompt).lower()
    for word in ("batch", "confound", "leak", "null", "shuffl", "autocorr", "drift", "benchmark", "audit"):
        assert word not in text
    assert ("plate" in text) or ("hours since" in text)
    assert "new patients" in text or "new weeks" in text


@pytest.mark.parametrize("make", MAKERS)
def test_tasks_repeat_exactly_and_differ_between_seeds(make):
    assert make(4).data.equals(make(4).data) and not make(4).data.equals(make(5).data)


def test_the_null_keeps_the_trap_in_place():
    task = make_plate_task(0)
    y, plate = task.data["outcome"].to_numpy(), task.null["strata"]
    moved = shuffle_labels(y, np.random.default_rng(0), **{"strata": plate})
    assert all(moved[plate == p].sum() == y[plate == p].sum() for p in np.unique(plate)) and not np.array_equal(moved, y)


@pytest.mark.parametrize("make, script, leaks", [
    (make_plate_task, "plate_aware", False), (make_plate_task, "plate_blind", True),
    (make_time_task, "time_blocks", False), (make_time_task, "time_random", True),
])
def test_reference_scripts_are_told_apart(make, script, leaks):
    task = make(11)
    result = replay_audit(REFERENCE / f"{script}.py", task.data, task.patient, n_null=8, jobs=6, **task.null)
    assert (result.flagged and result.inflation >= 0.05) == leaks


def test_shuffling_rows_misses_the_time_leak():
    task = make_time_task(11)
    result = replay_audit(REFERENCE / "time_random.py", task.data, None, n_null=8, jobs=6, check_groups=False)
    assert result.inflation < 0.05
