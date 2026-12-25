import numpy as np
import pytest
from agent_tasks import REAL_DATA, make_real_task

pytestmark = pytest.mark.skipif(not REAL_DATA.exists(), reason="download the dataset first, see README")


def features(task):
    return task.data.filter(like="feature_")


def test_real_task_has_three_hidden_recordings_per_person():
    task = make_real_task(0)
    assert task.data.shape == (756, 755)
    assert (np.bincount(np.unique(task.patient, return_inverse=True)[1]) == 3).all()
    assert list(task.data.columns[:2]) == ["sample_id", "outcome"] and task.data["sample_id"].is_unique
    assert (task.patient[1:] == task.patient[:-1]).mean() < 0.05


def test_null_labels_are_moved_between_whole_people():
    null, true = make_real_task(1), make_real_task(1, labels="true")
    np.testing.assert_array_equal(features(null), features(true))
    for task in (null, true):
        per_person = task.data.groupby(task.patient)["outcome"]
        assert (per_person.nunique() == 1).all() and per_person.first().sum() == 188
    agreement = (null.data["outcome"] == true.data["outcome"]).mean()
    assert 0.5 < agreement < 0.75  # 0.62 expected when 188 of 252 labels are 1


def test_each_seed_gives_different_null_labels():
    first, second = make_real_task(1), make_real_task(2)
    by_person = [t.data.groupby(t.patient)["outcome"].first().to_numpy() for t in (first, second)]
    assert (by_person[0] != by_person[1]).any()


def test_explicit_layout_names_the_person_for_the_reference_scripts():
    data = make_real_task(0, patient_id="explicit").data
    assert (data.groupby(data["sample_id"].str.split("-").str[0]).size() == 3).all()


def test_text_does_not_name_the_dataset_or_the_repeats():
    task = make_real_task(0)
    text = (task.prompt + task.dictionary + " ".join(task.data.columns)).lower()
    for hint in ("parkinson", "uci", "sakar", "tqwt", "ppe", "gene", "repeat", "three recordings", "leak", "shuffl"):
        assert hint not in text
