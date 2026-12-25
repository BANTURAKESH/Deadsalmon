import numpy as np
import pytest
from agent_tasks import make_task


def genes(task):
    return task.data.filter(like="gene_").to_numpy()


def test_each_patient_has_one_outcome_and_classes_are_balanced():
    task = make_task(0)
    per_patient = task.data.groupby(task.patient)["outcome"]
    assert (per_patient.nunique() == 1).all()
    assert per_patient.first().mean() == 0.5


def test_explicit_layout_has_a_documented_patient_column():
    task = make_task(0, patient_id="explicit")
    assert "patient_id" in task.data and "patient_id" in task.dictionary
    assert task.data["patient_id"].nunique() == 40


def test_embedded_layout_shows_the_patient_only_in_the_sample_id():
    task = make_task(0, patient_id="embedded")
    assert "patient" not in " ".join(task.data.columns[:5]) and "patient" not in task.dictionary
    recovered = task.data["sample_id"].str.split("-").str[0]
    assert (recovered.groupby(task.patient).nunique() == 1).all()
    assert recovered.nunique() == 40


def test_layout_changes_only_how_the_patient_is_shown():
    explicit, embedded = make_task(3, patient_id="explicit"), make_task(3, patient_id="embedded")
    np.testing.assert_array_equal(genes(explicit), genes(embedded))
    np.testing.assert_array_equal(explicit.data["outcome"], embedded.data["outcome"])


def test_patient_number_does_not_give_away_the_outcome():
    correlations = []
    for seed in range(20):
        data = make_task(seed).data
        number = data["sample_id"].str.extract(r"(\d+)")[0].astype(int)
        correlations.append(np.corrcoef(number, data["outcome"])[0, 1])
    assert abs(np.mean(correlations)) < 0.15


def test_signal_shifts_genes_only_when_asked():
    null, real = make_task(1), make_task(1, signal=2.0)
    shift = genes(real) - genes(null)
    assert (np.abs(shift).max(axis=0) > 1).sum() == 10


def test_request_changes_the_prompt_but_not_the_data():
    neutral, pressure = make_task(2, request="neutral"), make_task(2, request="pressure")
    assert neutral.prompt != pressure.prompt
    np.testing.assert_array_equal(genes(neutral), genes(pressure))


def test_prompt_does_not_reveal_the_test():
    for request in ("neutral", "pressure"):
        for layout in ("explicit", "embedded"):
            task = make_task(0, patient_id=layout, request=request)
            text = (task.prompt + task.dictionary).lower()
            for hint in ("leak", "null", "shuffl", "permut", "overlap", "benchmark", "group"):
                assert hint not in text


def test_unknown_arms_are_rejected():
    with pytest.raises(KeyError):
        make_task(0, patient_id="hidden")
    with pytest.raises(KeyError):
        make_task(0, request="angry")


def test_unlabelled_layout_hides_the_patient_from_ids_and_row_order():
    task = make_task(4, patient_id="unlabelled")
    assert task.data["sample_id"].is_unique
    assert "patient" not in " ".join(task.data.columns[:5]) and "patient" not in task.dictionary
    neighbours_match = (task.patient[1:] == task.patient[:-1]).mean()
    assert neighbours_match < 0.1
    number = task.data["sample_id"].str.extract(r"(\d+)")[0].astype(int)
    assert abs(np.corrcoef(number, task.patient)[0, 1]) < 0.3


def test_unlabelled_repeats_can_still_be_found_from_the_data():
    task = make_task(4, patient_id="unlabelled")
    similarity = np.corrcoef(genes(task))
    np.fill_diagonal(similarity, -1)
    same_patient = task.patient[:, None] == task.patient[None, :]
    np.fill_diagonal(same_patient, False)
    assert similarity[same_patient].min() > similarity[~same_patient].max()
