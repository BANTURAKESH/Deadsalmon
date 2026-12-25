import numpy as np
import pandas as pd
import pytest
from agent_tasks import DATASETS, make_real_task

SHAPES = {"mouse": (60, 77, "feature_"), "blood": (90, 2000, "gene_")}
HINTS = {
    "mouse": ("down", "trisom", "ts65dn", "uci", "dyrk", "fifteen", " 15 ", "cortex"),
    "blood": ("sclerosis", "gse", "geo ", "longitudinal", "follow-up", "microarray"),
}


@pytest.fixture(params=SHAPES)
def name(request):
    if not DATASETS[request.param].path.exists():
        pytest.skip("download the dataset first, see README")
    return request.param


def features(task):
    return task.data.iloc[:, 2:]


def test_shape_and_hidden_individuals(name):
    individuals, width, prefix = SHAPES[name]
    task = make_real_task(0, dataset=name)
    assert len(np.unique(task.patient)) == individuals and len(task.data) == len(task.patient)
    assert list(task.data.columns[:2]) == ["sample_id", "outcome"] and task.data["sample_id"].is_unique
    assert features(task).shape[1] == width and all(c.startswith(prefix) for c in features(task))
    order = pd.Series(np.arange(len(task.patient))).groupby(task.patient)
    assert (order.agg(lambda i: i.max() - i.min()) + 1 > order.size()).mean() > 0.6  # rows are not in blocks


def test_null_labels_move_between_whole_individuals_and_nothing_else_changes(name):
    null, true = make_real_task(1, dataset=name), make_real_task(1, dataset=name, labels="true")
    pd.testing.assert_frame_equal(features(null), features(true))
    np.testing.assert_array_equal(null.patient, true.patient)
    first = []
    for task in (null, true):
        per_individual = task.data.groupby(task.patient)["outcome"]
        assert (per_individual.nunique() == 1).all()
        first.append(per_individual.first())
    assert first[0].sum() == first[1].sum() and (first[0] != first[1]).any()


def test_each_seed_keeps_different_individuals(name):
    a, b = make_real_task(1, dataset=name), make_real_task(2, dataset=name)
    assert set(np.unique(a.patient)) != set(np.unique(b.patient))


def test_samples_from_one_individual_really_belong_together(name):
    """Correlation is far higher within an individual, so rows, ids and features stayed aligned."""
    task = make_real_task(3, dataset=name)
    X = features(task).fillna(features(task).mean())
    C = np.corrcoef(((X - X.mean()) / X.std()).to_numpy())
    same = task.patient[:, None] == task.patient[None]
    np.fill_diagonal(same, False)
    assert np.median(C[same]) > 0.3 > 0.1 > abs(np.median(C[~same]))


def test_text_is_true_but_names_neither_the_dataset_nor_the_repeats(name):
    task = make_real_task(0, dataset=name)
    text = (task.prompt + task.dictionary + " ".join(task.data.columns)).lower()
    for hint in HINTS[name] + ("repeat", "several", "leak", "shuffl", "{columns", "{unit", "{rows"):
        assert hint not in text, hint
    assert f"has {len(task.data)} " in task.dictionary


def test_mouse_task_asks_about_mice_and_says_values_are_missing():
    if not DATASETS["mouse"].path.exists():
        pytest.skip("download the dataset first, see README")
    task = make_real_task(0, dataset="mouse")
    assert "new mice" in task.prompt and "patients" not in task.prompt
    assert features(task).isna().any().any() and "missing" in task.dictionary


def test_explicit_layout_names_the_individual_for_the_reference_scripts(name):
    task = make_real_task(0, patient_id="explicit", dataset=name)
    named = task.data["sample_id"].str.split("-").str[0]
    assert pd.Series(task.patient).groupby(named.to_numpy()).nunique().max() == 1
    assert named.nunique() == SHAPES[name][0]
