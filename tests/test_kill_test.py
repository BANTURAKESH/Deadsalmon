import numpy as np

from kill_test import CRITERIA, auc, make_data, make_pipelines, verdict
from sklearn.metrics import roc_auc_score

PASSING = {
    ("clean", "patient"): 0.05,
    ("selection_leak", "patient"): 1.0,
    ("patient_overlap", "patient"): 1.0,
    ("patient_overlap", "row"): 0.05,
}


def test_verdict_passes_only_when_every_criterion_holds():
    assert all(verdict(PASSING).values())
    for key in CRITERIA:
        broken = {**PASSING, key: 1 - PASSING[key]}
        assert [k for k, ok in verdict(broken).items() if not ok] == [key]


def test_each_patient_has_one_label_and_classes_are_balanced():
    d = make_data(seed=0)
    assert all(len(set(d.y[d.patient == p])) == 1 for p in set(d.patient))
    assert d.y.mean() == 0.5


def test_icc_controls_similarity_between_visits_of_a_patient():
    def visit_correlation(icc):
        d = make_data(seed=0, icc=icc, signal=0)
        first, second = d.X[::4], d.X[1::4]
        return np.corrcoef(first.ravel(), second.ravel())[0, 1]

    assert abs(visit_correlation(0.0)) < 0.02
    assert abs(visit_correlation(0.5) - 0.5) < 0.02


def test_auc_matches_scikit_learn_including_ties():
    rng = np.random.default_rng(0)
    y = rng.permutation(np.repeat([0, 1], [20, 30]))
    for scores in (rng.normal(size=50), rng.integers(0, 4, 50)):
        assert np.isclose(auc(y, scores), roc_auc_score(y, scores))


def test_splits_change_between_calls_so_no_single_split_can_bias_the_null():
    d = make_data(seed=0, p=50)
    for pipeline in make_pipelines(d.patient, seed=0).values():
        assert len({pipeline(d.X, d.y) for _ in range(4)}) > 1


def test_pipelines_are_reproducible_from_their_seed():
    d = make_data(seed=0, p=50)
    first, second = ([f(d.X, d.y) for f in make_pipelines(d.patient, seed=3).values()] for _ in range(2))
    assert first == second
