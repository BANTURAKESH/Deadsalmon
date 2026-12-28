"""Problems that an audit of the public repository found on 2026-12-27: wrong verdicts first, then answers that did not help."""

import json
import os
import subprocess
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.linear_model import LogisticRegression, Ridge, RidgeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, LeaveOneGroupOut, StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from deadsalmon import AuditResult, audit, check_future, cli, find_groups, trusted_cv
from deadsalmon.agents import ReplayError, replay_audit
from deadsalmon.testing import assert_not_inflated

PERSON = np.repeat(np.arange(24), 2)
SICK = PERSON % 2


def noise(n=48, columns=12, seed=0):
    return np.random.default_rng(seed).normal(size=(n, columns))


def result(null=0.5, real=0.5, chance=0.5, spread=0.01, **settings):
    level = iter([real, *(null + spread * np.tile([-1, 1], 10))])
    settings = {"check_groups": False} | settings
    return audit(lambda X, y: next(level), noise(), SICK, chance=chance, **settings)


# An AUC that pools the predictions of all folds


def left_out(X, y):
    guess = cross_val_predict(LogisticRegression(), X, y, groups=PERSON, cv=LeaveOneGroupOut(), method="predict_proba")[:, 1]
    return roc_auc_score(y, guess)


def test_a_pooled_baseline_scores_as_leaving_one_person_out_does():
    trusted = trusted_cv(LogisticRegression(), scoring="roc_auc", groups=PERSON, folds=24, pooled=True)
    assert trusted(noise(), SICK) == pytest.approx(left_out(noise(), SICK))


def test_a_pooled_baseline_finds_a_leak_that_a_fixed_level_of_one_half_hides():
    X = noise(columns=20)

    def leaky(X, y):
        strength = abs((X - X.mean(axis=0)).T @ (y - y.mean())) / X.std(axis=0)
        return left_out(X[:, np.argsort(strength)[7:]], y)

    trusted = trusted_cv(LogisticRegression(), scoring="roc_auc", groups=PERSON, folds=24, pooled=True)
    assert audit(leaky, X, SICK, groups=PERSON, chance=0.5).verdict != "inflated"
    assert audit(leaky, X, SICK, groups=PERSON, chance=trusted).verdict == "inflated"
    assert audit(left_out, X, SICK, groups=PERSON, chance=trusted).verdict == "no inflation found"


def test_a_pooled_baseline_scores_regression_too():
    X, y = noise(60), np.random.default_rng(1).normal(size=60)
    trusted = trusted_cv(Ridge(), scoring="neg_mean_absolute_error", folds=6, pooled=True)
    assert -2 < trusted(X, y) < 0


def test_a_clean_result_against_one_half_says_what_a_pooled_auc_needs():
    assert "pooled=True" in str(result(groups=PERSON))


def test_a_baseline_whose_fold_has_one_class_says_that_pooling_helps():
    trusted = trusted_cv(LogisticRegression(), scoring="roc_auc", groups=PERSON, folds=24)
    with pytest.raises(ValueError, match="pooled=True"):
        trusted(noise(), SICK)


# Advice that made sound analyses look inflated


def test_the_advice_on_a_time_series_asks_for_the_same_gap():
    said = str(result(0.8, order=np.arange(48)))
    assert "same gap as your analysis" in said and "leaves a gap" not in said


def table(rows=60):
    X = pd.DataFrame(noise(rows, 4), columns=list("abcd"))
    return X.assign(outcome=np.arange(rows) % 2)


def test_the_audited_table_cannot_lie_beside_the_script(tmp_path):
    data, script = table(), tmp_path / "s.py"
    script.write_text("")
    data.to_csv(tmp_path / "data.csv", index=False)
    data.sample(frac=1, random_state=0)[["outcome", "b"]].to_csv(tmp_path / "other.csv", index=False)
    for name in ("data.csv", "other.csv"):
        with pytest.raises(ReplayError, match="holds the real outcomes"):
            replay_audit(script, data, n_null=2, sandbox=False, beside=[tmp_path / name])


@pytest.mark.parametrize("labels", [["1", "0"], ["TRUE", "FALSE"], ["1.00", "0.00"]])
@pytest.mark.parametrize("columns", [["outcome"], ["a", "outcome"]])
def test_a_file_of_outcomes_is_recognised_however_they_are_written(tmp_path, labels, columns):
    script, file = tmp_path / "s.py", tmp_path / "labels.csv"
    script.write_text("")
    table().assign(outcome=[labels[i % 2] for i in range(60)])[columns].to_csv(file, index=False)
    data = table().assign(outcome=pd.read_csv(file)["outcome"])
    with pytest.raises(ReplayError, match="holds the real outcomes"):
        replay_audit(script, data, n_null=2, sandbox=False, beside=[file])


@pytest.mark.parametrize("other", [
    lambda data: data.assign(outcome=data["outcome"].astype(float)),
    lambda data: pd.concat([data, data.head(3).assign(outcome=np.nan)]),
    lambda data: pd.DataFrame({"person": np.arange(20), "outcome": data["outcome"][::3]}),
], ids=["1.0 and not 1", "more rows, without an outcome", "one line per person"])
def test_other_files_with_the_real_outcomes_are_recognised(tmp_path, other):
    script, file = tmp_path / "s.py", tmp_path / "raw.csv"
    script.write_text("")
    data = table().assign(outcome=np.repeat(np.arange(20) % 2, 3))
    other(data).to_csv(file, index=False)
    with pytest.raises(ReplayError, match="holds the real outcomes"):
        replay_audit(script, data, groups=np.repeat(np.arange(20), 3), n_null=2, sandbox=False, beside=[file])


def test_another_table_may_lie_beside_the_script(tmp_path):
    script = tmp_path / "s.py"
    script.write_text("import json, sys\nopen('names.csv').read()\njson.dump({'auc': 0.5}, open(sys.argv[2], 'w'))")
    (tmp_path / "names.csv").write_text("gene,outcome\nx,good\n")
    assert replay_audit(script, table(), n_null=2, sandbox=False, beside=[tmp_path / "names.csv"]).real_score == 0.5


# Repeats that are not there, and folds


@pytest.mark.parametrize("rows", [60, 100, 200])
def test_unrelated_rows_with_uneven_noise_are_not_repeats(rows):
    rng = np.random.default_rng(rows)
    X = rng.normal(size=(rows, 2000)) * np.exp(rng.normal(0, 0.3, size=(rows, 1)))
    assert not find_groups(X).suspicious


def test_people_with_uneven_noise_do_not_look_like_one_person_with_two_ids():
    rng = np.random.default_rng(0)
    person = np.repeat(np.arange(50), 4)
    X = rng.normal(size=(200, 2000)) * np.exp(rng.normal(0, 0.3, size=50))[person][:, None]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        level = iter([0.5, *(0.5 + 0.01 * np.tile([-1, 1], 10))])
        assert audit(lambda X, y: next(level), X, person % 2, groups=person, chance=0.5).alike_groups == 0


def test_trusted_folds_are_balanced_when_the_first_visit_never_has_the_outcome():
    person, visit = np.repeat(np.arange(30), 5), np.tile(np.arange(5), 30)
    rng, shares = np.random.default_rng(0), []
    for _ in range(40):
        y = np.zeros(150, dtype=int)
        y[rng.choice(np.flatnonzero(visit > 0), 21, replace=False)] = 1
        fold = trusted_cv(LogisticRegression(), scoring="roc_auc", groups=person)._folds(y, True)
        shares += [y[fold == i].sum() for i in range(5)]
    assert min(shares) >= 1 and np.std(shares) < 1.2  # 4.2 cases in a fold on average


def test_two_large_groups_can_still_share_a_trusted_fold():
    person = np.r_[np.repeat(np.arange(5), 20), np.arange(5, 45)]
    rng, together = np.random.default_rng(0), 0
    for _ in range(60):
        y = rng.permutation(45)[person] % 2
        fold = trusted_cv(LogisticRegression(), scoring="roc_auc", groups=person)._folds(y, True)
        together += len({fold[person == i][0] for i in range(5)}) < 5
    assert together > 5


def test_a_forecast_that_leaks_only_at_the_end_is_noticed():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(200, 3)), (rng.random(200) < 0.3).astype(int)

    def late_leak(X, y):
        guess = np.full(200, np.nan)
        for t in range(40, 200):
            rows = np.arange(t) if t < 150 else np.delete(np.arange(200), t)
            guess[t] = Ridge().fit(X[rows], y[rows]).predict(X[t:t + 1])[0]
        return guess

    assert check_future(late_leak, X, y, order=np.arange(200)).moved


# What an inflated result says


def test_an_inflated_result_names_the_likely_leaks_first():
    first = result(0.8, groups=PERSON).reasons()[0]
    assert "before the split" in first and "training and test" in first


def test_a_flag_on_guessed_groups_says_that_they_are_a_guess():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 300))[np.arange(160) % 20] + rng.normal(size=(160, 300))
    level = iter([0.5, *(0.8 + 0.01 * np.tile([-1, 1], 10))])
    found = audit(lambda X, y: next(level), X, rng.permutation(160) % 2, groups="inferred", chance=0.5)
    assert found.verdict == "inflated" and "guess" in str(found) and "batch" in str(found)


def test_the_advice_on_folds_is_a_condition_and_names_the_right_cause():
    said = str(result(0.8, groups=np.arange(48)))
    assert "If your folds" in said and "without shuffling" in said


def test_a_bound_that_ignores_missed_repeats_is_not_reported_as_a_limit():
    assert result(check_groups=True).to_dict()["inflation_at_most"] is None
    assert result(groups=PERSON).to_dict()["inflation_at_most"] == pytest.approx(0.004, abs=0.002)


def test_the_limit_is_said_to_hold_for_this_table():
    assert "on this table" in str(result(groups=PERSON))


def test_a_p_value_along_time_says_that_it_can_be_too_small():
    said = result(0.5, real=0.9, order=np.arange(48))
    assert "changes slowly" in str(said) and "changes slowly" in said.methods()
    assert "changes slowly" not in str(result(0.5, real=0.9))


# Automated tests


def test_an_audit_cannot_be_asserted_by_accident():
    with pytest.raises(TypeError, match="assert_not_inflated"):
        assert result(0.8)


def test_assert_not_inflated_passes_only_a_clean_result():
    assert_not_inflated(result(groups=PERSON))
    with pytest.raises(AssertionError, match="inflated: 0.800"):
        assert_not_inflated(result(0.8))
    unclear = result(check_groups=True)
    with pytest.raises(AssertionError, match="cannot tell"):
        assert_not_inflated(unclear)
    assert_not_inflated(unclear, allow_cannot_tell=True)


def test_assert_not_inflated_accepts_an_excess_below_the_margin_you_set():
    small = result(0.52, spread=0.001, min_inflation=0.05)
    assert small.verdict == "slightly above chance"
    assert_not_inflated(small)


@pytest.mark.parametrize("verdict, plain, strict", [("inflated", 1, 1), ("cannot tell", 0, 1), ("no inflation found", 0, 0), ("slightly above chance", 0, 0)])
def test_strict_fails_when_nothing_was_verified(tmp_path, monkeypatch, capsys, verdict, plain, strict):
    script = tmp_path / "s.py"
    script.write_text("")
    table().to_csv(tmp_path / "data.csv", index=False)
    found = {"inflated": result(0.8), "cannot tell": result(check_groups=True), "no inflation found": result(groups=PERSON),
             "slightly above chance": result(0.52, spread=0.001, min_inflation=0.05)}[verdict]
    assert found.verdict == verdict
    monkeypatch.setattr(cli, "replay_audit", lambda *args, **settings: found)
    arguments = ["replay", str(script), str(tmp_path / "data.csv")]
    assert cli.main([*arguments, "--fail-if-inflated"]) == plain
    assert cli.main([*arguments, "--strict"]) == strict


# Long runs


def test_a_broken_baseline_is_noticed_after_one_run_of_the_pipeline():
    calls = []

    def broken(X, y):
        raise KeyError("no such column")

    with pytest.raises(KeyError) as error:
        audit(lambda X, y: calls.append(1) or 0.5, noise(), SICK, chance=broken, check_groups=False)
    assert len(calls) == 1
    assert "baseline" in error.value.__notes__[0]


def test_finished_scores_survive_a_failure(tmp_path):
    kept, calls = tmp_path / "scores.jsonl", []

    def pipeline(X, y):
        calls.append(1)
        if len(calls) == 6:
            raise RuntimeError("out of memory")
        return 0.5 + 0.01 * float(y[:24].mean() - 0.5)

    settings = {"chance": 0.5, "check_groups": False, "n_null": 8, "checkpoint": kept}
    with pytest.raises(RuntimeError):
        audit(pipeline, noise(), SICK, **settings)
    found = audit(pipeline, noise(), SICK, **settings)
    assert len(calls) == 6 + 4  # the real outcomes and four shuffles were kept
    assert found.null_scores.tolist() == audit(pipeline, noise(), SICK, **settings | {"checkpoint": None}).null_scores.tolist()


def test_a_broken_last_line_does_not_spoil_the_kept_scores(tmp_path):
    kept = tmp_path / "scores.jsonl"
    settings = {"chance": 0.5, "check_groups": False, "n_null": 4, "checkpoint": kept}
    first = audit(lambda X, y: 0.5 + 0.01 * y[0], noise(), SICK, **settings)
    kept.write_text(kept.read_text()[:-20])
    assert audit(lambda X, y: 0.5 + 0.01 * y[0], noise(), SICK, **settings).null_scores.tolist() == first.null_scores.tolist()
    assert len(kept.read_text().split()) > 4


def test_kept_scores_of_another_table_are_refused(tmp_path):
    settings = {"chance": 0.5, "check_groups": False, "n_null": 3, "checkpoint": tmp_path / "scores.jsonl"}
    audit(lambda X, y: 0.5, noise(), SICK, **settings)
    with pytest.raises(ValueError, match="another audit"):
        audit(lambda X, y: 0.5, noise(seed=1), SICK, **settings)
    with pytest.raises(ValueError, match="another audit"):
        audit(lambda X, y: 0.5, noise(), SICK, **settings | {"seed": 1})


def auc(X, y):
    return cross_val_score(LogisticRegression(), X, y, cv=StratifiedKFold(3, shuffle=True), scoring="roc_auc").mean()


def test_scores_are_kept_from_other_processes_too(tmp_path):
    settings = {"chance": trusted_cv(LogisticRegression(), scoring="roc_auc"), "check_groups": False, "n_null": 4, "checkpoint": tmp_path / "scores.jsonl"}
    with ProcessPoolExecutor(2) as pool:
        first = audit(auc, noise(), SICK, mapper=pool.map, **settings)
    lines = [json.loads(line) for line in settings["checkpoint"].read_text().splitlines() if line]
    assert len(lines) == 1 + 1 + 4 + 4  # what was audited, the real outcomes, and both for each shuffle
    assert audit(auc, noise(), SICK, **settings).null_scores.tolist() == first.null_scores.tolist()


def test_a_failure_says_in_which_shuffle_it_happened():
    calls = []

    def pipeline(X, y):
        calls.append(1)
        if len(calls) == 4:
            raise RuntimeError("out of memory")
        return 0.5

    with pytest.raises(RuntimeError) as error:
        audit(pipeline, noise(), SICK, chance=0.5, check_groups=False)
    assert "shuffle 3 of 20" in error.value.__notes__[0]


# Tables that are not plain ones


def test_trusted_cv_says_what_it_needs_for_an_object_with_a_table_inside():
    cells = SimpleNamespace(X=noise(), obs={}, obs_names=np.arange(48), shape=(48, 12))
    for odd in (cells, {"genes": noise()}):
        with pytest.raises(TypeError, match="features="):
            trusted_cv(LogisticRegression(), scoring="roc_auc", groups=PERSON)(odd, SICK)
    trusted = trusted_cv(LogisticRegression(), scoring="roc_auc", groups=PERSON, features=lambda cells: cells.X)
    plain = trusted_cv(LogisticRegression(), scoring="roc_auc", groups=PERSON)
    assert trusted(cells, SICK) == plain(noise(), SICK)


def test_trusted_cv_takes_an_object_that_the_model_can_open_itself():
    class Cells:  # what scikit-learn needs of an AnnData object
        obs_names = None

        def __init__(self, table):
            self.X, self.shape = table, table.shape

        def __len__(self):
            return len(self.X)

        def __getitem__(self, rows):
            return Cells(self.X[rows])

    opens = make_pipeline(FunctionTransformer(lambda cells: cells.X), LogisticRegression())
    plain = trusted_cv(LogisticRegression(), scoring="roc_auc", groups=PERSON)
    assert trusted_cv(opens, scoring="roc_auc", groups=PERSON)(Cells(noise()), SICK) == plain(noise(), SICK)


def test_a_few_exact_copies_are_mentioned():
    X = noise(200, 30)
    X[:9] = X[100:109]
    assert find_groups(X).copies == 18
    with pytest.warns(UserWarning, match="18 rows are exact copies"):
        audit(lambda X, y: 0.5 + 0.01 * y[0], X, np.arange(200) % 2, chance=0.5)


def test_rows_of_categories_are_not_called_copies():
    X = np.random.default_rng(0).integers(0, 2, size=(400, 25)).astype(float)
    X[:9] = X[100:109]
    assert find_groups(X).copies == 0


def test_the_version_is_not_one_that_was_used_before():
    from deadsalmon import __version__

    assert __version__ != "0.3.0"
    assert isinstance(result(), AuditResult)


def test_a_replay_goes_on_where_it_stopped(tmp_path):
    script, kept, count = tmp_path / "s.py", tmp_path / "scores.jsonl", tmp_path / "count.txt"
    script.write_text(f"import json, sys\nopen({str(count)!r}, 'a').write('x')\njson.dump({{'auc': 0.5}}, open(sys.argv[2], 'w'))")
    replay_audit(script, table(), n_null=3, sandbox=False, checkpoint=kept)
    replay_audit(script, table(), n_null=3, sandbox=False, checkpoint=kept)
    assert count.read_text() == "xxxx"
    script.write_text(script.read_text() + "\n")
    with pytest.raises(ValueError, match="another audit"):
        replay_audit(script, table(), n_null=3, sandbox=False, checkpoint=kept)


@pytest.mark.parametrize("twice, seen", [(0, 0), (10, 10)])
def test_people_with_two_ids_and_few_rows_are_noticed(twice, seen):
    """The averages of two rows are noisier than those of four, and taking out what all rows share took these pairs out as well."""
    warned = 0
    for table in range(10):
        rng = np.random.default_rng([9, table])
        person = np.repeat(np.arange(40), 4)
        given = np.where((person < twice) & (np.arange(160) % 4 > 1), person + 40, person)
        X = rng.normal(size=(40, 1000))[person] / 2 + rng.normal(size=(160, 1000))
        sizes = np.unique(given, return_inverse=True)[1]
        averages = np.array([X[sizes == each].mean(axis=0) for each in range(sizes.max() + 1)])
        warned += find_groups(averages).suspicious
    assert warned == seen


def test_a_few_rows_of_another_kind_are_not_taken_for_pairs():
    rng = np.random.default_rng(0)
    for rows in (20, 30, 60):
        other = np.arange(rows) < 0.15 * rows
        X = rng.normal(size=(rows, 500)) + other[:, None] * rng.normal(size=500)
        assert not find_groups(X).suspicious


# Problems that a second review found before version 0.4.0


def kept_twice(tmp_path, first, second, y=SICK):
    """Whether the file of kept scores from the first data is refused for the second."""
    file = tmp_path / "kept"
    settings = dict(n_null=2, chance=0.5, check_groups=False, checkpoint=file)
    audit(lambda X, y: 0.5, first, y, **settings)
    audit(lambda X, y: 0.5, deepcopy(first), y, **settings)  # the same data in new objects goes on
    try:
        audit(lambda X, y: 0.5, second, y, **settings)
    except ValueError as error:
        assert "belongs to another audit" in str(error)
        return True
    return False


def with_column(name, values):
    return pd.DataFrame(noise()).assign(**{name: values})


@pytest.mark.parametrize("first, second", [
    (with_column("town", [f"town {i}" for i in PERSON]), pd.DataFrame(noise())),
    (with_column("town", [f"town {i}" for i in PERSON]), with_column("town", "one town")),
    (with_column("rare", [1] + 47 * [0]), with_column("rare", 47 * [0] + [1])),
    (with_column("a", 1.0), with_column("b", 1.0)),
    ({"rna": noise()}, {"rna": noise() + 1}),
    ({"rna": noise()}, {"protein": noise()}),
    ([f"C{i}" for i in PERSON], [f"N{i}" for i in PERSON]),
    (noise(columns=16).reshape(48, 4, 4), noise(columns=16).reshape(48, 4, 4) + 1),
    (sparse.csr_matrix(noise() > 1), sparse.csr_matrix(noise() > 1.5)),
    (with_column("day", pd.date_range("2024-01-01", periods=48)), with_column("day", pd.date_range("2024-01-02", periods=48))),
    (with_column("site", PERSON), with_column("site", pd.Categorical(PERSON))),
    (with_column("site", pd.Categorical(PERSON)), with_column("site", pd.Categorical(PERSON, categories=np.arange(24)[::-1]))),
    ([{"a", f"b{i}"} for i in PERSON], [{"a", f"c{i}"} for i in PERSON]),
], ids=["text column dropped", "text changed", "rare value moved", "column renamed", "dict changed", "dict key", "list of text", "images", "sparse", "dates",
        "made a category", "order of categories", "sets"])
def test_kept_scores_are_refused_after_any_change_in_the_data(tmp_path, first, second):
    assert kept_twice(tmp_path, first, second)


def test_kept_scores_are_refused_after_a_change_in_one_row_of_a_large_table(tmp_path):
    first = np.zeros((12_000, 3))
    second = first.copy()
    second[7_001] = 1
    assert kept_twice(tmp_path, first, second, y=np.arange(12_000) % 2)


def test_kept_scores_are_refused_after_a_change_in_an_annotated_table(tmp_path):
    anndata = pytest.importorskip("anndata")
    first = anndata.AnnData(noise(), layers={"counts": noise()})
    second = first.copy()
    second.layers["counts"] = noise() + 1
    assert kept_twice(tmp_path, first, second)


def test_data_that_cannot_be_compared_is_mentioned_when_scores_are_kept(tmp_path):
    X = [lambda: 1] * 48  # functions cannot be written down
    with pytest.warns(UserWarning, match="changes in X will go unnoticed"):
        audit(lambda X, y: 0.5, X, SICK, n_null=2, chance=0.5, check_groups=False, checkpoint=tmp_path / "kept")


def test_kept_scores_of_another_seed_are_refused_even_if_the_first_shuffle_is_the_same(tmp_path):
    """Four people can swap outcomes in only six ways, so many seeds begin alike."""
    person = np.repeat(np.arange(4), 12)
    settings = {"groups": person, "chance": 0.5, "n_null": 5, "check_groups": False}
    refused = 0
    for seed in range(1, 40):
        file = tmp_path / f"kept{seed}"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            audit(lambda X, y: float(y @ np.arange(48)), noise(), person % 2, seed=0, checkpoint=file, **settings)
            fresh = audit(lambda X, y: float(y @ np.arange(48)), noise(), person % 2, seed=seed, **settings).null_scores
            try:
                found = audit(lambda X, y: float(y @ np.arange(48)), noise(), person % 2, seed=seed, checkpoint=file, **settings).null_scores
            except ValueError:
                refused += 1
                continue
        assert found.tolist() == fresh.tolist()
    assert refused > 30


def test_data_that_numpy_cannot_read_can_still_keep_scores(tmp_path):
    class Folded:  # as a sparse torch tensor
        shape = (48, 3)

        def detach(self):
            return self

        def cpu(self):
            return self

        def __array__(self, *_, **__):
            raise TypeError("can't convert Sparse layout tensor to numpy")

    X = [Folded()] * 48
    with pytest.warns(UserWarning, match="changes in X will go unnoticed"):
        audit(lambda X, y: 0.5, X, SICK, n_null=2, chance=0.5, check_groups=False, checkpoint=tmp_path / "kept")


def test_unchanged_sets_are_recognised_in_another_process(tmp_path):
    """Python gives text in a set another order in every process."""
    code = """if True:
        import sys
        from types import SimpleNamespace
        from deadsalmon import audit
        X = [SimpleNamespace(parts={"ring", "chain", f"atom {i}"}) if i % 2 else {"ring", "chain", f"atom {i}"} for i in range(20)]
        audit(lambda X, y: 0.5, X, [0, 1] * 10, n_null=2, chance=0.5, check_groups=False, checkpoint=sys.argv[1])
    """
    for seed in "123":
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": os.pathsep.join(sys.path)}
        done = subprocess.run([sys.executable, "-c", code, str(tmp_path / "kept")], env=env, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr


def test_a_replay_that_goes_on_gives_the_same_advice(tmp_path):
    script = tmp_path / "script.py"
    script.write_text("import csv, json, sys\nlabels = [row['outcome'] for row in csv.DictReader(open(sys.argv[1]))]\n"
                      f"assert labels == {[str(each) for each in SICK]}\njson.dump({{'auc': 0.5}}, open(sys.argv[2], 'w'))\n")
    for _ in range(2):
        with pytest.raises(ReplayError, match="ran on the outcomes as given, but not on shuffled ones"):
            replay_audit(script, pd.DataFrame(noise()).assign(outcome=SICK), groups=PERSON, n_null=2, sandbox=False, checkpoint=tmp_path / "kept")


def test_a_replay_refuses_kept_scores_after_a_text_column_changed(tmp_path):
    script = tmp_path / "script.py"
    script.write_text("import json, sys\njson.dump({'auc': 0.5}, open(sys.argv[2], 'w'))\n")
    data = with_column("town", [f"town {i}" for i in PERSON]).assign(outcome=SICK)
    settings = dict(groups=PERSON, n_null=2, sandbox=False, checkpoint=tmp_path / "kept")
    replay_audit(script, data, **settings)
    with pytest.raises(ValueError, match="belongs to another audit"):
        replay_audit(script, data.drop(columns="town"), **settings)


def test_a_pipeline_may_have_a_version_of_its_own(tmp_path):
    class Pipeline:
        version = 2

        def __call__(self, X, y):
            return 0.5

    audit(Pipeline(), noise(), SICK, n_null=2, chance=0.5, check_groups=False, checkpoint=tmp_path / "kept")


def test_a_checkpoint_that_is_no_text_is_named(tmp_path):
    (tmp_path / "picture").write_bytes(b"\xff\xd8\xff")
    with pytest.raises(ValueError, match="picture belongs to another audit"):
        result(checkpoint=tmp_path / "picture")


@pytest.mark.parametrize("returned", [None, np.ones(5)])
def test_a_baseline_without_one_number_is_the_one_that_is_blamed(returned):
    with pytest.raises((TypeError, ValueError), match="the baseline must return one number"):
        audit(lambda X, y: 0.5, noise(), SICK, chance=lambda X, y: returned, check_groups=False)


def test_the_command_line_says_on_which_shuffle_a_script_failed(tmp_path, capsys):
    data = pd.DataFrame(noise()).assign(outcome=SICK)
    data.to_csv(tmp_path / "data.csv", index=False)
    (tmp_path / "script.py").write_text(
        "import json, sys, pandas as pd\n"
        f"assert list(pd.read_csv(sys.argv[1]).outcome) == {SICK.tolist()}\n"
        "json.dump({'auc': 0.5}, open(sys.argv[2], 'w'))\n")
    code = cli.main(["replay", str(tmp_path / "script.py"), str(tmp_path / "data.csv"), "--no-repeats", "--no-sandbox", "--jobs", "1", "--n-null", "3"])
    assert code == 2 and "on shuffle 1 of 3" in capsys.readouterr().err


def test_a_leak_in_a_pooled_auc_is_found_when_the_folds_are_not_balanced_either():
    """KFold does not balance the classes, and a pooled AUC falls below one half then."""
    X = np.random.default_rng(0).normal(size=(60, 20))
    y, model = np.arange(60) % 2, RidgeClassifier(100)

    def sound(X, y):
        folds = KFold(5, shuffle=True, random_state=int(y @ np.arange(60)))
        return roc_auc_score(y, cross_val_predict(model, X, y, cv=folds, method="decision_function"))

    unbalanced = trusted_cv(model, scoring="roc_auc", pooled=True, balanced=False)
    assert audit(sound, X, y, n_null=60, chance=unbalanced, check_groups=False).verdict == "no inflation found"
    with pytest.warns(UserWarning, match="below chance"):
        assert audit(sound, X, y, n_null=60, chance=trusted_cv(model, scoring="roc_auc", pooled=True), check_groups=False).verdict == "cannot tell"


def test_unbalanced_folds_ignore_the_outcomes():
    folds = trusted_cv(LogisticRegression(), scoring="roc_auc", balanced=False)._folds(np.arange(100) % 2, True)
    ones = [np.sum(np.arange(100)[folds == i] % 2) for i in range(5)]
    assert set(np.bincount(folds)) == {20} and set(ones) != {10}


def test_the_advice_on_a_pooled_auc_names_the_number_of_folds():
    assert "pooled=True, folds=N" in str(result(groups=PERSON))
    with pytest.warns(UserWarning, match="pooled=True, folds=N"):
        result(null=0.4)


def test_a_score_far_below_the_baseline_asks_about_the_number_of_folds():
    with pytest.warns(UserWarning, match="another number of folds"):
        result(null=0.4, chance=lambda X, y: 0.5)


def test_neighbours_that_look_alike_can_be_one_person():
    X = np.random.default_rng(0).normal(size=(40, 30)).repeat(3, axis=0) + 0.5 * np.random.default_rng(1).normal(size=(120, 30))
    level = iter([0.5, *np.tile([0.49, 0.51], 10)])
    text = str(audit(lambda X, y: next(level), X, np.arange(120) % 2, chance=0.5, check_groups=False))
    assert "several rows of one person" in text and "pass `groups`" in text


def twins(copied=4):
    """100 people, and a few rows of them once more under a new ID."""
    X = np.random.default_rng(0).normal(size=(100, 30))
    return np.vstack([X, X[:copied]]), np.r_[np.arange(100) % 2, np.arange(copied) % 2], np.arange(100 + copied)


def test_copies_under_another_id_leave_the_answer_open():
    X, y, ids = twins()
    level = iter([0.5, *np.tile([0.49, 0.51], 10)])
    with pytest.warns(UserWarning, match="8 rows are exact copies of a row in another group"):
        found = audit(lambda X, y: next(level), X, y, groups=ids, chance=0.5)
    assert found.verdict == "cannot tell" and "exact copies" in str(found) and found.to_dict()["inflation_at_most"] is None


def test_copies_within_one_group_are_fine():
    X, y, ids = twins()
    ids[100:] = ids[:4]
    level = iter([0.5, *np.tile([0.49, 0.51], 10)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert audit(lambda X, y: next(level), X, y, groups=ids, chance=0.5).verdict == "no inflation found"


def test_copies_are_counted_in_a_table_with_few_columns_too():
    X = np.random.default_rng(0).normal(size=(100, 10))
    assert find_groups(np.vstack([X, X[:15]])).copies == 30


def test_rows_without_any_measurement_are_not_copies():
    X = np.random.default_rng(0).normal(size=(100, 50))
    X[[3, 40, 77]] = np.nan
    assert find_groups(X).copies == 0


def test_no_limit_is_given_when_the_audit_cannot_tell():
    X, y, ids = twins(40)
    level = iter([0.5, *np.tile([0.49, 0.51], 10)])
    with pytest.warns(UserWarning):
        found = audit(lambda X, y: next(level), X, y, groups=ids, chance=0.5)
    assert found.alike_groups > 0 and found.to_dict()["inflation_at_most"] is None


@pytest.mark.parametrize("given", [{"groups": PERSON}, {"strata": PERSON // 2}])
def test_a_flag_beside_uneven_people_gets_advice_that_works(given):
    found = result(null=0.6, chance=lambda X, y: 0.5, **given)
    assert "even with shuffle=True" in str(found) and "trusted_cv with another seed" in str(found)


# Bugs that a reviewer planted, and that no test noticed


def test_a_run_that_goes_on_gives_the_same_result_and_runs_nothing_twice(tmp_path):
    calls = []

    def pipeline(X, y):
        calls.append(1)
        return 0.5 + 0.01 * float(y @ np.arange(48)) / 48

    settings = {"chance": 0.5, "check_groups": False, "n_null": 5, "checkpoint": tmp_path / "scores.jsonl"}
    first = audit(pipeline, noise(), SICK, **settings)
    settings["checkpoint"].write_text(settings["checkpoint"].read_text()[:-20])  # stopped while it wrote the last score
    again, once_more = (audit(pipeline, noise(), SICK, **settings) for _ in range(2))
    assert len(calls) == 6 + 1
    assert first.real_score == again.real_score == once_more.real_score and first.null_scores.tolist() == once_more.null_scores.tolist()


def test_an_empty_file_is_a_new_file_of_kept_scores(tmp_path):
    (tmp_path / "empty").touch()
    result(checkpoint=tmp_path / "empty")
    assert len((tmp_path / "empty").read_text().splitlines()) == 22


def test_the_command_line_keeps_scores_too(tmp_path, capsys):
    pd.DataFrame(noise()).assign(outcome=SICK).to_csv(tmp_path / "data.csv", index=False)
    (tmp_path / "script.py").write_text("import json, sys\njson.dump({'auc': 0.5}, open(sys.argv[2], 'w'))\n")
    cli.main(["replay", str(tmp_path / "script.py"), str(tmp_path / "data.csv"), "--no-repeats", "--no-sandbox", "--n-null", "3", "--checkpoint", str(tmp_path / "kept")])
    assert len((tmp_path / "kept").read_text().splitlines()) == 5


@pytest.mark.parametrize("changed", ["base.py", "helper.py"])
def test_kept_scores_are_refused_after_a_change_in_any_script(tmp_path, changed):
    for name in ("script.py", "base.py", "helper.py"):
        (tmp_path / name).write_text("import json, sys\njson.dump({'auc': 0.5}, open(sys.argv[2], 'w'))\n")
    data = pd.DataFrame(noise()).assign(outcome=SICK)
    settings = dict(groups=PERSON, n_null=2, sandbox=False, baseline=tmp_path / "base.py", beside=[tmp_path / "helper.py"], checkpoint=tmp_path / "kept")
    replay_audit(tmp_path / "script.py", data, **settings)
    with open(tmp_path / changed, "a") as file:
        file.write("# changed\n")
    with pytest.raises(ValueError, match="belongs to another audit"):
        replay_audit(tmp_path / "script.py", data, **settings)


def test_a_mapper_that_loses_scores_is_refused():
    with pytest.raises(ValueError, match="mapper returned 19 scores for 20 shuffles"):
        result(mapper=lambda function, tasks: list(map(function, tasks))[1:])


def test_a_missing_score_names_the_baseline_and_the_shuffle():
    level = iter([0.5, np.nan])
    with pytest.raises(ValueError, match="the baseline gave a non-finite score on shuffle 2 of 20"):
        audit(lambda X, y: 0.5, noise(), SICK, chance=lambda X, y: next(level), check_groups=False)


@pytest.mark.parametrize("spread, more", [(0.4, True), (0.01, False)])
def test_more_shuffles_are_advised_only_for_a_wide_limit(spread, more):
    assert ("narrow it" in str(result(spread=spread))) == more


def test_a_flagged_forecast_is_told_about_neighbouring_times():
    found = result(null=0.7, chance=lambda X, y: 0.5, order=np.arange(48))
    assert found.verdict == "inflated" and "neighbouring times" in str(found)


def test_trusted_folds_balance_the_outcomes_before_the_sizes():
    rng = np.random.default_rng(0)
    person = np.repeat(np.arange(40), rng.integers(1, 30, 40))
    y = person % 4 == 0
    folds = trusted_cv(LogisticRegression(), scoring="roc_auc", groups=person)._folds(y, True)
    ill = np.bincount(folds, weights=y) / y.sum()
    assert ill.max() - ill.min() < 0.15


def test_a_pooled_baseline_takes_a_scorer_and_a_model_without_probabilities():
    X = noise() + SICK[:, None]
    assert trusted_cv(RidgeClassifier(), scoring="roc_auc", pooled=True)(X, SICK) > 0.8
    assert trusted_cv(LogisticRegression(), scoring=lambda model, X, y: float(len(model.predict(X))), pooled=True)(X, SICK) == 48


def test_a_scorer_that_needs_both_classes_gets_the_advice_too():
    def strict(model, X, y):
        raise ValueError("Only one class present in y_true")

    with pytest.raises(ValueError, match="Use fewer folds, or pooled=True"):
        trusted_cv(LogisticRegression(), scoring=strict)(noise(), SICK)


def test_likeness_is_only_taken_away_and_never_added(monkeypatch):
    from deadsalmon import groups

    X = np.random.default_rng(0).normal(size=(80, 200))
    ranks = (X - X.mean(axis=0)) / X.std(axis=0)
    found = {}
    for level in (0.0, -0.9):
        monkeypatch.setattr(groups, "_from_removal", lambda rest, removed, level=level: np.where(np.arange(80) % 2, level, 0) * np.ones((80, 1)))
        found[level], = groups._similarities(ranks, groups._shared_factors(ranks, 5), [5])
    assert np.array_equal(found[0.0], found[-0.9])


@pytest.mark.parametrize("rows, columns, uneven", [(60, 1000, 0.3), (120, 40, 1)])
def test_the_likeness_made_by_removing_factors_is_estimated(rows, columns, uneven):
    """Rows without anything in common, some much noisier: what they share on average once five factors are removed must follow the estimate."""
    from deadsalmon import groups

    rng = np.random.default_rng(0)
    noisy, upper = np.exp(uneven * rng.normal(size=(rows, 1))), np.triu_indices(rows, 1)
    estimate, real = np.zeros((2, len(upper[0])))
    for _ in range(100):
        X = rng.normal(size=(rows, columns)) * noisy
        X = (X - X.mean(axis=0)) / X.std(axis=0)
        by_rows, directions = groups._shared_factors(X, 5)
        top = directions if by_rows else X @ directions
        rest = X - (directions @ (directions.T @ X) if by_rows else (X @ directions) @ directions.T)
        assert np.allclose(groups._from_removal(rest, top), groups._from_removal(rest, 5 * top))
        estimate += groups._from_removal(rest, top)[upper]
        real += np.corrcoef(rest)[upper]
    assert np.corrcoef(estimate, real)[0, 1] > 0.5


def test_a_whole_table_that_was_entered_twice_is_noticed():
    X = np.random.default_rng(0).normal(size=(60, 8))
    level = iter([0.5, *np.tile([0.49, 0.51], 10)])
    with pytest.warns(UserWarning, match="120 rows are exact copies"):
        found = audit(lambda X, y: next(level), np.vstack([X, X]), np.arange(120) % 2, groups=np.arange(120), chance=0.5)
    assert found.shared_copies == 120 and found.verdict == "cannot tell"


@pytest.mark.parametrize("rows", [60, 400])
def test_copies_of_rounded_values_are_noticed_too(rows):
    X = np.random.default_rng(0).normal(7, 1, size=(rows, 12)).round(1)
    assert find_groups(np.vstack([X, X[:5]])).copies == 10


def test_different_people_who_agree_in_a_few_measurements_are_not_copies():
    rng = np.random.default_rng(0)
    called = 0
    for _ in range(50):
        cm, kg = rng.normal(170, 9, size=40).round(), rng.normal(72, 12, size=40).round()
        called += find_groups(np.column_stack([cm, kg, (kg / (cm / 100) ** 2).round(1)])).copies > 0
    assert called <= 5
    X = rng.lognormal(size=(60, 100))
    X[[3, 40]] = 0  # two failed samples
    assert find_groups(X).copies == 0


def test_the_answer_about_copies_says_what_to_do_if_they_are_different_people():
    with pytest.warns(UserWarning):
        X, y, ids = twins()
        level = iter([0.5, *np.tile([0.49, 0.51], 10)])
        found = audit(lambda X, y: next(level), X, y, groups=ids, chance=0.5)
    assert "If they really are different individuals, pass check_groups=False" in next(why for why in found.reasons() if "exact copies" in why)


@pytest.mark.parametrize("given", [{}, {"groups": True}])
def test_a_margin_does_not_clear_what_repeats_may_hide(given):
    """A small excess below min_inflation used to answer before anyone asked about copies or missing groups."""
    X, y, ids = twins()
    level = iter([0.5, *np.tile([0.51, 0.53], 10)])
    with pytest.warns(UserWarning):
        found = audit(lambda X, y: next(level), X, y, groups=ids if given else None, chance=0.5, min_inflation=0.05)
    assert found.above_chance and found.verdict == "cannot tell"
    assert "at most about" not in str(found) and found.to_dict()["inflation_at_most"] is None
    with pytest.raises(AssertionError):
        assert_not_inflated(found)


def test_leaving_one_person_out_can_be_cleared_with_sites_as_strata():
    site = np.arange(24)[PERSON] % 4 // 2
    trusted = trusted_cv(LogisticRegression(), scoring="roc_auc", groups=PERSON, folds=24, pooled=True)
    assert audit(left_out, noise(), SICK, groups=PERSON, strata=site, chance=trusted, n_null=5).verdict == "no inflation found"


def test_a_flagged_forecast_is_not_told_to_use_trusted_cv():
    level = iter([0.8, *np.tile([0.79, 0.81], 10)])
    text = str(audit(lambda X, y: next(level), noise(), SICK, groups=np.arange(48) // 12, order=np.tile(np.arange(12), 4), chance=lambda X, y: 0.5 + 0.001 * y[0]))
    assert "trusted_cv" not in text and "the same gap, cut points and training series" in text


def test_look_alikes_made_of_squares_are_named_as_a_cause():
    X, y, ids = twins(40)
    level = iter([0.5, *np.tile([0.49, 0.51], 10)])
    with pytest.warns(UserWarning, match="Squares and products"):
        assert "Squares and products" in str(audit(lambda X, y: next(level), X, y, groups=ids, chance=0.5))


def test_a_late_leak_is_noticed_when_the_last_outcomes_are_all_the_same():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(200, 3)), (rng.random(200) < 0.3).astype(int)
    y[178:] = 0
    y[179] = 1

    def late_leak(X, y):
        guess = np.full(200, np.nan)
        for t in range(40, 200):
            rows = np.arange(t) if t < 174 else np.delete(np.arange(200), t)
            guess[t] = Ridge().fit(X[rows], y[rows]).predict(X[t:t + 1])[0]
        return guess

    assert check_future(late_leak, X, y, order=np.arange(200)).moved
