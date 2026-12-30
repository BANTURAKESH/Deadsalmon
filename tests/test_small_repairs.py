"""Small things that an adoption audit found: unclear errors, results that forget what made them, and pages that leave something out."""

import json
import pickle
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB

import deadsalmon
from deadsalmon import audit, check_future, find_groups, trusted_cv
from deadsalmon.cli import main
from deadsalmon.testing import assert_not_inflated

DOCS = Path(__file__).resolve().parents[1] / "docs"
X = np.random.default_rng(0).normal(size=(90, 5))
Y = np.repeat([0, 1], 45)


def auc(X, y):
    folds = StratifiedKFold(5, shuffle=True, random_state=1)
    return cross_val_score(LogisticRegression(), X, y, cv=folds, scoring="roc_auc").mean()


def shape(X, y):
    return float(X[y == y[0], 0].mean())


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("names", [["a", "b", "c"], [0, 1, 2]])
def test_an_auc_of_three_outcomes_is_told_which_score_to_use(names):
    with pytest.raises(ValueError, match="3 different outcomes.*roc_auc_ovr") as error:
        audit(auc, X, np.repeat(names, 30), chance=0.5, check_groups=False)
    assert "== 'case'" not in str(error.value)


def test_the_error_about_three_outcomes_still_names_one_person_left_out_at_a_time():
    with pytest.raises(ValueError, match="if the score is roc_auc.*one person is left out at a time.*pooled=True"):
        audit(lambda X, y: float("nan"), X, np.arange(90) % 5 * 1.0, chance=0.0, check_groups=False)


@pytest.mark.parametrize("wrong", [{"n_null": None}, {"n_null": "20"}, {"alpha": "0.05"}, {"alpha": None}, {"min_inflation": "0.05"}, {"min_inflation": None}])
def test_a_setting_that_is_no_number_is_named(wrong):
    with pytest.raises((TypeError, ValueError), match=f"^{next(iter(wrong))} must be"):
        audit(shape, X, Y, chance=0.0, check_groups=False, **wrong)


@pytest.mark.parametrize("wrong", [{"seed": None}, {"seed": -1}, {"seed": 0.5}, {"folds": None}, {"scoring": 5}, {"scoring": "auc"}])
def test_trusted_cv_refuses_a_wrong_setting_at_once(wrong):
    with pytest.raises((TypeError, ValueError), match=f"^{next(iter(wrong))} "):
        trusted_cv(LogisticRegression(), **{"scoring": "roc_auc", **wrong})


def test_trusted_cv_still_takes_numpy_seeds_scorers_and_the_score_of_the_model_itself():
    from sklearn.metrics import get_scorer

    assert 0 < trusted_cv(LogisticRegression(), scoring=None)(X, Y) < 1

    assert 0 < trusted_cv(LogisticRegression(), scoring=get_scorer("roc_auc"), seed=np.int64(3))(X, Y) < 1


def test_only_a_result_can_be_asserted():
    with pytest.raises(TypeError, match="result of `audit`"):
        assert_not_inflated({"verdict": "no inflation found"})


def test_a_mapper_that_returns_futures_is_told_so():
    with ThreadPoolExecutor(2) as pool, pytest.raises(TypeError, match="mapper must return the scores"):
        audit(shape, X, Y, chance=0.0, check_groups=False, n_null=3, mapper=lambda score, tasks: [pool.submit(score, task) for task in tasks])


def test_a_mapper_may_return_the_scores_in_any_order():
    def backwards(score, tasks):
        return [score(task) for task in reversed(tasks)]

    def pickled_backwards(score, tasks):  # as from another process
        return pickle.loads(pickle.dumps(backwards(score, tasks)))

    baseline = trusted_cv(LogisticRegression(), scoring="roc_auc")
    plain, *others = [audit(auc, X, Y, chance=baseline, check_groups=False, n_null=6, mapper=how) for how in (map, backwards, pickled_backwards)]
    for other in others:
        assert other.null_scores.tolist() == plain.null_scores.tolist() and other.lower_bound == plain.lower_bound


def test_a_mapper_may_return_plain_numbers_worked_out_elsewhere():
    result = audit(shape, X, Y, chance=0.0, check_groups=False, n_null=4, mapper=lambda score, tasks: [0.1, 0.2, 0.3, 0.4])
    assert result.null_scores.tolist() == [0.1, 0.2, 0.3, 0.4]


def test_jobs_can_make_the_shuffles_of_the_audit_themselves():
    rng, person = np.random.default_rng(4), np.arange(90) // 3
    shuffles, seen = [deadsalmon.shuffle_labels(person % 2, rng, groups=person) for _ in range(5)], []
    audit(lambda X, y: float(len(seen.append(y) or seen)), X, person % 2, groups=person, chance=0.0, n_null=5, seed=4)
    assert all((mine == theirs).all() for mine, theirs in zip(shuffles, seen[1:], strict=True))


def test_a_saved_result_names_the_versions_that_made_it(monkeypatch):
    result = audit(shape, X, Y, chance=0.0, check_groups=False)
    made_by = deadsalmon.__version__
    monkeypatch.setattr(deadsalmon, "__version__", "99.0")
    later = pickle.loads(pickle.dumps(result))
    assert later.to_dict()["deadsalmon"] == made_by and f"deadsalmon {made_by}" in later.methods()
    del result.design["versions"]  # as in a result pickled by 0.5.2
    assert result.to_dict()["deadsalmon"] == "unknown version"
    assert later.design["versions"]["numpy"] == np.__version__ and "scipy" in later.design["versions"]


def test_a_saved_result_holds_everything_that_the_verdict_rests_on():
    saved = json.loads(json.dumps(audit(shape, X, Y, chance=0.0, check_groups=False).to_dict()))
    assert {"inferred_groups", "may_miss_repeats", "may_show_signal", "few_arrangements", "below_chance", "same_as_baseline", "ahead",
            "shared_copies", "unsure_copies", "uneven_rows"} <= set(saved)


@pytest.mark.filterwarnings("ignore")
def test_a_score_that_is_nearly_always_the_same_is_told_why():
    rare = np.r_[np.ones(5, int), np.zeros(85, int)]

    def f1(X, y):
        return trusted_cv(GaussianNB(), scoring="f1", seed=9)(X, y)

    answers = [str(audit(f1, X, rare, chance=trusted_cv(GaussianNB(), scoring="f1"), check_groups=False, seed=seed)) for seed in range(8)]
    zero = [answer for answer in answers if answer.startswith("cannot tell: 0.000")]
    assert zero and all("average_precision" in answer and "commoner outcome" in answer for answer in zero)


@pytest.mark.filterwarnings("ignore")
def test_a_leak_that_f1_hides_is_not_cleared_without_a_word():
    from sklearn.feature_selection import SelectKBest
    from sklearn.pipeline import make_pipeline

    noise, rare = np.random.default_rng(0).normal(size=(120, 20)), np.r_[np.ones(12, int), np.zeros(108, int)]
    model = make_pipeline(SelectKBest(k=2), LogisticRegression())

    def leaky(X, y):
        return trusted_cv(LogisticRegression(), scoring="f1", seed=1)(SelectKBest(k=2).fit_transform(X, y), y)

    results = [audit(leaky, noise, rare, chance=trusted_cv(model, scoring="f1"), check_groups=False, seed=seed) for seed in range(6)]
    cleared = [result for result in results if result.verdict == "no inflation found" and np.mean(result.null_scores == 0) >= 0.5]
    assert cleared and all("Most scores are exactly 0" in str(result) for result in cleared)


@pytest.mark.filterwarnings("ignore")
def test_an_error_of_zero_is_called_perfect_and_not_blind():
    text = str(audit(lambda X, y: -float(np.mean(y != y)), X, Y, chance=0.0, check_groups=False))
    assert "0 is perfect" in text
    assert "exactly 0" not in str(audit(lambda X, y: min(0.0, y[0] - 0.5) * 1.0, X, Y, chance=-0.25, check_groups=False))


def test_an_unbalanced_baseline_that_stops_is_told_the_way_out():
    rare = np.r_[np.ones(4, int), np.zeros(86, int)]
    with pytest.raises(ValueError, match="leave out balanced=False"):
        trusted_cv(LogisticRegression(), scoring="roc_auc", balanced=False)(X, rare)


def test_an_analysis_that_stops_on_a_shuffle_is_told_the_same_way_out():
    calls = []
    with pytest.raises(ValueError, match="on shuffle 1 of 20.*trusted_cv.*leave out balanced=False"):
        audit(lambda X, y: float("nan") if calls.append(1) or len(calls) > 1 else 0.5, X, Y, chance=0.5, check_groups=False)


def test_the_sentence_for_a_paper_warns_about_p_in_short_series():
    assert "fewer than about 60 rows" in audit(shape, X, Y, chance=0.0, check_groups=False, order=np.arange(90)).methods()


def test_copies_may_be_failed_samples_and_the_warning_says_so():
    table = np.random.default_rng(1).normal(size=(80, 30))
    table[70:] = np.median(table[:70], axis=0)  # ten failed samples, filled in column by column
    with pytest.warns(UserWarning, match="failed or blank samples"):
        audit(shape, table, np.repeat([0, 1], 40), chance=0.0, check_groups=False)


def _keys(page, heading):
    part = page.split(f"## {heading}\n")[1].split("\n## ")[0]
    return {key for line in part.splitlines() if line.startswith("| `") for key in re.findall(r"`(\w+)`", line.split("|")[1])}


def test_the_page_lists_every_key_of_the_json_output(capsys, tmp_path):
    (tmp_path / "script.py").write_text("import json, sys\njson.dump({'auc': 0.5}, open(sys.argv[2], 'w'))\n")
    (tmp_path / "data.csv").write_text("a,outcome\n" + "".join(f"{i},{i % 2}\n" for i in range(40)))
    main(["replay", str(tmp_path / "script.py"), str(tmp_path / "data.csv"), "--no-repeats", "--n-null", "3", "--json", "--no-sandbox"])
    printed = json.loads(capsys.readouterr().out)
    page = (DOCS / "API.md").read_text(encoding="utf-8")
    result, command = _keys(page, "The JSON output"), _keys(page, "What the command line adds")
    assert result == set(audit(shape, X, Y, chance=0.0, check_groups=False).to_dict())
    assert command == set(printed) - result


# Five bugs that a reviewer planted had passed every test of the library.

def test_an_inflated_result_without_groups_gives_no_upper_limit():
    result = audit(lambda X, y: 0.8 + 0.01 * y[0], X, Y, chance=0.5)
    assert result.verdict == "inflated" and result.may_miss_repeats and result.to_dict()["inflation_at_most"] is None


def test_without_a_seed_the_shuffles_differ_each_time():
    first, second = (audit(shape, X, Y, chance=0.0, check_groups=False, seed=None).null_scores for _ in range(2))
    assert first.tolist() != second.tolist()


def test_the_largest_share_of_changed_predictions_is_reported():
    time = np.arange(200)
    end = lambda X, y: np.where(time < 100, y[150:].mean(), 0.5)  # noqa: E731  # every early prediction uses the end, and no late one does
    assert check_future(end, np.zeros((200, 1)), np.random.default_rng(0).integers(2, size=200), order=time).moved == 1


def test_a_noisy_forecast_that_knows_the_outcome_three_rows_on_needs_three_steps():
    noise, y = np.random.default_rng(0), np.random.default_rng(1).integers(2, size=300)
    found = [check_future(lambda X, y: np.roll(y, -3) + 0.1 * noise.normal(size=300), np.zeros((300, 1)), y, order=np.arange(300), steps=steps).uses_future
             for steps in (1, 5)]
    assert found == [False, True]


def test_unrelated_rows_of_rare_yes_or_no_columns_are_seldom_called_repeats():
    """1 of 200 such tables, against 17 if a group only had to be a little more alike than the rest."""
    def rare(rng):
        return (rng.random((100, 30)) < rng.uniform(0.1, 0.3, 30)).astype(float)

    assert sum(find_groups(rare(np.random.default_rng(seed))).suspicious for seed in range(200)) <= 6


@pytest.mark.parametrize("seed", range(3))
def test_repeats_are_found_under_fifteen_shared_factors_and_gaps_far_from_zero(seed):
    """40% of each feature belongs to the person. Removing only 5 factors, or filling the gaps with 0, finds nobody here."""
    rng = np.random.default_rng(seed)
    person = rng.permutation(np.repeat(np.arange(50), 4))
    table = np.sqrt(0.4) * rng.normal(size=(50, 800))[person] + np.sqrt(0.6) * rng.normal(size=(200, 800))
    table += 50 + 0.5 * rng.normal(size=(200, 15)) @ rng.normal(size=(15, 800))
    table[rng.random(table.shape) < 0.1] = np.nan
    assert find_groups(table).suspicious


def test_the_known_leaks_can_still_be_run_with_the_oldest_version(monkeypatch):
    kill_test = pytest.importorskip("kill_test")  # not in the source archive

    class Oldest:
        """What 0.0.1 returned."""
        real_score, null_scores, flagged, p_value = 0.5, np.zeros(3), False, 1.0

    monkeypatch.setattr(kill_test, "audit", lambda *data, **options: Oldest())
    assert kill_test.run_one("main", "", "clean", "patient", 0, {})["verdict"] is None
