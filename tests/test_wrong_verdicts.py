"""Wrong verdicts that the review of 28 December 2026 found: people entered twice, a score that never changes, and people with very different numbers of rows."""

import re
import shutil
import warnings

import numpy as np
import pytest

from deadsalmon import audit, cli, find_groups, trusted_cv
from deadsalmon.testing import assert_not_inflated

AROUND = np.tile([0.49, 0.51], 10)
needs_a_sandbox = pytest.mark.skipif(not (shutil.which("sandbox-exec") or shutil.which("bwrap")), reason="no sandbox here")


def scores(*values):
    """A pipeline that gives these scores one after another, the first on the labels as given."""
    left = iter(values)
    return lambda X, y: next(left)


def twins(people=100, copied=30):
    """One row per person, and some people once more at the end."""
    X, y = np.random.default_rng(0).normal(size=(people, 10)), np.arange(people) % 2
    return np.vstack([X, X[:copied]]), np.r_[y, y[:copied]]


# --- people entered twice -------------------------------------------------------------------------------------------


def test_people_entered_twice_are_noticed_when_every_row_is_said_to_be_another_person():
    """check_groups=False is what the front page says for one row per person. It used to switch this check off."""
    X, y = twins()
    with pytest.warns(UserWarning, match="60 rows are exact copies of another row"):
        found = audit(scores(0.6, *AROUND), X, y, chance=0.5, check_groups=False)
    assert found.shared_copies == 60 and found.verdict == "cannot tell" and found.to_dict()["inflation_at_most"] is None
    with pytest.raises(AssertionError):
        assert_not_inflated(found)


def test_the_answer_about_copies_has_a_way_out_that_works():
    X, y = twins()
    with pytest.warns(UserWarning):
        found = audit(scores(0.6, *AROUND), X, y, chance=0.5, check_groups=False)
    advice, = (why for why in found.reasons() if "exact copies" in why)
    assert "groups=np.arange(len(y))" in advice and "check_groups=False" in advice
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = audit(scores(0.6, *AROUND), X, y, chance=0.5, groups=np.arange(len(y)), check_groups=False)
    assert found.verdict == "no inflation found" and found.shared_copies == 0


def test_a_margin_does_not_clear_people_entered_twice():
    X, y = twins()
    with pytest.warns(UserWarning):
        found = audit(scores(0.6, *(AROUND + 0.02)), X, y, chance=0.5, check_groups=False, min_inflation=0.05)
    assert found.above_chance and found.verdict == "cannot tell"


def test_a_leak_is_still_a_leak_when_people_were_entered_twice():
    X, y = twins()
    with pytest.warns(UserWarning):
        assert audit(scores(0.9, *(AROUND + 0.3)), X, y, chance=0.5, check_groups=False).verdict == "inflated"


def test_rows_of_one_person_may_be_equal_if_the_baseline_keeps_that_person_together():
    """An outcome that changes within a person, and measurements that do not."""
    pytest.importorskip("sklearn")
    from sklearn.linear_model import LogisticRegression

    person = np.repeat(np.arange(40), 4)
    X, y = np.random.default_rng(0).normal(size=(40, 10))[person], np.tile([0, 0, 1, 1], 40)
    baseline = trusted_cv(LogisticRegression(), scoring="roc_auc", groups=person)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert audit(scores(0.5, *AROUND), X, y, strata=person, chance=baseline, check_groups=False).shared_copies == 0
    X[8:12] = X[4:8]  # the second person is also the third
    with pytest.warns(UserWarning, match="8 rows are exact copies"):
        found = audit(scores(0.5, *AROUND), X, y, strata=person, chance=baseline, check_groups=False)
    assert found.shared_copies == 8 and found.verdict == "cannot tell"


def test_neighbouring_times_are_not_searched_for_copies():
    X, y = twins()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert audit(scores(0.5, *AROUND), X, y, order=np.arange(len(y)), chance=0.5, check_groups=False).shared_copies == 0


def copies(X, **given):
    """How many rows the audit calls exact copies, and what it says."""
    groups = given.get("groups")  # everyone has one outcome
    y = (np.arange(np.shape(X)[0]) if groups is None or isinstance(groups, str) else np.unique(groups, return_inverse=True)[1]) % 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = audit(scores(0.6, *AROUND), X, y, **{"chance": 0.5, "check_groups": False, **given})
    return found.shared_copies, found.verdict


def pupils(texts):
    """400 pupils at 40 schools. The only numbers are those of the school, and every pupil gave other answers."""
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    school = pd.DataFrame(rng.normal(size=(40, 4))[np.repeat(np.arange(40), 10)], columns=list("abcd"))
    return school.assign(**{f"answer{i}": rng.choice(["never", "rarely", "often", "always"], 400) for i in range(texts)})


@pytest.mark.parametrize("kind", ["str", "category"])
def test_rows_that_differ_in_a_text_column_are_not_copies(kind):
    X = pupils(12).astype({f"answer{i}": kind for i in range(12)})
    assert not X.duplicated().any()
    assert copies(X) == (0, "no inflation found") and find_groups(X).copies == 0


def test_copies_are_noticed_in_a_table_with_text_too():
    pd = pytest.importorskip("pandas")
    X = pupils(12)
    assert copies(pd.concat([X, X[:30]], ignore_index=True)) == (60, "cannot tell")
    texts = pupils(30).filter(like="answer")
    assert copies(pd.concat([texts, texts[:30]], ignore_index=True)) == (60, "cannot tell")
    texts.iloc[100:120] = "unknown"  # like a failed sample stored as zeros: such rows are not one person
    assert copies(pd.concat([texts, texts[:30]], ignore_index=True)) == (60, "cannot tell")


def test_rows_that_differ_in_a_mostly_empty_column_are_not_copies():
    rng = np.random.default_rng(0)
    X = np.hstack([rng.normal(size=(60, 6))[np.repeat(np.arange(60), 2)], np.full((120, 1), np.nan)])
    X[::2, 6] = np.arange(60)  # a finding that only the first row of each pair has
    assert copies(X) == (0, "no inflation found")
    X[:, 6] = np.nan
    assert copies(X) == (120, "cannot tell")


def test_rows_of_a_sparse_table_that_differ_in_a_rare_column_are_not_copies():
    sparse = pytest.importorskip("scipy.sparse")
    rng = np.random.default_rng(0)
    common, rare = rng.normal(size=(60, 20))[np.repeat(np.arange(60), 2)], np.eye(120)
    assert copies(sparse.csr_matrix(np.hstack([common, rare])))[0] == 0
    assert copies(sparse.csr_matrix(np.hstack([common, rare[np.repeat(np.arange(60), 2)]])))[0] == 120


@pytest.mark.parametrize("people", [200, 400])
def test_yes_and_no_as_two_columns_count_once(people):
    """14 questions with a column for yes and one for no. Some people give the same 14 answers by chance."""
    for table in range(10):
        yes = np.random.default_rng(table).integers(0, 2, (people, 14)).astype(float)
        assert copies(np.hstack([yes, 1 - yes]))[0] == 0


def clinic(visits=1, copied=20):
    """8 lab values, sex and smoking of 80 people, some of them entered again under another ID with the same visits. IDs are P0, P1, ..."""
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    who = np.repeat(np.arange(80), visits)
    X = pd.DataFrame(rng.normal(size=(len(who), 8)), columns=list("abcdefgh")).assign(sex=rng.choice(["f", "m"], 80)[who], smokes=rng.choice(["no", "yes"], 80)[who])
    again = who < copied
    number = np.r_[who, 80 + who[again]]
    return pd.concat([X, X[again]], ignore_index=True), number, np.array([f"P{i}" for i in number])


@pytest.mark.parametrize("visits", [1, 3])
@pytest.mark.parametrize("kind", ["text", "category", "number", "number read as text", "number for a text ID", "17 and 17b"])
def test_an_id_left_in_the_table_does_not_hide_people_entered_twice(visits, kind):
    """Someone who was entered twice has two IDs, so with the ID no two rows of theirs are equal. Many pipelines pick their columns from the whole table."""
    X, number, text = clinic(visits)
    column, groups = {"text": (text, text), "category": (text, text), "number": (number, number), "number read as text": (number.astype(str), number.astype(str)),
                      "number for a text ID": (number, number.astype(str)), "17 and 17b": (both := np.array([str(i) if i < 80 else f"{i - 80}b" for i in number]), both)}[kind]
    X = X.assign(patient=column).astype({"patient": "category"} if kind == "category" else {})
    assert copies(X, groups=groups, check_groups=True) == (40 * visits, "cannot tell")
    X, number, text = clinic(visits, copied=0)
    assert copies(X.assign(patient=number if column is number else text), groups=text, check_groups=True) == (0, "no inflation found")


def test_an_id_in_an_array_of_numbers_does_not_hide_people_entered_twice():
    X, number, _ = clinic(3)
    assert copies(np.column_stack([number, X[list("abcdefgh")]]), groups=number, check_groups=True) == (120, "cannot tell")


@pytest.mark.parametrize("name", ["barcode", "molecule", "row number"])
@pytest.mark.parametrize("given", [True, False], ids=["with groups", "one row each"])
def test_a_name_for_every_row_does_not_hide_people_entered_twice(name, given):
    X, _, text = clinic()
    X[name] = {"barcode": [f"B{i:04}" for i in range(100)], "molecule": [object() for _ in range(100)], "row number": np.arange(100) + 7}[name]
    assert copies(X, **(dict(groups=text, check_groups=True) if given else {})) == (40, "cannot tell")
    assert find_groups(X).copies == 40


@pytest.mark.parametrize("gap", [None, "", " "], ids=["None", "empty", "blank"])
@pytest.mark.parametrize("gaps", [1, 5])
@pytest.mark.parametrize("given", [True, False], ids=["with groups", "one row each"])
def test_an_id_with_gaps_does_not_hide_people_entered_twice(gap, gaps, given):
    """Few files have an e-mail address for everyone. On the command line, a gap is an empty text."""
    X, _, text = clinic()
    X["email"] = [gap if i % 20 == 3 and i < 20 * gaps else f"p{i}@example.org" for i in range(100)]
    assert copies(X, **(dict(groups=text, check_groups=True) if given else {})) == (40, "cannot tell")


@pytest.mark.parametrize("odd", [["<0.1"], ["?"], [""], ["<0.1", "<0.2", "n/a"]])
def test_a_measurement_with_an_odd_cell_is_no_id(odd):
    """160 cows on 12 farms. Only the milk is their own, and no two values are equal."""
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(12, 9))[np.arange(160) % 12]).assign(milk=[*odd, *rng.normal(size=160 - len(odd))])
    assert copies(X) == (0, "no inflation found") and copies(X, groups=np.arange(160), check_groups=True) == (0, "no inflation found")
    X, _, text = clinic()
    milk = [*rng.normal(size=80 - len(odd)), *odd]
    X["milk"] = milk + milk[:20]
    assert copies(X) == (40, "cannot tell") and copies(X, groups=text, check_groups=True) == (40, "cannot tell")


@pytest.mark.parametrize("kind", ["text", "number", "array"])
def test_strata_left_in_the_table_do_not_hide_people_entered_twice(kind):
    """The outcome changes within a person, so the person is the stratum. A script needs that column for its folds."""
    X, number, text = clinic(4)
    column = text if kind == "text" else number
    X = np.column_stack([number, X[list("abcdefgh")]]) if kind == "array" else X.assign(patient=column)
    assert copies(X, strata=column, chance=lambda X, y: 0.5) == (160, "cannot tell")


def test_infinite_values_give_no_warning():
    X, _ = twins()
    X[50:53, 2], X[60:62, 2] = np.inf, -np.inf
    X = np.vstack([X[:100], X[:30]])
    with pytest.warns(UserWarning) as told:
        assert audit(scores(0.6, *AROUND), X, np.arange(130) % 2, chance=0.5, check_groups=False).shared_copies == 60
    assert all("exact copies" in str(each.message) for each in told)


def test_the_answer_about_copies_says_that_ids_were_left_out():
    """Whoever looks for equal rows with the ID still in finds none."""
    X, _, text = clinic()
    with pytest.warns(UserWarning, match="40 rows are exact copies of a row in another group, IDs aside"):
        audit(scores(0.6, *AROUND), X.assign(patient=text), np.arange(100) % 2, groups=text, chance=0.5)


@pytest.mark.parametrize("given", [True, False], ids=["with groups", "one row each"])
@pytest.mark.parametrize("sorted_by_it", [True, False])
def test_people_who_differ_only_in_a_measured_whole_number_are_not_copies(given, sorted_by_it):
    """60 people in 6 regions with 5 numbers for each region, and an income that no two of them share."""
    pd = pytest.importorskip("pandas")
    rng, income = np.random.default_rng(0), np.arange(20_000, 80_000, 1000)
    X = pd.DataFrame(rng.normal(size=(6, 5))[np.arange(60) % 6]).assign(income=income if sorted_by_it else rng.permutation(income))
    assert copies(X, **(dict(groups=np.arange(60), check_groups=True) if given else {})) == (0, "no inflation found")


def test_a_note_that_only_some_rows_have_is_no_id():
    X, _, text = clinic()
    X["note"] = [f"note {i}" if i % 2 else None for i in range(100)]
    assert copies(X, groups=text, check_groups=True)[0] == 20  # the twins without a note


def test_a_table_of_names_only_has_no_copies():
    X, _, text = clinic()
    X = X[[]].assign(patient=text, barcode=[f"B{i}" for i in range(100)])
    assert copies(X, groups=text, check_groups=True) == (0, "no inflation found")
    found = audit(scores(0.6, *AROUND), X, np.arange(100) % 2, groups=text, chance=0.5)
    assert found.design["copies_compared"] is True


@pytest.mark.parametrize("value", [["a", "b"], np.zeros(3), {"a": 1}, {1, 2}], ids=["list", "array", "dict", "set"])
def test_a_column_of_lists_stops_nothing(value):
    """Tags, embeddings and parsed JSON cannot be compared as text can."""
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    person = np.repeat(np.arange(40), 3)
    X = pd.DataFrame(rng.normal(size=(40, 30))[person] + 0.1 * rng.normal(size=(120, 30))).assign(tags=[value] * 120)
    assert find_groups(X).suspicious and len(np.unique(find_groups(X).groups)) < 60
    with pytest.warns(UserWarning, match="look like repeats"):
        audit(scores(0.6, *AROUND), X, np.arange(120) % 2, chance=0.5)
    assert copies(X, groups="inferred", check_groups=True)[1] == "cannot tell"
    X, _, text = clinic()
    X["tags"] = [value] * 100
    assert copies(X, groups=text, check_groups=True) == (40, "cannot tell") and copies(X) == (40, "cannot tell")


@pytest.mark.parametrize("columns", [6, 20, 300])
@pytest.mark.parametrize("coded", [False, True], ids=["as text", "as 0 and 1"])
def test_failed_samples_stored_as_zeros_are_not_one_person(columns, coded):
    """They agree in every measurement, and often in sex and site too."""
    pd = pytest.importorskip("pandas")
    for table in range(5):
        rng = np.random.default_rng(table)
        X, sex = rng.normal(size=(100, columns)), rng.integers(0, 2, 100)
        X[:8] = 0
        X = pd.DataFrame(X).assign(sex=sex if coded else np.array(["m", "f"])[sex])
        assert copies(X) == (0, "no inflation found") and find_groups(X).copies == 0
        assert copies(pd.concat([X, X[50:60]], ignore_index=True)) == (20, "cannot tell")


def test_failed_samples_in_a_table_with_gaps_are_not_one_person():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 20))
    X[:, 10:][rng.random((100, 10)) < 0.1] = np.nan
    X[50:58] = 0
    assert copies(pd.DataFrame(X)) == (0, "no inflation found")


def test_people_who_answered_nothing_are_not_copies():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.choice(["never", "rarely", "often", "always"], (100, 12))).add_prefix("answer").assign(sex=rng.choice(["f", "m"], 100), site=rng.choice(list("abc"), 100))
    X.iloc[:2, :12], X.loc[:1, ["sex", "site"]] = None, ["f", "a"]
    assert copies(X) == (0, "no inflation found")


def test_an_answer_stored_as_label_and_as_code_counts_once():
    """7 questions with 4 answers. Some people give the same 7 answers by chance."""
    for table in range(10):
        answers = np.random.default_rng(table).integers(0, 4, (200, 7)).astype(float)
        assert copies(np.hstack([answers, 10 * answers]))[0] == 0


@pytest.mark.parametrize("make", [lambda rng: rng.normal(size=(100, 3)), lambda rng: rng.poisson(0.3, (100, 200)).astype(float)], ids=["three measurements", "counts, mostly zero"])
def test_copies_are_noticed_with_few_columns_and_among_many_zeros(make):
    X = make(np.random.default_rng(0))
    assert copies(np.vstack([X, X[:30]])) == (60, "cannot tell")


class OnlyAnArray:
    """Has a shape and becomes an array, as polars and pyarrow tables do, but has no columns to pick from."""

    def __init__(self, values):
        self.values, self.shape = np.array(values), np.shape(values)

    def __array__(self, dtype=None, copy=None):
        return np.array(self.values, dtype=dtype)


@pytest.mark.parametrize("store", [np.ndarray.tolist, list, lambda values: tuple(map(tuple, values)), OnlyAnArray], ids=["lists", "list of arrays", "tuples", "table of another library"])
def test_copies_are_found_in_tables_that_are_not_from_numpy_or_pandas(store):
    rng = np.random.default_rng(0)
    values = rng.normal(size=(60, 25))
    values = np.concatenate([values, values[:12]])
    assert find_groups(store(values)).copies == 24
    assert copies(store(values)) == (24, "cannot tell")
    number = rng.permutation(5000)[:72]
    assert copies(store(np.column_stack([number, values])), groups=number, check_groups=True) == (24, "cannot tell")


def test_equal_rows_are_equal_however_they_are_stored():
    """A second file can store zeros that the first leaves out, or its columns in another order."""
    sparse = pytest.importorskip("scipy.sparse")
    X = np.random.default_rng(0).poisson(1, (100, 30)).astype(float)
    row, column = (each.ravel() for each in np.indices((30, 30)))
    with_zeros = sparse.csr_matrix((X[:30].ravel(), (row, column)), shape=(30, 30))
    backwards = sparse.csr_matrix((X[:30, ::-1].ravel(), column[::-1].reshape(30, 30).ravel(), np.arange(0, 901, 30)), shape=(30, 30))
    assert (backwards.toarray() == X[:30]).all()
    for again in (with_zeros, backwards):
        assert copies(sparse.vstack([sparse.csr_matrix(X), again], format="csr")) == (60, "cannot tell")
    X, _ = twins()
    X[:, 0] = 0
    X[100:, 0] = -0.0
    assert copies(X) == (60, "cannot tell")


def test_the_number_of_copies_is_right():
    X, _ = twins()
    X = np.column_stack([X, np.full(130, np.nan)])
    noted = np.vstack([X, X[:10]])
    noted[130:, 10] = np.arange(10)  # ten more rows with a finding that their twins do not have
    assert copies(noted)[0] == 60
    again = twins()[0]
    nearly = again[:3].copy()
    nearly[:, 3] += 1  # a third record that nearly agrees leaves two of the pairs open
    assert copies(np.vstack([again, again[1:2], nearly]))[0] == 54


@pytest.mark.parametrize("nearly", [0, 1, 5])
def test_a_record_entered_again_with_one_value_changed_does_not_hide_the_copies(nearly):
    X, _ = twins()
    again = X[40:40 + nearly].copy()
    again[:, 3] += 1
    assert copies(np.vstack([X, again])) == (60, "cannot tell")


def test_copies_are_noticed_in_a_large_table_too():
    X, _ = twins(people=6000, copied=30)
    assert copies(X) == (60, "cannot tell")
    assert copies(np.vstack([X[:6000], X[:6000]])) == (12000, "cannot tell")
    X = np.random.default_rng(0).normal(size=(6000, 200))
    assert copies(np.vstack([X, X[:30]])) == (60, "cannot tell")


def test_few_rows_are_searched_however_many_columns_there_are(monkeypatch):
    monkeypatch.setattr("deadsalmon.groups.MAX_CELLS", 100)
    assert copies(twins()[0]) == (60, "cannot tell")


@pytest.mark.parametrize("X", [np.zeros((40, 2, 2)), ["CCO"] * 40, np.broadcast_to(np.arange(40.0)[:, None], (40, 300_000))], ids=["images", "text", "too large"])
def test_an_audit_says_when_it_could_not_look_for_copies(X, monkeypatch):
    monkeypatch.setattr("deadsalmon.groups.MAX_ROWS", 30)
    found = audit(scores(0.5, *AROUND), X, np.arange(40) % 2, chance=0.5, check_groups=False)
    assert found.verdict == "no inflation found" and found.design["copies_compared"] is False
    assert any("xact copies could not be looked for" in why for why in found.reasons())


def test_a_table_of_mostly_zeros_was_looked_at():
    sparse = pytest.importorskip("scipy.sparse")
    X = sparse.random(60, 400, density=0.02, format="csr", random_state=0)
    assert audit(scores(0.5, *AROUND), X, np.arange(60) % 2, chance=0.5, check_groups=False).design["copies_compared"] is True


def test_an_audit_that_looked_for_copies_does_not_say_that_it_could_not():
    X, y = twins(copied=0)
    for given, looked in ((dict(check_groups=False), True), (dict(groups=np.arange(100)), True), (dict(groups=np.arange(100), check_groups=False), None)):
        found = audit(scores(0.5, *AROUND), X, y, chance=0.5, **given)
        assert found.design["copies_compared"] is looked and "could not be looked for" not in str(found)


def test_ids_that_only_the_baseline_knows_do_not_hide_copies():
    """Whoever forgets `groups` and says check_groups=False shuffles single rows, whatever the baseline does."""
    pytest.importorskip("sklearn")
    from sklearn.linear_model import LogisticRegression

    X, y = twins()
    person = np.r_[np.arange(100), np.arange(30)]
    for groups in (None, person):
        with pytest.warns(UserWarning, match="60 rows are exact copies"):
            found = audit(scores(0.6, *AROUND), X, y, chance=trusted_cv(LogisticRegression(), scoring="roc_auc", groups=groups), check_groups=False)
        assert found.shared_copies == 60 and found.verdict == "cannot tell"


def test_people_entered_twice_at_the_same_site_are_noticed():
    pytest.importorskip("sklearn")
    from sklearn.linear_model import LogisticRegression

    X, _ = twins()
    site = np.r_[np.arange(100) // 20, np.arange(30) // 20]
    for chance in (lambda X, y: 0.5, trusted_cv(LogisticRegression(), scoring="roc_auc")):
        assert copies(X, strata=site, chance=chance) == (60, "cannot tell")


def test_the_advice_about_copies_fits_when_the_strata_are_the_individuals():
    """The outcome changes within a person and the measurements do not, so a person cannot get one value in `groups`."""
    pytest.importorskip("sklearn")
    from sklearn.linear_model import LogisticRegression

    person = np.repeat(np.arange(40), 4)
    X, y = np.random.default_rng(0).normal(size=(40, 10))[person], np.tile([0, 0, 1, 1], 40)
    with pytest.warns(UserWarning):
        found = audit(scores(0.5, *AROUND), X, y, strata=person, chance=lambda X, y: 0.5, check_groups=False)
    advice, = (why for why in found.reasons() if "exact copies" in why)
    assert "If the strata are the individuals, pass trusted_cv(..., groups=strata) as `chance`, and give copies one value in `strata`" in advice
    trusted = trusted_cv(LogisticRegression(), scoring="roc_auc", groups=person)
    assert copies(X, strata=person, chance=trusted)[0] == 0
    X[8:12], one = X[4:8], np.where(person == 2, 1, person)  # the second person is also the third
    assert copies(X, strata=person, chance=trusted)[0] == 8
    assert copies(X, strata=one, chance=trusted_cv(LogisticRegression(), scoring="roc_auc", groups=one))[0] == 0  # what the advice says
    said = cli._as_options(advice)
    assert "trusted_cv" not in said and "np.arange" not in said and "If the strata are the individuals" not in said and "--groups" in said and "`strata`" not in said
    X, y = twins()
    site = np.r_[np.arange(100) // 20, np.arange(30) // 20]
    for given in (dict(check_groups=False), dict(groups=np.arange(130), strata=site, chance=lambda X, y: 0.5)):  # the strata are no individuals here
        with pytest.warns(UserWarning) as told:
            found = audit(scores(0.6, *AROUND), X, y, **{"chance": 0.5, **given})
        assert found.shared_copies == 60 and "strata are the individuals" not in " ".join([*found.reasons(), *(str(each.message) for each in told)])


def test_copies_are_mentioned_once_if_nobody_said_who_is_who():
    X, y = twins()
    with pytest.warns(UserWarning) as told:
        found = audit(scores(0.6, *AROUND), X, y, chance=0.5)
    assert sum("exact copies" in str(each.message) for each in told) == 1 and found.shared_copies == 0


class Unreadable:
    """A table that breaks when it is read as numbers."""

    shape = (60, 3)

    def __array__(self, dtype=None, copy=None):
        raise RuntimeError("the file is closed")


@pytest.mark.parametrize("X", [Unreadable(), ["CCO"] * 60, [{"age": 3}] * 60], ids=["breaks", "text", "dicts"])
def test_the_search_for_copies_never_stops_an_audit(X):
    found = audit(scores(0.5, *AROUND), X, np.arange(60) % 2, chance=0.5, check_groups=False)
    assert found.verdict == "no inflation found" and found.design["copies_compared"] is False and "could not be looked for" in str(found)


def test_the_command_line_names_its_own_options_for_copies():
    X, y = twins()
    with pytest.warns(UserWarning) as told:
        found = audit(scores(0.6, *AROUND), X, y, chance=0.5, check_groups=False)
    for text in (str(told[0].message), *found.reasons()):
        said = cli._as_options(text)
        assert not any(word in said for word in ("np.arange", "check_groups", "`groups`")), said


def test_the_options_named_for_copies_exist(capsys):
    named = re.findall(r"--[a-z-]+", cli._as_options("pass groups=np.arange(len(y)) together with check_groups=False"))
    with pytest.raises(SystemExit):
        cli.main(["replay", "--help"])
    shown = capsys.readouterr().out
    assert "--hide" in named and all(option in shown for option in named)


# --- a score that never changes -------------------------------------------------------------------------------------


@pytest.mark.parametrize("score", [0.54, 1.0])
def test_a_score_that_never_changes_is_not_cleared_by_a_margin(score):
    found = audit(lambda X, y: score, np.zeros((60, 1)), np.arange(60) % 2, chance=score - 0.04, min_inflation=0.05, check_groups=False)
    assert found.verdict == "cannot tell" and "did not change" in found.reasons()[0]
    with pytest.raises(AssertionError):
        assert_not_inflated(found)


def test_a_score_that_never_changes_gets_no_limit_and_is_not_ignored():
    found = audit(lambda X, y: 0.54, np.zeros((60, 1)), np.arange(60) % 2, chance=0.5, min_inflation=0.05, check_groups=False)
    assert "ignored" not in str(found) and "at most" not in str(found) and found.to_dict()["inflation_at_most"] is None


def test_an_unclear_answer_gives_no_limit_for_an_excess_below_the_margin():
    """`inflation_at_most` is None then, so the text must not name a number either."""
    given = dict(strata=np.arange(60) // 30, check_groups=False, min_inflation=0.05)
    found = audit(scores(0.6, *(AROUND + 0.04)), np.zeros((60, 1)), np.arange(60) % 2, chance=0.5, **given)
    assert found.verdict == "cannot tell" and "so it is ignored" in str(found) and "at most about" not in str(found)


@pytest.mark.parametrize("score, said", [(1.0, "inflated"), (1 - 1e-16, "inflated"), (1 + 2e-16, "inflated"), (0.97, "cannot tell"), (1e-17, "cannot tell")])
def test_a_perfect_score_is_a_total_leak_even_if_it_is_off_by_rounding(score, said):
    found = audit(lambda X, y: score, np.zeros((60, 1)), np.arange(60) % 2, chance=0.0, check_groups=False)
    assert found.verdict == said


def test_a_small_excess_that_does_change_is_still_only_slight():
    found = audit(scores(0.6, *(AROUND + 0.04)), np.zeros((60, 1)), np.arange(60) % 2, chance=0.5, min_inflation=0.05, check_groups=False)
    assert found.verdict == "slightly above chance"


@needs_a_sandbox
def test_a_script_that_never_reads_its_table_fails_the_strict_check(tmp_path, capsys):
    (tmp_path / "analysis.py").write_text('import json, sys\njson.dump({"auc": 0.54}, open(sys.argv[2], "w"))\n')
    (tmp_path / "data.csv").write_text("outcome,age\n" + "".join(f"{i % 2},{i}\n" for i in range(40)))
    command = ["replay", str(tmp_path / "analysis.py"), str(tmp_path / "data.csv"), "--no-repeats", "--n-null", "3"]
    assert cli.main(command) == 0
    said = capsys.readouterr().out
    assert said.startswith("Cannot tell.") and "Does the script read the input file it is given?" in said
    assert cli.main([*command, "--strict"]) == 1


# --- people with very different numbers of rows ---------------------------------------------------------------------


def uneven(people=60, cases=6, seed=0):
    """People with 1 to 100 rows and few cases. The only feature is how many rows a person has."""
    rng = np.random.default_rng(seed)
    rows = np.exp(rng.uniform(0, np.log(100), people)).astype(int)
    person = np.repeat(np.arange(people), rows)
    return rows[person][:, None].astype(float), rng.permutation(np.arange(people) < cases).astype(int)[person], person


def auc_of_fewest_rows(X, y):
    """The AUC over rows of a rule that has learnt nothing: people with fewer rows score higher. No outcome is used, so nothing can leak."""
    case, other = X[y == 1, 0], X[y == 0, 0]
    return np.mean((case[:, None] < other) + 0.5 * (case[:, None] == other))


def explained(X, y, person, **given):
    """What the audit thinks that numbers of rows can explain."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return audit(scores(0.5, *AROUND), X, y, **{"groups": person, "chance": 0.5, **given}).uneven_rows


def test_an_auc_over_uneven_people_is_not_called_inflated():
    X, y, person = uneven()
    found = audit(auc_of_fewest_rows, X, y, groups=person, chance=0.5, n_null=100)
    assert found.flagged and found.inflation > 0.05  # clearly above 0.5, without any leak
    assert found.verdict == "cannot tell"
    advice, = (why for why in found.reasons() if "numbers of rows" in why)
    # a rule that ranks people by their rows gets there. A model that is trained on them mostly gets half as far
    assert f"one that only follows how many rows each one has can reach about {0.5 + found.uneven_rows:.3f} on shuffled outcomes with five folds" in advice
    assert "pass trusted_cv(...) with your groups as `chance`" in advice and "also pass balanced=False if your folds do not balance the classes" in advice and "accuracy" not in advice
    assert "If it counts each individual once, that cannot be the cause" in advice  # true of a score per person, which this number does not fit
    assert "--baseline" in cli._as_options(advice) and "trusted_cv" not in cli._as_options(advice) and "balanced=" not in cli._as_options(advice)


def test_if_the_healthy_are_rare_many_rows_lift_an_auc():
    """So the answer must not say that it is few rows."""
    X, y, person = uneven()
    few, many = (audit(lambda X, y, sign=sign: auc_of_fewest_rows(sign * X, y), X, 1 - y, groups=person, chance=0.5, n_null=100) for sign in (1, -1))
    assert few.inflation < -0.05 and many.inflation > 0.05 and many.verdict == "cannot tell"
    assert "few rows" not in str(many) and "how many rows each one has" in str(many)


def test_a_leak_beyond_what_uneven_people_explain_is_still_a_leak():
    X, y, person = uneven(cases=20)
    for excess in (0.2, 0.4):
        found = audit(scores(0.95, *(AROUND + explained(X, y, person) + excess)), X, y, groups=person, chance=0.5)
        assert found.uneven_rows > 0.02 and found.verdict == "inflated" and "numbers of rows" not in str(found)


def test_an_excess_that_more_folds_could_explain_comes_with_a_hint():
    """The number holds for five folds. A rule by number of rows gets further with ten, and nobody told the audit how many there are."""
    X, y, person = uneven()
    found = audit(scores(0.95, *(AROUND + explained(X, y, person) + 0.05)), X, y, groups=person, chance=0.5)
    assert found.verdict == "inflated"
    hint, = (why for why in found.reasons() if "numbers of rows" in why)
    assert "more than five folds" in hint and "do not balance the classes, such as GroupKFold" in hint and "one rare outcome of several" in hint
    assert "as many folds as your analysis" in hint and "also pass balanced=False if your folds do not balance the classes" in hint
    assert "--baseline" in cli._as_options(hint) and "trusted_cv" not in cli._as_options(hint) and "balanced=" not in cli._as_options(hint)


@pytest.mark.parametrize("folds", ["GroupKFold(5)", "GroupKFold(5, shuffle=True)", "ten folds"])
def test_the_hint_is_there_for_folds_that_let_numbers_of_rows_count_more(folds):
    """A rule by number of rows that cannot leak is called inflated with these folds. Then the answer must at least name the cause."""
    pytest.importorskip("sklearn")
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    X, y, person = uneven(people=80, cases=16)
    rng = np.random.default_rng(0)

    def rule(X, y):
        seed = int(rng.integers(2**31))
        if folds == "ten folds":
            fold = trusted_cv(LogisticRegression(), scoring="roc_auc", groups=person, folds=10, seed=seed)._folds(y, True)
            parts = [fold == k for k in range(10)]
        else:
            parts = [test for _, test in (GroupKFold(5, shuffle=True, random_state=seed) if "shuffle" in folds else GroupKFold(5)).split(X, y, person)]
        return np.mean([auc_of_fewest_rows(X[part], y[part]) for part in parts if len(np.unique(y[part])) == 2])

    found = audit(rule, X, y, groups=person, chance=0.5, n_null=50)
    assert found.flagged and "numbers of rows" in str(found)


def test_nearly_even_people_get_no_hint():
    person = np.repeat(np.arange(60), [9] * 30 + [10] * 30)
    y = (np.random.default_rng(0).permutation(60) < 20).astype(int)[person]
    found = audit(scores(0.95, *(AROUND + 0.1)), np.zeros((len(y), 1)), y, groups=person, chance=0.5)
    assert 0 < found.uneven_rows < 0.01 and found.verdict == "inflated" and "numbers of rows" not in str(found)


@pytest.mark.parametrize("extra, said", [(-0.05, "cannot tell"), (-0.003, "cannot tell"), (0.003, "cannot tell"), (0.03, "inflated")])
@pytest.mark.parametrize("margin", [0, 0.05])
def test_an_excess_must_clearly_exceed_what_uneven_people_explain(extra, said, margin):
    """The average of 20 shuffles can lie a little above it by luck. These scores vary by 0.01, so the bound is 0.004 lower."""
    X, y, person = uneven()
    found = audit(scores(0.95, *(AROUND + explained(X, y, person) + extra)), X, y, groups=person, chance=0.5, min_inflation=margin)
    assert found.verdict == said and 0.003 < found.null_scores.mean() - found.lower_bound < 0.006


def group_folds(rows, cases, rng, folds=5):
    """The average AUC over folds of whole people that trusted_cv makes, if people with fewer rows score higher."""
    from sklearn.linear_model import LogisticRegression

    person = np.repeat(np.arange(len(rows)), rows)
    y = (rng.permutation(len(rows)) < cases).astype(int)[person]
    fold = trusted_cv(LogisticRegression(), scoring="roc_auc", groups=person, seed=int(rng.integers(2**31)))._folds(y, True)
    return np.mean([auc_of_fewest_rows(rows[person][fold == k][:, None], y[fold == k]) for k in range(folds)])


@pytest.mark.parametrize("rows, cases", [([200] * 5 + [5] * 55, 12), (np.unique(uneven()[2], return_counts=True)[1], 6)], ids=["five very big people", "1 to 100 rows"])
def test_what_uneven_people_explain_agrees_with_real_folds(rows, cases):
    """Folds of whole people spread the big ones out, and then every fold has some."""
    pytest.importorskip("sklearn")
    rows, rng = np.array(rows), np.random.default_rng(0)
    person = np.repeat(np.arange(len(rows)), rows)
    y = (rng.permutation(len(rows)) < cases).astype(int)[person]
    real = np.mean([group_folds(rows, cases, rng) for _ in range(300)]) - 0.5
    assert explained(np.zeros((len(y), 1)), y, person) == pytest.approx(real, abs=0.04)


def test_the_names_of_the_people_do_not_matter():
    X, y, person = uneven()
    renamed = np.random.default_rng(1).permutation(60)[person]
    assert explained(X, y, person) == explained(X, y, person) == explained(X, y, renamed)


@pytest.mark.parametrize("cases", [4, 6])
def test_the_rarer_outcome_can_have_either_code(cases):
    X, y, person = uneven(cases=cases)
    one, zero = explained(X, y, person), explained(X, 1 - y, person)
    assert one > 0.1 and zero == pytest.approx(one, abs=0.03)


@pytest.mark.parametrize("sizes", [(45, 39, 6), (6, 39, 45)])
def test_one_rare_outcome_of_three_counts_as_much_as_in_an_average(sizes):
    """The usual score is the average over the outcomes, and only one of its three parts is about the rare one."""
    X, _, person = uneven(people=100)
    ten = np.random.default_rng(0).permutation(np.repeat(np.arange(10), [15] * 6 + [3, 3, 2, 2]))[person]
    assert explained(X, ten, person) > 0.02
    X, _, person = uneven(people=90)
    y = np.random.default_rng(0).permutation(np.repeat([0, 1, 2], sizes))[person]
    rare = explained(X, (y == np.argmin(sizes)).astype(int), person)
    assert rare > 0.1 and rare / 3 - 0.01 < explained(X, y, person) < rare / 2


def test_a_leak_in_an_average_over_three_outcomes_is_still_a_leak():
    rng = np.random.default_rng(0)
    person = np.repeat(np.arange(80), rng.integers(2, 9, 80))
    y = rng.permutation(np.repeat([0, 1, 2], [37, 37, 6]))[person]
    found = audit(scores(0.9, *(AROUND + 0.075)), np.zeros((len(y), 1)), y, groups=person, chance=0.5)
    assert found.verdict == "inflated"


def test_a_leak_in_an_average_over_four_columns_is_still_a_leak():
    rng = np.random.default_rng(0)
    person = np.repeat(np.arange(80), np.minimum(rng.geometric(0.2, 80), 30))
    y = np.stack([(rng.permutation(80) < cases).astype(int)[person] for cases in (32, 32, 32, 10)], axis=1)
    found = audit(scores(0.9, *(AROUND + 0.05)), np.zeros((len(y), 1)), y, groups=person, chance=0.5)
    assert found.verdict == "inflated"


def test_every_outcome_column_counts_by_itself():
    """Two common diagnoses that nearly always come together. Having only one of them is rare, but no AUC is about that."""
    X, y, person = uneven(people=80, cases=40)
    names = np.unique(person)
    other = np.array([y[person == name][0] for name in names])
    other[[np.flatnonzero(other == 1)[0], np.flatnonzero(other == 0)[0]]] = 0, 1
    both = np.stack([y, other[person]], axis=1)
    assert explained(X, both, person) < 0.03
    many = np.stack([(np.random.default_rng(i).permutation(80) < 8).astype(int)[person] for i in range(5)], axis=1)
    assert explained(X, many, person) > 0.1  # more than ten combinations, but two outcomes per column


def test_uneven_people_count_however_the_groups_are_given():
    X, y, person = uneven()
    assert explained(X, y, person, check_groups=False) > 0.1 and explained(X, y, person, strata=person % 2) > 0.1
    X = np.random.default_rng(0).normal(size=(60, 40))[person]
    assert explained(X + 0.1 * np.random.default_rng(1).normal(size=X.shape), y, "inferred") > 0.1


def test_nearly_equal_numbers_of_rows_explain_nothing():
    person = np.repeat(np.arange(60), [9] * 50 + [10] * 10)
    assert explained(np.zeros((len(person), 1)), (np.random.default_rng(0).permutation(60) < 6).astype(int)[person], person) < 0.05


def test_numbers_of_rows_do_not_matter_for_a_number_as_outcome_or_along_time():
    X, _, person = uneven()
    assert explained(X, np.random.default_rng(0).normal(size=60)[person], person) == 0
    series = np.repeat(np.arange(3), [20, 60, 200])
    assert explained(np.zeros((280, 1)), (np.arange(280) % 9 == 0).astype(int), series, order=np.arange(280)) == 0


def test_guessed_groups_are_not_asked_for_a_baseline_with_groups():
    """Whoever let the audit guess has no groups to pass."""
    X, y, person = uneven()
    X = np.random.default_rng(0).normal(size=(60, 40))[person] + 0.1 * np.random.default_rng(1).normal(size=(len(y), 40))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for excess, said in ((0.05, "cannot tell"), (0.25, "inflated")):
            found = audit(scores(0.6, *(AROUND + excess)), X, y, groups="inferred", chance=0.5)
            assert found.verdict == said and "numbers of rows" in str(found) and "with your groups" not in str(found)


def test_numbers_of_rows_are_not_named_where_they_cannot_be_the_cause():
    X, y, person = uneven()
    same = audit(lambda X, y: 0.56, X, y, groups=person, chance=0.5)
    assert same.verdict == "cannot tell" and same.uneven_rows > 0.1 and "numbers of rows" not in str(same)
    six = np.repeat(np.arange(6), [1, 2, 30, 3, 40, 2])  # so few people that a baseline does not settle it either
    few = audit(scores(0.6, *(AROUND + 0.05)), np.zeros((78, 1)), np.isin(six, [1, 4]).astype(int), groups=six, chance=0.5)
    assert few.few_arrangements and few.uneven_rows > 0.05 and "numbers of rows" not in str(few) and "only more individuals help" in str(few)


def test_the_question_about_chance_says_when_balanced_accuracy_is_not_one_half():
    """A fold without a case scores high for a model that never predicts one. GroupKFold makes such folds."""
    X, y = twins(copied=0)
    found = audit(scores(0.9, *(AROUND + 0.1)), X, y, chance=0.5, check_groups=False)
    assert found.verdict == "inflated" and "1 / classes for balanced accuracy if every fold has all classes" in str(found)


def test_what_uneven_people_explain_is_right_for_three_people():
    """Worked out by hand. The case has 100 rows: 0. It has one row: it beats the 100 and ties with the other one, 100.5 of 101."""
    person = np.repeat([0, 1, 2], [100, 1, 1])
    found = audit(scores(0.5, *AROUND), np.zeros((102, 1)), (person == 1).astype(int), groups=person, chance=0.5)
    assert found.uneven_rows == pytest.approx(2 / 3 * 100.5 / 101 - 0.5, abs=0.03)


@pytest.mark.parametrize("given", [
    dict(groups=np.repeat(np.arange(30), 4)), dict(check_groups=False), dict(groups=uneven()[2][:120], chance=0.3),
    dict(groups=uneven()[2][:120], chance=lambda X, y: 0.5)], ids=["even", "one row each", "another score", "a baseline"])
def test_uneven_people_only_matter_for_an_auc_against_a_fixed_number(given):
    given = {"chance": 0.5, **given}
    y = given.get("groups", np.arange(120)) % 4 == 0
    assert audit(scores(0.5, *AROUND), np.zeros((120, 1)), y.astype(int), **given).uneven_rows == 0


def test_with_as_many_cases_as_others_uneven_people_hardly_matter():
    few, half = (audit(scores(0.5, *AROUND), *(data := uneven(cases=cases))[:2], groups=data[2], chance=0.5).uneven_rows for cases in (6, 30))
    assert half < 0.03 < 0.1 < few


def test_a_baseline_with_unbalanced_folds_settles_it_for_group_folds():
    """GroupKFold leaves the rarer outcome uneven, and that lifts a rule by number of rows further than balanced folds do."""
    pytest.importorskip("sklearn")
    from sklearn.base import BaseEstimator, ClassifierMixin
    from sklearn.model_selection import GroupKFold

    class FewestRows(ClassifierMixin, BaseEstimator):
        def fit(self, X, y):
            self.classes_ = np.unique(y)
            return self

        def decision_function(self, X):
            return -X[:, 0]

    rows = np.random.default_rng(0).integers(1, 60, 80)
    person = np.repeat(np.arange(80), rows)
    X, y = rows[person][:, None].astype(float), (np.random.default_rng(1).permutation(80) < 30).astype(int)[person]
    seeds = iter(range(1000))

    def rule(X, y):
        return np.mean([auc_of_fewest_rows(X[test], y[test]) for _, test in GroupKFold(5, shuffle=True, random_state=next(seeds)).split(X, y, person)])

    trusted = trusted_cv(FewestRows(), scoring="roc_auc", groups=person, balanced=False)
    assert audit(rule, X, y, groups=person, chance=trusted, n_null=50).verdict != "inflated"


def test_a_baseline_settles_what_uneven_people_leave_open():
    pytest.importorskip("sklearn")
    from sklearn.linear_model import LogisticRegression

    X, y, person = uneven(people=80, cases=16)
    X = np.hstack([np.log(X), np.random.default_rng(1).normal(size=(80, 30))[person]])
    model = LogisticRegression(max_iter=300)
    trusted, seen = trusted_cv(model, scoring="roc_auc", groups=person), iter(range(1000))

    def sound(X, y):
        return trusted_cv(model, scoring="roc_auc", groups=person, seed=1000 + next(seen))(X, y)

    def leaky(X, y):  # chooses its columns on all rows
        best = np.argsort(-np.abs(np.nan_to_num(np.corrcoef(X.T, y)[-1, :-1])))[:5]
        return sound(X[:, best], y)

    assert audit(sound, X, y, groups=person, chance=trusted).verdict != "inflated"
    assert audit(leaky, X, y, groups=person, chance=trusted).verdict == "inflated"
