"""Data goes in as people have it: AnnData objects, torch tensors, also on a graphics card, and lists of molecules."""

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import scipy.sparse

from deadsalmon import audit, check_future, find_groups, shuffle_labels, trusted_cv
from deadsalmon.groups import neighbours_alike

rng = np.random.default_rng(0)
PERSON = np.repeat(np.arange(40), 4)
SICK = PERSON % 2
VALUES = (rng.normal(size=(40, 60))[PERSON] + rng.normal(size=(160, 60)) / 5).astype("float32")
TWO_NAMES = np.where(np.arange(160) % 4 < 2, PERSON, PERSON + 100)  # everyone has two IDs


class Tensor:
    """Stands in for a torch tensor on a graphics card, which GitHub's computers lack: numpy cannot read it before `detach` and `cpu`."""

    def __init__(self, values, here=False):
        self.values, self.here, self.shape = np.asarray(values), here, np.shape(values)

    def __array__(self, dtype=None, copy=None):
        if not self.here:
            raise RuntimeError("Can't call numpy() on Tensor that requires grad")
        return np.array(self.values, dtype=dtype)

    def __len__(self):
        return len(self.values)

    def __getitem__(self, rows):
        return Tensor(self.values[rows], self.here)

    def detach(self):
        return self

    def cpu(self):
        return Tensor(self.values, here=True)


class Cells:
    """Stands in for an AnnData object, which is not installed on GitHub: a table in `X`, facts about its rows in `obs`."""

    isbacked = False

    def __init__(self, X):
        self.X, self.obs, self.obs_names, self.shape = X, None, None, X.shape

    def __getitem__(self, rows):
        return Cells(self.X[rows])


def real_cells(X):
    return pytest.importorskip("anndata").AnnData(X)


def real_tensor(X):
    return pytest.importorskip("torch").tensor(X, requires_grad=np.asarray(X).dtype.kind == "f")


def tensor_on_a_card(X):
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available() and not torch.cuda.is_available():
        pytest.skip("no graphics card here")
    return torch.tensor(X, device="cuda" if torch.cuda.is_available() else "mps")


TABLES = {"cells": Cells, "sparse cells": lambda X: Cells(scipy.sparse.csr_matrix(X)), "tensor": Tensor, "AnnData": real_cells,
          "sparse AnnData": lambda X: real_cells(scipy.sparse.csr_matrix(X)), "torch": real_tensor, "torch on a card": tensor_on_a_card}
each_table = pytest.mark.parametrize("make", TABLES.values(), ids=TABLES)
each_tensor = pytest.mark.parametrize("make", [Tensor, real_tensor, tensor_on_a_card], ids=["tensor", "torch", "torch on a card"])


def honest(X, y):
    """Scores at chance, whatever it is given."""
    return 0.5 + 0.01 * (np.mean(y[: len(y) // 2]) - np.mean(y[len(y) // 2:]))


@each_table
def test_repeats_are_found_in_it_as_in_the_plain_numbers(make):
    plain, found = find_groups(VALUES), find_groups(make(VALUES))
    assert plain.suspicious and found.checked
    assert np.array_equal(found.groups, plain.groups)
    assert neighbours_alike(make(VALUES), np.arange(160)) == neighbours_alike(VALUES, np.arange(160)) is True


@each_table
def test_one_person_under_two_names_is_noticed_in_it(make):
    with pytest.warns(UserWarning, match="look like another group"):
        result = audit(honest, make(VALUES), SICK, groups=TWO_NAMES, chance=0.5)
    assert result.verdict == "cannot tell"


@each_table
def test_repeats_can_be_guessed_from_it(make):
    assert audit(honest, make(VALUES), SICK, groups="inferred", chance=0.5).design["groups"] == "guessed"


def test_a_table_that_stays_on_the_disk_is_not_read_as_a_whole():
    class Disk(Cells):
        isbacked = True

        @property
        def X(self):
            raise AssertionError("read")

        @X.setter
        def X(self, values):
            pass

    result = audit(honest, Disk(VALUES), SICK, groups=PERSON, chance=0.5)
    assert result.design["groups_compared"] is False


@each_tensor
def test_outcomes_groups_and_sites_can_be_tensors(make):
    seen = []
    site = np.repeat([0, 1], 80)

    def keeps(X, y):
        seen.append(y)
        return honest(X, y)

    given = audit(keeps, VALUES, make(SICK), groups=make(PERSON), strata=make(site), chance=0.5)
    plain = audit(honest, VALUES, SICK, groups=PERSON, strata=site, chance=0.5)
    assert np.array_equal(given.null_scores, plain.null_scores)
    assert all(type(y) is np.ndarray for y in seen)
    assert np.array_equal(shuffle_labels(make(SICK), 1, groups=make(PERSON)), shuffle_labels(SICK, 1, groups=PERSON))


@each_tensor
def test_times_can_be_tensors(make):
    time = np.arange(160)
    given = audit(honest, VALUES, make(SICK), order=make(time), check_groups=False, chance=0.5)
    assert np.array_equal(given.null_scores, audit(honest, VALUES, SICK, order=time, check_groups=False, chance=0.5).null_scores)

    def yesterday(X, y):
        return np.concatenate([[0], y[:-1]])

    assert str(check_future(yesterday, VALUES, make(SICK), order=make(time))) == str(check_future(yesterday, VALUES, SICK, order=time))


@each_tensor
def test_a_trusted_baseline_takes_groups_as_a_tensor(make):
    from sklearn.linear_model import LogisticRegression

    scores = [trusted_cv(LogisticRegression(), scoring="roc_auc", groups=groups)(VALUES, SICK) for groups in (PERSON, make(PERSON))]
    assert scores[0] == scores[1]


def test_outcomes_in_a_table_of_one_column_say_how_to_flatten_them():
    with pytest.raises(ValueError, match=r"shape \(160, 1\).*y\.ravel\(\)"):
        audit(honest, VALUES, SICK[:, None], groups=PERSON, chance=0.5)


def test_without_scikit_learn_a_trusted_baseline_says_what_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "sklearn", None)
    monkeypatch.setitem(sys.modules, "sklearn.base", None)
    with pytest.raises(ImportError, match="pip install scikit-learn"):
        trusted_cv(SimpleNamespace(fit=None), scoring="f1")


class PartOfCells(Cells):
    """Like a subset of an AnnData object: `deepcopy` gives everyone, and only `copy` gives the subset."""

    def __deepcopy__(self, known):
        raise AssertionError("the whole object was copied")

    def copy(self):
        return Cells(self.X.copy())


def test_a_part_of_an_anndata_object_is_copied_by_its_own_copy():
    def check(X, y):
        assert type(X) is Cells
        return honest(X, y)

    audit(check, PartOfCells(VALUES), SICK, groups=PERSON, chance=0.5, n_null=3)


def test_each_run_gets_its_own_copy_of_a_part_of_an_anndata_object():
    anndata = pytest.importorskip("anndata")
    everyone = anndata.AnnData(VALUES, obs=pd.DataFrame({"sick": SICK}, index=[f"cell{i}" for i in range(160)]))
    part = everyone[40:120]

    def spoils(X, y):
        assert X.shape == (80, 60) and np.array_equal(np.asarray(X.X), VALUES[40:120])
        X.X = np.zeros((80, 60))
        return honest(X, y)

    audit(spoils, part, SICK[40:120], groups=PERSON[40:120], chance=0.5, n_null=3)


class Images:
    """Like a dataset of PyTorch or HuggingFace: it loads a row only when asked."""

    column_names = ["image"]

    def __len__(self):
        return 160

    def __getitem__(self, row):
        raise AssertionError("an image was loaded")


class ImagesWithAShape(Images):
    shape = (160, 1)


@pytest.mark.parametrize("dataset", [Images(), ImagesWithAShape()], ids=["PyTorch", "HuggingFace"])
@pytest.mark.parametrize("groups", [None, PERSON], ids=["no groups", "groups"])
def test_no_check_loads_a_dataset_that_loads_its_rows_when_asked(dataset, groups):
    result = audit(honest, dataset, SICK, groups=groups, chance=0.5)
    assert result.design["groups_compared"] is (None if groups is None else False)
    with pytest.raises(TypeError, match="not a table of numbers"):
        find_groups(dataset)


def test_molecules_can_be_given_as_a_list():
    Chem = pytest.importorskip("rdkit.Chem")
    molecules = [Chem.MolFromSmiles("C" * (1 + i % 9) + "O" * (i % 2)) for i in range(40)]
    result = audit(lambda X, y: honest([m.GetNumAtoms() for m in X], y), molecules, np.arange(40) % 2, check_groups=False, chance=0.5)
    assert result.verdict != "inflated"


class Named:
    """Has rows with names, like an AnnData object, but no table in `X`: MuData, which holds several tables, is such an object."""

    def __init__(self):
        self.obs, self.obs_names, self.shape = None, None, (160, 60)

    def __len__(self):
        return 160


@pytest.mark.parametrize("groups", [None, PERSON], ids=["no groups", "groups"])
def test_an_object_with_named_rows_but_no_table_is_not_compared(groups):
    result = audit(honest, Named(), SICK, groups=groups, chance=0.5)
    assert result.design["groups_compared"] is (None if groups is None else False)


def test_a_table_with_columns_called_obs_and_obs_names_is_a_plain_table():
    table = pd.DataFrame(VALUES, columns=["obs", "obs_names", *range(58)])
    assert np.array_equal(find_groups(table).groups, find_groups(VALUES).groups)


def test_a_table_that_is_read_piece_by_piece_is_not_read_as_a_whole():
    class Pieces:
        """Like the arrays of dask, which `anndata.experimental.read_lazy` uses."""

        shape, dask = (160, 60), {}

        def __array__(self, dtype=None, copy=None):
            raise AssertionError("read")

    assert audit(honest, Cells(Pieces()), SICK, groups=PERSON, chance=0.5).design["groups_compared"] is False


class ShortTensor(Tensor):
    """In bfloat16, a number format of graphics cards that numpy does not have."""

    dtype = "torch.bfloat16"

    def __array__(self, dtype=None, copy=None):
        raise TypeError("Got unsupported ScalarType BFloat16")

    def __getitem__(self, rows):
        return ShortTensor(self.values[rows])

    def cpu(self):
        return self

    def float(self):
        return Tensor(self.values, here=True)


def real_short_tensor(X):
    torch = pytest.importorskip("torch")
    return torch.tensor(X).to(torch.bfloat16)


@pytest.mark.parametrize("make", [ShortTensor, real_short_tensor], ids=["tensor", "torch"])
def test_tensors_in_a_number_format_that_numpy_lacks_are_read_too(make):
    with pytest.warns(UserWarning, match="look like another group"):
        assert audit(honest, make(VALUES), SICK, groups=TWO_NAMES, chance=0.5).verdict == "cannot tell"
    assert np.array_equal(shuffle_labels(make(SICK), 1, groups=PERSON), shuffle_labels(SICK, 1, groups=PERSON))


def test_images_on_a_graphics_card_are_not_copied_for_the_checks():
    class Pictures(Tensor):
        def __getitem__(self, rows):
            return Pictures(self.values[rows])

        def detach(self):
            raise AssertionError("copied")

    pictures = Pictures(np.zeros((160, 3, 8, 8)))
    assert audit(honest, pictures, SICK, groups=PERSON, chance=0.5).design["groups_compared"] is False


def test_masked_outcomes_and_ids_count_as_missing():
    hidden = np.isin(np.arange(160), [3, 4])
    with pytest.raises(ValueError, match="no label"):
        audit(honest, VALUES, np.ma.array(SICK, mask=hidden), groups=PERSON, chance=0.5)
    with pytest.raises(ValueError, match="missing|no group|no ID"):
        audit(honest, VALUES, SICK, groups=np.ma.array(PERSON, mask=hidden), chance=0.5)
    audit(honest, VALUES, np.ma.array(SICK), groups=np.ma.array(PERSON), chance=0.5)


def test_ids_that_could_not_be_compared_say_that_a_table_in_memory_is_needed():
    result = audit(honest, Images(), SICK, groups=PERSON, chance=0.5)
    assert "That needs a table of numbers in memory with at least 20 usable columns, 20 to 5,000 individuals and no `order`." in str(result)


def test_a_leak_through_the_outcome_inside_the_object_shows_once_the_given_outcome_is_put_there():
    from sklearn.feature_selection import SelectKBest
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    sick = np.arange(80) % 2
    cells = Cells(np.random.default_rng(0).normal(size=(80, 1000)))
    cells.obs = {"disease": sick}
    draw = np.random.default_rng(1)  # new folds in each call, and the same in each run of this test

    def leaky(X, y, given):
        if given:
            X.obs["disease"] = y
        best = SelectKBest(k=20).fit_transform(X.X, X.obs["disease"])  # leak: it sees the test rows
        folds = StratifiedKFold(5, shuffle=True, random_state=int(draw.integers(1e9)))
        return cross_val_score(LogisticRegression(), best, y, cv=folds, scoring="roc_auc").mean()

    assert audit(lambda X, y: leaky(X, y, given=False), cells, sick, chance=0.5).verdict != "inflated"  # why the guide has this rule
    assert audit(lambda X, y: leaky(X, y, given=True), cells, sick, chance=0.5).verdict == "inflated"
    assert np.array_equal(cells.obs["disease"], sick)
