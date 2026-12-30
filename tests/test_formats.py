"""Data goes in as people have it: AnnData objects, torch tensors, also on a graphics card, and lists of molecules."""

import sys
import tempfile
from pathlib import Path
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


# Data that cannot be copied whole, because a part of it is an open file


class File:
    """Stands in for what an AnnData object knows about its file."""

    def __init__(self, cells, filename, mode):
        self.cells, self.filename, self._filemode = cells, filename, mode


class OnDisk(Cells):
    """Stands in for an AnnData object whose table stays in its file: it refuses to be copied, and the file has a mode."""

    isbacked = True

    def __init__(self, X, mode="r"):
        super().__init__(X)
        self.obs, self.var = pd.DataFrame({"sick": SICK}), pd.DataFrame(index=range(X.shape[1]))
        self.uns, self.file = {"colours": ["red", "blue"]}, File(self, "cells.h5ad", mode)
        self.obsm = self.varm = self.obsp = self.varp = self.layers = {}

    def copy(self):
        raise ValueError("To copy an AnnData object in backed mode, pass a filename")

    def __deepcopy__(self, known):
        raise TypeError("h5py objects cannot be pickled")


def real_on_disk(X, mode="r"):
    anndata = pytest.importorskip("anndata")
    path = Path(tempfile.mkdtemp()) / "cells.h5ad"
    cells = anndata.AnnData(X, obs=pd.DataFrame({"sick": SICK}, index=[f"cell{i}" for i in range(len(X))]))
    cells.uns["colours"] = ["red", "blue"]
    cells.write_h5ad(path)
    return anndata.read_h5ad(path, backed=mode)


on_disk = pytest.mark.parametrize("make", [OnDisk, real_on_disk], ids=["cells", "AnnData"])


def fills_in_the_outcome(X, y):
    """What the guide says to do. It also checks that no earlier run left anything behind."""
    assert np.array_equal(X.obs["sick"], SICK) and list(X.uns["colours"]) == ["red", "blue"] and list(X.obs) == ["sick"]
    X.obs["sick"], X.obs["new"], X.uns["colours"] = y, 1, []
    return honest(X, X.obs["sick"].to_numpy())


@on_disk
def test_your_outcomes_stay_as_they_are_when_the_table_stays_on_the_disk(make, recwarn):
    cells = make(VALUES)
    audit(fills_in_the_outcome, cells, SICK, groups=PERSON, chance=0.5)
    audit(lambda X, y: fills_in_the_outcome(X["cells"], y), {"cells": cells}, SICK, groups=PERSON, chance=0.5)
    assert np.array_equal(cells.obs["sick"], SICK) and list(cells.obs) == ["sick"] and list(cells.uns["colours"]) == ["red", "blue"]
    assert not [each for each in recwarn if "copied" in str(each.message) or "file" in str(each.message)]


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
def test_every_part_that_lies_in_memory_is_copied_when_the_table_stays_on_the_disk(sparse, tmp_path, recwarn):
    anndata = pytest.importorskip("anndata")
    table = scipy.sparse.csr_matrix(VALUES) if sparse else VALUES
    names = [f"cell{i}" for i in range(160)]
    cells = anndata.AnnData(table, obs=pd.DataFrame({"sick": SICK}, index=names), layers={"raw": table.copy()}, obsm={"map": np.ones((160, 2))},
                            varm={"weights": np.ones((60, 2))}, obsp={"near": np.eye(160)}, varp={"near": np.eye(60)}, uns={"how": {"steps": np.ones(3)}})
    cells.raw = cells.copy()
    cells.write_h5ad(tmp_path / "cells.h5ad")
    cells = anndata.read_h5ad(tmp_path / "cells.h5ad", backed="r")
    cells.obsm["notes"] = pd.DataFrame({"group": np.ones(160)}, index=names)  # added after reading, with a name that says nothing about files

    def spoils(X, y):
        assert X.isbacked and X[:3].to_memory().shape == (3, 60)
        X.obs["sick"], X.var["new"], X.obsm["notes"]["group"], X.uns["how"]["steps"][0] = y, 1, 0, 7
        for part, shape in ((X.layers, (160, 60)), (X.obsm, (160, 2)), (X.varm, (60, 2)), (X.obsp, (160, 160)), (X.varp, (60, 60))):
            assert "new" not in part
            part["new"] = np.zeros(shape)
        X.obsm["map"][:], X.varm["weights"][:] = 0, 0
        assert "new" not in X.raw.var and X.raw.X.shape == (160, 60)
        X.raw.var["new"], X.raw.varm["weights"][:] = 1, 0
        return honest(X, y)

    audit(spoils, cells, SICK, groups=PERSON, chance=0.5, n_null=3)
    assert np.array_equal(cells.obs["sick"], SICK) and "new" not in cells.var and "new" not in cells.raw.var
    assert not any("new" in part for part in (cells.layers, cells.obsm, cells.varm, cells.obsp, cells.varp))
    assert (cells.obsm["map"] == 1).all() and (cells.varm["weights"] == 1).all() and (cells.raw.varm["weights"] == 1).all() and (cells.obsm["notes"]["group"] == 1).all() and cells.uns["how"]["steps"][0] == 1
    assert not [each for each in recwarn if "copied" in str(each.message) or "file" in str(each.message)]


def fills_in_by(way):
    def fills_in(X, y):
        assert np.array_equal(X.obs["sick"], SICK[40:120]) and list(X.obs) == ["sick"] and list(X.uns["colours"]) == ["red", "blue"] and "new" not in X.var
        X.var.insert(0, "new", 1)
        if way == "loc":
            X.obs.loc[:, "sick"] = y
        elif way == "iloc":
            X.obs.iloc[:, 0] = y
        elif way == "some rows":
            X.obs.loc[X.obs["sick"].to_numpy() != y, "sick"] = 1 - X.obs["sick"]
        X.uns["colours"][0] = "green"
        assert np.array_equal(X.obs["sick"], y)
        return honest(np.asarray(X.X), X.obs["sick"].to_numpy())
    return fills_in


@pytest.mark.parametrize("way", ["loc", "iloc", "some rows"])
def test_your_outcomes_stay_as_they_are_in_a_part_of_an_object_on_the_disk(way, recwarn):
    """People drop bad cells first, as in cells[cells.obs["good"]]. Such a part refuses some changes by itself, and lets others through."""
    cells = real_on_disk(VALUES)
    part = cells[np.arange(160)[40:120]]
    audit(fills_in_by(way), part, SICK[40:120], groups=PERSON[40:120], chance=0.5)
    assert np.array_equal(part.obs["sick"], SICK[40:120]) and np.array_equal(cells.obs["sick"], SICK) and list(cells.obs) == list(part.obs) == ["sick"]
    assert list(cells.uns["colours"]) == list(part.uns["colours"]) == ["red", "blue"] and "new" not in cells.var and "new" not in part.var
    assert np.array_equal(np.asarray(part.X), VALUES[40:120])
    assert not [each for each in recwarn if "copied" in str(each.message) or "file" in str(each.message)]


def test_a_part_of_an_object_on_the_disk_keeps_what_you_changed_and_refuses_a_new_column():
    """After X.obs["sick"] = y a part of the part would hold the old outcomes again, so anndata's refusal has to stay."""
    part = real_on_disk(VALUES)[40:120]
    part.obs.loc[:, "sick"] = 1 - SICK[40:120]
    seen = []
    audit(lambda X, y: seen.append(X.obs["sick"].to_numpy()) or honest(np.asarray(X.X), y), part, SICK[40:120], groups=PERSON[40:120], chance=0.5, n_null=3)
    assert all(np.array_equal(each, 1 - SICK[40:120]) for each in seen)

    def fills_in(X, y):
        X.obs["sick"] = y

    with pytest.raises(ValueError, match="to_memory"):
        audit(fills_in, part, SICK[40:120], groups=PERSON[40:120], chance=0.5)


@pytest.mark.parametrize("take", [slice(None), slice(40, 120)], ids=["whole", "part"])
def test_a_function_can_write_the_object_to_another_file_and_yours_stays_on_its_own(take, tmp_path):
    """anndata then points the object at the new file, which is gone after the run."""
    whole = real_on_disk(VALUES)
    cells = whole if take == slice(None) else whole[take]
    mine = whole.filename

    def through_a_file(X, y):
        assert np.array_equal(np.asarray(X.X), VALUES[take])
        X.write_h5ad(tmp_path / "other.h5ad")
        (tmp_path / "other.h5ad").unlink()
        return honest(VALUES[take], y)

    audit(through_a_file, cells, SICK[take], groups=PERSON[take], chance=0.5, n_null=3)
    assert cells.filename == whole.filename == mine and np.array_equal(np.asarray(cells.X), VALUES[take]) and np.array_equal(np.asarray(whole.X), VALUES)


@pytest.mark.parametrize("fails", [False, True], ids=["audit ends", "audit fails"])
@pytest.mark.parametrize("take", [slice(None), slice(40, 120)], ids=["whole", "part"])
def test_your_file_can_be_written_again_after_you_close_it(take, fails):
    """Every run has its own handle on the file, and one that stays open would lock it."""
    whole = real_on_disk(VALUES)
    cells = whole if take == slice(None) else whole[take]

    def reads(X, y):
        if fails:
            raise RuntimeError("stop")
        return honest(np.asarray(X.X), y)

    if fails:
        with pytest.raises(RuntimeError):
            audit(reads, {"cells": cells}["cells"], SICK[take], groups=PERSON[take], chance=0.5, n_null=3)
    else:
        audit(reads, cells, SICK[take], groups=PERSON[take], chance=0.5, n_null=3)
        check_future(lambda X, y: np.r_[np.nan, y[:-1]], cells, SICK[take], order=np.arange(len(SICK[take])))
    whole.file.close()
    sys.modules["h5py"].File(whole.filename, "r+").close()


def test_an_open_table_inside_an_object_on_the_disk_is_pointed_out(tmp_path):
    cells = real_on_disk(VALUES)
    cells.layers["other"] = opened("h5py", "r+", tmp_path)
    with pytest.warns(UserWarning, match="cannot be copied .AnnData"):
        audit(lambda X, y: honest(X.layers["other"][:], y), cells, SICK, groups=PERSON, chance=0.5, n_null=3)


@on_disk
def test_a_file_that_is_open_for_writing_is_also_pointed_out_when_an_audit_goes_on(make, tmp_path):
    for _ in range(2):
        with pytest.warns(UserWarning, match="goes into your file"):
            audit(fills_in_the_outcome, make(VALUES, "r+"), SICK, groups=PERSON, chance=0.5, n_null=3, checkpoint=tmp_path / "scores.jsonl")


def test_a_function_can_load_an_object_on_the_disk_and_yours_stays_on_the_disk():
    cells = real_on_disk(VALUES)
    pytest.importorskip("anndata", minversion="0.13")  # 0.8 cannot do this for a copy

    def loads(X, y):
        X.filename = None
        return honest(X.X[:], y)

    audit(loads, cells, SICK, groups=PERSON, chance=0.5, n_null=3)
    assert cells.isbacked and np.array_equal(cells.X[:], VALUES)


@on_disk
def test_a_file_that_is_open_for_writing_is_pointed_out_once(make):
    with pytest.warns(UserWarning, match="goes into your file.*backed='r'") as warned:
        audit(fills_in_the_outcome, make(VALUES, "r+"), SICK, groups=PERSON, chance=0.5)
    assert sum("your file" in str(each.message) for each in warned) == 1


def test_the_parts_beside_an_open_file_are_copied_and_the_file_is_pointed_out_once(tmp_path):
    (tmp_path / "notes.txt").write_text("notes")
    values = VALUES.copy()
    with open(tmp_path / "notes.txt") as file, pytest.warns(UserWarning, match="cannot be copied .TextIOWrapper") as warned:
        def spoils(X, y):
            assert np.array_equal(X["table"], VALUES) and X["file"] is file
            X["table"][:] = 0
            return honest(X, y)

        audit(spoils, {"table": values, "file": file}, SICK, groups=PERSON, chance=0.5)
        audit(honest, file, SICK, check_groups=False, chance=0.5)
    assert np.array_equal(values, VALUES)
    assert sum("cannot be copied" in str(each.message) for each in warned) == 2


def test_a_forecast_gets_its_own_copy_of_what_lies_beside_an_open_file(tmp_path):
    (tmp_path / "notes.txt").write_text("notes")
    values = VALUES.copy()

    def spoils(X, y):
        X["table"][:] = 0
        return np.r_[np.nan, y[:-1]]

    with open(tmp_path / "notes.txt") as file, pytest.warns(UserWarning, match="cannot be copied"):
        check_future(spoils, {"table": values, "file": file}, SICK, order=np.arange(160))
    assert np.array_equal(values, VALUES)


def opened(library, mode, folder):
    """The table in a file of h5py or zarr."""
    package = pytest.importorskip(library)
    path = folder / f"table.{library}"
    if library == "h5py":
        with package.File(path, "w") as file:
            file["table"] = VALUES
        return package.File(path, mode)["table"]
    package.open(str(path), mode="w", shape=VALUES.shape, dtype=float)[:] = VALUES
    return package.open(str(path), mode=mode)


@pytest.mark.parametrize("inside", [False, True], ids=["alone", "in a dict"])
@pytest.mark.parametrize("library, mode, says", [("h5py", "r", None), ("h5py", "r+", "that changes yours"), ("zarr", "r", None), ("zarr", "r+", "goes into your file"),
                                                 ("zarr", "a", "goes into your file")])
def test_a_table_in_a_file_is_pointed_out_only_if_a_function_can_change_it(library, mode, says, inside, tmp_path, recwarn):
    table = opened(library, mode, tmp_path)
    X = {"table": table} if inside else table
    audit(lambda X, y: honest((X["table"] if inside else X)[:], y), X, SICK, groups=PERSON, chance=0.5, check_groups=False)
    found = [str(each.message) for each in recwarn if "copied" in str(each.message) or "your file" in str(each.message)]
    assert len(found) == (says is not None) and all(says in each for each in found)


def test_a_zarr_table_in_memory_is_copied_without_a_warning(recwarn):
    zarr = pytest.importorskip("zarr")
    table = zarr.array(VALUES)

    def spoils(X, y):
        assert X[0, 0] == VALUES[0, 0]
        X[:] = 0
        return honest(VALUES, y)

    audit(spoils, table, SICK, groups=PERSON, chance=0.5, check_groups=False, n_null=3)
    assert np.array_equal(table[:], VALUES) and not [each for each in recwarn if "your file" in str(each.message)]


def test_one_table_under_two_names_stays_one_beside_an_open_file(tmp_path):
    (tmp_path / "notes.txt").write_text("notes")
    values = VALUES.copy()

    def edits(X, y):
        X["table"][:] = 1
        assert (X["set"].table == 1).all()
        return honest(VALUES, y)

    with open(tmp_path / "notes.txt") as file, pytest.warns(UserWarning, match="cannot be copied .TextIOWrapper"):
        audit(edits, {"set": SimpleNamespace(table=values), "table": values, "file": file}, SICK, groups=PERSON, chance=0.5, n_null=3)
    assert np.array_equal(values, VALUES)
