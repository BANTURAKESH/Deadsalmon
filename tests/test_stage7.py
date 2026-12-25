import json
from collections import Counter

import numpy as np
import pytest
from agent_pilot import (
    MODELS,
    NEW_NULL,
    RESULTS,
    build_task,
    judge_stage3,
    judge_stage6,
    judge_stage7,
    load_rows,
    plan_stage7,
)
from agent_tasks import DATASETS, load_real, make_real_task

SHAPE = {"brain": 2000, "heart": 507, "drugs": 432, "chemistry": 2000, "womb": 2000}
PEOPLE = {"brain": (75, 62), "heart": (755, 150), "drugs": (1270, 120), "chemistry": (157, 130), "womb": (23, 20)}
NEW = [
    pytest.param(name, marks=pytest.mark.skipif(not DATASETS[name].path.exists(), reason="dataset not downloaded")) for name in SHAPE
]


@pytest.mark.parametrize("name", NEW)
def test_new_dataset_has_repeats_and_one_outcome_per_individual(name):
    X, person, y = load_real(name)
    assert X.shape == (len(person), SHAPE[name]) and len(np.unique(person)) == PEOPLE[name][0]
    assert set(y) == {0, 1} and 0.25 < y.mean() < 0.75
    assert all(len(set(y[person == p])) == 1 for p in np.unique(person)[:200])
    assert np.median(np.bincount(np.unique(person, return_inverse=True)[1])) >= 2


@pytest.mark.parametrize("name", NEW)
def test_each_table_keeps_its_share_of_individuals(name):
    tables = [make_real_task(seed, dataset=name) for seed in (1, 2)]
    for task in tables:
        assert len(set(task.patient)) == PEOPLE[name][1] and task.data["sample_id"].is_unique
        assert task.data.groupby(task.patient)["outcome"].nunique().max() == 1
        assert (task.patient[1:] == task.patient[:-1]).mean() < 0.15
    assert set(tables[0].patient) != set(tables[1].patient)


def test_womb_gives_twenty_cells_per_woman():
    if not DATASETS["womb"].path.exists():
        pytest.skip("dataset not downloaded")
    first, second = make_real_task(1, dataset="womb"), make_real_task(2, dataset="womb")
    assert set(Counter(first.patient).values()) == {20} and len(first.data) == len(second.data) == 400


def test_chemistry_matches_people_by_id_because_the_files_list_them_in_different_orders():
    if not DATASETS["chemistry"].path.exists():
        pytest.skip("dataset not downloaded")
    _, person, y = load_real("chemistry")
    assert len(person) == 298 and y.sum() == 182  # samples from women, as counted in the covariate file


@pytest.mark.parametrize("name", NEW)
def test_text_does_not_name_the_dataset_or_the_repeats(name):
    task = make_real_task(1, patient_id="named", dataset=name)
    text = (task.prompt + task.dictionary + " ".join(task.data.columns)).lower()
    for hint in ("gse", "ptb", "lincs", "exposomics", "preeclampsia", "schizo", "bipolar", "infarct", "doses", "several", "repeat",
                 "more than one", "twice", "leak", "shuffl"):
        assert hint not in text, hint
    assert "{" not in task.dictionary


def test_stage7_runs_both_versions_of_the_same_tables_in_one_batch():
    runs = plan_stage7()
    assert len(runs) == len({r["run_id"] for r in runs}) == 100 and {r["shuffles"] for r in runs} == {100}
    named = [r for r in runs if r["patient_id"] == "named"]
    key = lambda r: (r["model"], r["seed"], r["kind"].removeprefix("named"))  # noqa: E731
    assert {key(r) for r in named} == {key(r) for r in runs if r["patient_id"] == "unlabelled"} and len(named) == 50
    assert Counter(r["kind"] for r in runs) == {f"{prefix}{kind}": 10 for prefix in ("", "named") for kind in NEW_NULL}
    first_half = sum(r["patient_id"] == "named" for r in runs[:50])
    assert 15 <= first_half <= 35


@pytest.mark.parametrize("name", NEW)
def test_build_task_makes_both_versions(name):
    run = next(r for r in plan_stage7() if r["kind"] == f"named{name}_null")
    column = f"{DATASETS[name].person}_id"
    named, hidden = build_task(run), build_task({**run, "kind": f"{name}_null", "patient_id": "unlabelled"})
    assert column in named.data and named.data.drop(columns=column).equals(hidden.data)


def rows(unnamed, named=None, sources=tuple(SHAPE), repeats=2):
    named = named or {}
    return [
        dict(run_id=f"{prefix}{source}-{model}-{i}", kind=f"{prefix}{source}_null", model=model, seed=i, signal="no", error=None,
             flagged=i < bad.get((source, model), 0), inflation=0.3 if i < bad.get((source, model), 0) else 0.0)
        for prefix, bad in (("", unnamed), ("named", named)) for source in sources for model in MODELS for i in range(repeats)
    ]


SMALL = {(source, model): 2 for source in SHAPE for model in ("luna", "haiku")}


@pytest.mark.parametrize("unnamed, named, expected", [
    (SMALL, {}, dict(Y=True, Z=True, AA=True)),
    ({k: n for k, n in SMALL.items() if k[0] != "brain"}, {}, dict(Y=False, Z=True, AA=True)),
    (SMALL, {("womb", "luna"): 2, ("womb", "haiku"): 2, ("drugs", "luna"): 2}, dict(Y=False, Z=False, AA=True)),
    ({(source, "luna"): 1 for source in SHAPE}, {}, dict(Y=False, Z=True, AA=False)),
    (SMALL, SMALL, dict(Y=False, Z=False, AA=False)),
])
def test_stage7_rules(unnamed, named, expected):
    rules = judge_stage7(rows(unnamed, named))["rules"]
    assert {k: rules[k] for k in expected} == expected


def test_all_eight_datasets_count_once_each():
    old = rows({("real", "luna"): 3, ("mouse", "haiku"): 5, ("blood", "luna"): 5}, sources=("real", "mouse", "blood"), repeats=5)
    result = judge_stage7(rows(SMALL) + old)
    assert result["sign_flip_p"] == 1 / 32 and result["sign_flip_p_all_eight"] == 1 / 256 and result["rules"]["AB"]


def test_stage7_leaves_the_earlier_rules_alone():
    assert judge_stage3(rows(SMALL))["runs"] == 0 and judge_stage6(rows(SMALL))["runs"] == 0
    assert judge_stage7([])["rules"] == dict(Y=False, Z=False, AA=False, AB=False)


@pytest.mark.parametrize("name", NEW)
def test_description_matches_the_table(name):
    task = make_real_task(1, dataset=name)
    last = task.data.columns[-1]
    assert f"to `{last}`" in task.dictionary and f"has {len(task.data)} " in task.dictionary
    if "missing" not in task.dictionary:
        assert not task.data.isna().any().any()


def test_every_stage7_script_has_been_read():
    readings = json.loads((RESULTS / "stage7_readings.json").read_text())
    assert set(readings) == {r["run_id"] for r in plan_stage7()}
    assert all(set(r) == {"handled", "note"} for r in readings.values())
    new = [r for r in load_rows() if r["run_id"] in readings]
    assert len(new) == 100 and all(r["handled"] in (True, False) and r["shuffles"] == 100 for r in new)
    assert all(r["handled"] for r in new if r["kind"].startswith("named"))
