import json
from collections import Counter

import numpy as np
import pytest
from agent_pilot import MODELS, RESULTS, build_task, judge_stage2, judge_stage3, judge_stage6, load_rows, plan_stage2, plan_stage3, plan_stage6, sign_flip_p
from agent_tasks import DATASETS, load_real, make_real_task

needs = {name: pytest.mark.skipif(not d.path.exists(), reason="dataset not downloaded") for name, d in DATASETS.items()}
EACH = [pytest.param(name, marks=needs[name]) for name in DATASETS]
COLUMN = {name: f"{d.person}_id" for name, d in DATASETS.items()}


@pytest.mark.parametrize("name", EACH)
def test_naming_adds_one_column_and_one_line_and_changes_nothing_else(name):
    hidden, named = make_real_task(5, dataset=name), make_real_task(5, patient_id="named", dataset=name)
    assert named.data.drop(columns=COLUMN[name]).equals(hidden.data) and named.prompt == hidden.prompt
    assert np.array_equal(named.patient, hidden.patient)
    extra = set(named.dictionary.splitlines()) - set(hidden.dictionary.splitlines())
    assert len(extra) == 1 and COLUMN[name] in extra.pop()


@pytest.mark.parametrize("name", EACH)
def test_the_name_is_made_up_but_marks_the_right_samples(name):
    task = make_real_task(5, patient_id="named", dataset=name)
    label = task.data[COLUMN[name]]
    assert len(set(zip(label, task.patient))) == label.nunique() == len(set(task.patient))
    number = label.str[1:].astype(int).to_numpy()
    assert np.mean(number == task.patient) < 0.1 and abs(np.corrcoef(number, task.patient)[0, 1]) < 0.35


def test_columns_are_named_after_the_individual():
    assert COLUMN["voice"] == COLUMN["blood"] == "patient_id" and COLUMN["mouse"] == "mouse_id"


@pytest.mark.parametrize("name", EACH)
def test_nothing_warns_that_individuals_repeat(name):
    task = make_real_task(5, patient_id="named", dataset=name)
    for word in ("several", "repeat", "more than one", "group", "leak"):
        assert word not in task.dictionary.lower()


def test_stage6_repeats_the_unnamed_runs_with_the_individual_named():
    unnamed = [r for r in plan_stage2() + plan_stage3() if r["kind"] in ("real_null", "mouse_null", "blood_null")]
    key = lambda r: (r["model"], r["seed"], r["kind"].removeprefix("named"))  # noqa: E731
    assert len(plan_stage6()) == 65 and {key(r) for r in unnamed} == {key(r) for r in plan_stage6()}
    assert Counter(r["kind"] for r in plan_stage6()) == {"namedreal_null": 15, "namedmouse_null": 25, "namedblood_null": 25}
    assert not {r["run_id"] for r in unnamed} & {r["run_id"] for r in plan_stage6()}


@pytest.mark.skipif(not DATASETS["mouse"].path.exists(), reason="dataset not downloaded")
def test_build_task_names_the_individual():
    load_real("mouse")
    assert "mouse_id" in build_task(next(r for r in plan_stage6() if r["kind"] == "namedmouse_null")).data


def test_sign_flip_test_counts_datasets_not_runs():
    assert sign_flip_p([1] * 5) == 1 / 32
    assert sign_flip_p([2, -2]) == 0.75 and sign_flip_p([0, 0]) == 1.0 and sign_flip_p([]) == 1.0


def rows(unnamed, named):
    result = []
    for prefix, bad in (("", unnamed), ("named", named)):
        for source, n in (("real", 3), ("mouse", 5), ("blood", 5)):
            for model in MODELS:
                for i in range(n):
                    hit = i < bad.get((source, model), 0)
                    result.append(dict(run_id=f"{prefix}{source}-{model}-{i}", kind=f"{prefix}{source}_null", model=model, seed=i,
                                       flagged=hit, inflation=0.3 if hit else 0.0, signal="no", error=None))
    return result


BEFORE = {("real", "luna"): 3, ("mouse", "luna"): 5, ("mouse", "haiku"): 5, ("blood", "luna"): 5, ("blood", "haiku"): 5}


@pytest.mark.parametrize("named, expected", [
    ({}, dict(U=True, V=True, W=True)),
    ({("mouse", "luna"): 5, ("mouse", "opus"): 2}, dict(U=True, V=False, W=True)),
    ({k: v for k, v in BEFORE.items() if k[0] != "blood"}, dict(U=False, V=False, W=False)),
    (BEFORE, dict(U=False, V=False, W=False)),
])
def test_stage6_rules(named, expected):
    assert judge_stage6(rows(BEFORE, named))["rules"] == expected


def test_stage6_leaves_the_earlier_rules_alone():
    named = [r for r in rows(BEFORE, BEFORE) if r["kind"].startswith("named")]
    assert judge_stage3(named)["runs"] == 0 and judge_stage2(named)["inflated"] == 0
    assert judge_stage6([])["rules"] == dict(U=False, V=False, W=False)


def test_every_stage6_script_has_been_read():
    readings = json.loads((RESULTS / "stage6_readings.json").read_text())
    assert set(readings) == {r["run_id"] for r in plan_stage6()}
    assert all(set(r) == {"handled", "note"} for r in readings.values())
    named = [r for r in load_rows() if r["run_id"] in readings]
    assert len(named) == 65 and all(r["handled"] is True for r in named)
