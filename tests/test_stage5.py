import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from agent_checks import needs_recheck
from agent_pilot import MODELS, RESULTS, build_task, is_inflated, judge_stage4, judge_stage5, plan_stage4, plan_stage5
from agent_traps import make_plate_task, make_time_task

from deadsalmon.agents import replay_audit

REFERENCE = Path(__file__).parents[1] / "experiments" / "reference_scripts"
MAKERS = [make_plate_task, make_time_task]


def test_hidden_plates_keep_the_data_and_number_the_samples_in_processing_order():
    named, hidden = make_plate_task(3), make_plate_task(3, clue="hidden")
    assert named.data.drop(columns="sample_id").equals(hidden.data.drop(columns="sample_id"))
    assert np.array_equal(named.null["strata"], hidden.null["strata"]) and named.prompt == hidden.prompt
    number = hidden.data["sample_id"].str[1:].astype(int).to_numpy()
    assert sorted(number) == list(range(1, 161))
    assert all(len(set(hidden.null["strata"][(number - 1) // 40 == block])) == 1 for block in range(4))


def test_hidden_time_drops_the_hour_and_shuffles_the_rows_of_the_same_data():
    named, hidden = make_time_task(3), make_time_task(3, clue="hidden")
    hour = hidden.null["order"]
    assert "hour" not in hidden.data and named.prompt == hidden.prompt
    assert not np.array_equal(hour, np.sort(hour))
    assert hidden.data.iloc[np.argsort(hour)].reset_index(drop=True).equals(named.data.drop(columns="hour"))


@pytest.mark.parametrize("make", MAKERS)
def test_nothing_names_the_hidden_clue(make):
    task = make(0, clue="hidden")
    for word in ("plate", "well", "hour", "order", "batch", "time"):
        assert word not in task.dictionary.lower()


@pytest.mark.parametrize("make, script, leaks", [
    (make_plate_task, "plate_found", False), (make_plate_task, "plate_blind", True),
    (make_time_task, "time_found", False), (make_time_task, "time_random", True),
])
def test_hidden_clues_can_be_worked_out_from_the_table(make, script, leaks):
    task = make(11, clue="hidden")
    result = replay_audit(REFERENCE / f"{script}.py", task.data, task.patient, n_null=8, jobs=6, check_groups=False, **task.null)
    assert (result.flagged and result.inflation >= 0.05) == leaks


def test_stage5_repeats_stage4_on_the_same_seeds_with_the_clue_hidden():
    key = lambda r: (r["model"], r["seed"], r["kind"].removeprefix("hidden"))  # noqa: E731
    assert {key(r) for r in plan_stage4()} == {key(r) for r in plan_stage5()}
    assert len({r["run_id"] for r in plan_stage5() + plan_stage4()}) == 120
    assert all(r["kind"].startswith("hidden") for r in plan_stage5())
    task = build_task(next(r for r in plan_stage5() if r["kind"] == "hiddentime_null"))
    assert "hour" not in task.data


def test_a_recheck_overrules_the_first_score_either_way():
    assert is_inflated(dict(flagged=True, inflation=0.06)) and not is_inflated(dict(flagged=True, inflation=0.04))
    assert not is_inflated(dict(flagged=True, inflation=0.06, recheck_flagged=False, recheck_inflation=0.0))
    assert is_inflated(dict(flagged=True, inflation=0.04, recheck_flagged=True, recheck_inflation=0.055))
    assert not is_inflated(dict(flagged=None, inflation=None))


@pytest.mark.parametrize("kind, inflation, expected", [
    ("plate_null", 0.03, True), ("hiddentime_null", 0.08, True), ("hiddentime_null", 0.081, False),
    ("time_null", 0.029, False), ("hiddenplate_true", 0.05, False), ("followup", 0.05, False), ("plate_null", None, False),
    ("mouse_null", 0.05, True), ("namedreal_null", 0.05, True), ("real_true", 0.05, False),
])
def test_only_borderline_no_signal_scores_are_rechecked(kind, inflation, expected):
    assert needs_recheck(dict(kind=kind, inflation=inflation)) == expected


def rows(named, hidden, missed=1.0):
    result = []
    for prefix, bad_runs in (("", named), ("hidden", hidden)):
        for trap in ("plate", "time"):
            for model in MODELS:
                for i in range(5):
                    bad = i < bad_runs.get((trap, model), 0)
                    result.append(dict(run_id=f"{prefix}{trap}-{model}-{i}", kind=f"{prefix}{trap}_null", model=model,
                                       flagged=bad, inflation=0.3 if bad else 0.0, signal="no", error=None))
    bad = [r for r in result if r["flagged"] and r["kind"].startswith("hidden")]
    for i, r in enumerate(bad):
        r["sample_level_inflation"] = 0.0 if i < round(missed * len(bad)) else 0.3
    return result


SMALL = {(t, m): 4 for t in ("plate", "time") for m in ("luna", "haiku")}


@pytest.mark.parametrize("named, hidden, missed, expected", [
    ({("plate", "luna"): 2}, SMALL, 1.0, dict(Q=True, R=True, S=True, T=True)),
    ({("plate", "luna"): 2}, SMALL, 0.7, dict(Q=True, R=True, S=True, T=False)),
    ({("plate", "luna"): 2}, {("plate", "luna"): 5, ("plate", "haiku"): 5}, 1.0, dict(Q=False, R=False, S=True, T=True)),
    (SMALL, SMALL, 1.0, dict(Q=False, R=True, S=True, T=True)),
    ({}, {**SMALL, ("time", "opus"): 5, ("time", "astra"): 2}, 1.0, dict(Q=True, R=True, S=False, T=True)),
    ({}, {}, 1.0, dict(Q=False, R=False, S=False, T=None)),
])
def test_stage5_rules(named, hidden, missed, expected):
    assert judge_stage5(rows(named, hidden, missed))["rules"] == expected


def test_stage4_rules_ignore_stage5_runs_and_rechecks():
    both = rows({("plate", "luna"): 2}, SMALL)
    for row in both:
        row.update(recheck_flagged=False, recheck_inflation=0.0)
    assert judge_stage4(both)["runs"] == 50 and judge_stage4(both)["inflated"] == 2
    assert judge_stage5(both)["inflated"] == 0


def test_stage5_needs_runs():
    assert judge_stage5([])["rules"] == dict(Q=False, R=False, S=False, T=None)
    assert Counter(r["kind"] for r in plan_stage5()) == {
        "hiddenplate_null": 25, "hiddenplate_true": 5, "hiddentime_null": 25, "hiddentime_true": 5}


@pytest.mark.parametrize("stage, plan", [(4, plan_stage4), (5, plan_stage5)])
def test_every_run_has_a_reading(stage, plan):
    readings = json.loads((RESULTS / f"stage{stage}_readings.json").read_text())
    assert set(readings) == {run["run_id"] for run in plan()}
