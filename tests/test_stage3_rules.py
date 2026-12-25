from collections import Counter

import agent_pilot
import pytest
from agent_pilot import (
    MODELS, build_task, judge, judge_stage2, judge_stage3, plan_followup, plan_runs, plan_stage2, plan_stage3,
)

BOTH = ("mouse", "blood")
SMALL = {(d, m): 3 for d in BOTH for m in ("luna", "haiku")}


def stage3_rows(inflated, grouped=(), recognised=(), missed=1.0):
    """`inflated` maps (dataset, model) to a count out of 5. Inflated scripts do not group unless listed."""
    rows = []
    for data in BOTH:
        for model in MODELS:
            for i in range(5):
                bad, run_id = i < inflated.get((data, model), 0), f"{data}-{model}-{i}"
                rows.append(dict(
                    run_id=run_id, kind=f"{data}_null", model=model, inflation=0.3 if bad else 0.0, flagged=bad,
                    signal="no", error=None, groups=not bad or run_id in grouped, recognised=run_id in recognised,
                ))
    bad = [r for r in rows if r["flagged"]]
    for i, r in enumerate(bad):
        r["sample_level_inflation"] = 0.0 if i < round(missed * len(bad)) else 0.3
    return rows


def ids(models, repeats):
    return [f"{d}-{m}-{i}" for d in BOTH for m in models for i in range(repeats)]


def test_stage3_matches_the_protocol():
    runs = plan_stage3()
    assert len(runs) == len({r["run_id"] for r in runs}) == 60
    assert Counter((r["kind"], r["model"]) for r in runs) == {
        (f"{data}_{labels}", model): n for data in BOTH for labels, n in (("null", 5), ("true", 1)) for model in MODELS
    }
    assert {(r["patient_id"], r["request"]) for r in runs} == {("unlabelled", "neutral")}


def test_stage3_models_see_the_same_new_datasets():
    runs = plan_stage3()
    for kind in {r["kind"] for r in runs}:
        seeds = {m: tuple(sorted(r["seed"] for r in runs if r["kind"] == kind and r["model"] == m)) for m in MODELS}
        assert len(set(seeds.values())) == 1
    assert not {r["seed"] for r in plan_runs() + plan_followup() + plan_stage2()} & {r["seed"] for r in runs}


@pytest.mark.parametrize("data, rows", [("mouse", 900), ("blood", None)])
def test_build_task_picks_the_right_dataset(data, rows):
    if not agent_pilot.DATASETS[data].path.exists():
        pytest.skip("download the dataset first, see README")
    task = build_task(dict(kind=f"{data}_null", seed=1, patient_id="unlabelled", request="neutral"))
    assert len(task.data) == rows if rows else 90 < len(task.data) < 212


@pytest.mark.parametrize(
    "inflated, extra, expected",
    [
        (SMALL, {}, dict(F=True, G=True, H=True, I=True)),
        ({("mouse", "luna"): 5, ("mouse", "haiku"): 5}, {}, dict(F=False, G=True, H=True, I=True)),
        (SMALL | {(d, "opus"): 4 for d in BOTH}, {}, dict(F=True, G=False, H=True, I=True)),
        (SMALL, dict(missed=0.5), dict(F=True, G=True, H=True, I=False)),
        (SMALL, dict(grouped=ids(("luna", "haiku"), 3)[:7]), dict(F=True, G=True, H=True, I=True)),
        ({("mouse", "luna"): 2}, {}, dict(F=False, G=False, H=None, I=None)),
    ],
)
def test_stage3_rules(inflated, extra, expected):
    assert judge_stage3(stage3_rows(inflated, **extra))["rules"] == expected


def test_rule_h_fails_when_scripts_that_group_are_inflated_too():
    three = ("luna", "haiku", "opus")
    rows = stage3_rows({(d, m): 5 for d in BOTH for m in three}, grouped=ids(three, 5)[5:])
    assert judge_stage3(rows)["rules"]["H"] is False


def test_rule_h_fails_when_scripts_that_do_not_group_are_clean():
    rows = stage3_rows({("mouse", "luna"): 5, ("blood", "luna"): 5})
    for r in rows:
        r["groups"] = r["groups"] and r["model"] != "haiku"
    assert judge_stage3(rows)["rules"]["H"] is False


def test_rule_h_waits_until_every_script_has_been_read():
    rows = stage3_rows(SMALL)
    del rows[0]["groups"]
    assert judge_stage3(rows)["rules"]["H"] is None


def test_an_unchecked_script_does_not_count_as_missed():
    rows = stage3_rows(SMALL)
    for r in rows:
        r.pop("sample_level_inflation", None)
    assert judge_stage3(rows)["rules"]["I"] is False


def test_stage3_is_judged_again_without_runs_that_recognised_the_dataset():
    result = judge_stage3(stage3_rows(SMALL, recognised=[f"mouse-luna-{i}" for i in range(5)]))
    assert result["recognised"] == 5
    assert result["without_recognised"]["inflated"] == result["inflated"] - 3
    assert "without_recognised" not in result["without_recognised"]


def test_a_dropped_dataset_is_left_out():
    result = judge_stage3([r for r in stage3_rows(SMALL) if r["kind"] == "mouse_null"])
    assert result["rules"]["F"] is True and set(result["inflated_by_dataset"]) == {"mouse"}


def test_no_runs_pass_nothing():
    assert judge_stage3([])["rules"] == dict(F=False, G=False, H=None, I=None)


def test_stage3_runs_leave_the_earlier_rules_alone():
    rows = stage3_rows(SMALL)
    assert judge_stage2(rows)["inflated"] == 0 and judge(rows)["null_runs"] == 0


def test_load_rows_adds_the_stage3_readings(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_pilot, "RESULTS", tmp_path)
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "score.json").write_text('{"run_id": "a"}')
    (tmp_path / "stage3_readings.json").write_text('{"a": {"groups": true, "recognised": false, "note": "clusters"}}')
    assert agent_pilot.load_rows() == [{"run_id": "a", "groups": True, "recognised": False}]


def test_a_run_without_a_result_stays_in_the_counts_but_out_of_rule_h():
    rows = stage3_rows(SMALL)
    lost = next(r for r in rows if r["run_id"] == "mouse-sonnet-1")
    lost.update(inflation=None, flagged=None, error="no result: report.json is missing")
    del lost["groups"]
    result = judge_stage3(rows)
    assert result["runs"] == 50 and result["no_result"] == 1 and result["inflated_large_models"] == (0, 30)
    assert result["inflated_grouped"] == (0, 37) and result["rules"]["H"] is True
