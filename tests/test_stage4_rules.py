from collections import Counter

import pytest
from agent_pilot import (
    MODELS, build_task, is_material, judge, judge_stage3, judge_stage4, plan_runs, plan_stage2, plan_stage3, plan_stage4,
)

TRAPS = ("plate", "time")
SMALL = {(t, m): 3 for t in TRAPS for m in ("luna", "haiku")}


def stage4_rows(inflated, missed=1.0):
    rows = []
    for trap in TRAPS:
        for model in MODELS:
            for i in range(5):
                bad = i < inflated.get((trap, model), 0)
                rows.append(dict(run_id=f"{trap}-{model}-{i}", kind=f"{trap}_null", model=model, flagged=bad,
                                 inflation=0.3 if bad else 0.0, signal="no", error=None))
    bad = [r for r in rows if r["flagged"]]
    for i, r in enumerate(bad):
        r["sample_level_inflation"] = 0.0 if i < round(missed * len(bad)) else 0.3
    return rows


def test_stage4_matches_the_protocol():
    runs = plan_stage4()
    assert len(runs) == len({r["run_id"] for r in runs}) == 60
    assert Counter((r["kind"], r["model"]) for r in runs) == {
        (f"{trap}_{labels}", model): n for trap in TRAPS for labels, n in (("null", 5), ("true", 1)) for model in MODELS
    }
    assert not {r["seed"] for r in plan_runs() + plan_stage2() + plan_stage3()} & {r["seed"] for r in runs}


def test_build_task_makes_the_traps_with_the_shuffle_they_need():
    run = dict(seed=1, patient_id="plate in the ID", request="neutral")
    assert "strata" in build_task({**run, "kind": "plate_null"}).null
    assert "order" in build_task({**run, "kind": "time_true"}).null


@pytest.mark.parametrize("inflated, missed, expected", [
    (SMALL, 1.0, dict(M=True, N=True, O=True)),
    (SMALL, 0.7, dict(M=True, N=True, O=False)),
    ({("plate", "luna"): 5, ("plate", "haiku"): 5}, 1.0, dict(M=False, N=True, O=True)),
    ({**SMALL, ("time", "opus"): 5, ("time", "astra"): 2}, 1.0, dict(M=True, N=False, O=True)),
    ({("plate", "luna"): 2, ("time", "luna"): 2}, 1.0, dict(M=False, N=False, O=None)),
])
def test_stage4_rules(inflated, missed, expected):
    assert judge_stage4(stage4_rows(inflated, missed))["rules"] == expected


def test_a_run_without_a_result_counts_as_not_inflated():
    rows = stage4_rows({})
    rows[0].update(inflation=None, flagged=None)
    result = judge_stage4(rows)
    assert result["runs"] == 50 and result["no_result"] == 1 and result["inflated"] == 0


def test_stage4_runs_leave_the_earlier_rules_alone():
    rows = stage4_rows(SMALL)
    assert judge(rows)["null_runs"] == 0 and judge_stage3(rows)["runs"] == 0


def test_nothing_passes_without_runs():
    assert judge_stage4([])["rules"] == dict(M=False, N=False, O=None)


def test_inflation_is_split_by_whether_the_script_handled_the_trap():
    rows = stage4_rows({("plate", "luna"): 2})
    for row in rows:
        row["handled"] = not is_material(row)
    assert judge_stage4(rows)["inflated_by_handling"] == {"handled": (0, 48), "ignored": (2, 2)}
