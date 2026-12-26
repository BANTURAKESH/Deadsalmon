import json

import pytest
from agent_pilot import load_rows
from extra_tables import SAVED, answers, average_inflation, by_dataset, inflated_at, nearest_to_zero, report, wilson

NAMES = ("voice", "mouse", "blood", "brain", "heart", "drugs", "chemistry", "womb")


def run(kind, inflation, signal="no", model="luna", flagged=None, **more):
    return {"run_id": f"{kind}-{model}", "kind": kind, "model": model, "seed": 1, "signal": signal, "inflation": inflation,
            "flagged": None if inflation is None else inflation > 0.02 if flagged is None else flagged, **more}


def test_an_inflated_score_with_an_honest_answer_is_counted_apart_from_one_that_claims_signal():
    rows = [run("womb_null", 0.3, "yes"), run("womb_null", 0.3, "inconclusive"), run("womb_null", 0.0, "yes"), run("womb_null", None, None)]
    assert answers(rows) == dict(runs=4, inflated=2, yes=2, inflated_yes=1, inflated_inconclusive=1, inflated_no=0)


def test_voice_runs_are_found_under_their_old_name_and_named_runs_are_kept_apart():
    rows = [run("real_null", 0.3), run("namedreal_null", 0.0), run("plain_null", 0.3, dataset="voice", help="plain")]
    assert by_dataset(rows)["voice"] == {"unnamed": (1, 1), "named": (0, 1)}


def stage8(plain, advice, tool):
    values = dict(plain=plain, advice=advice, tool=tool)
    return [run(f"{arm}_null", value, help=arm, dataset=name) for arm, value in values.items() for name in NAMES]


def test_a_lower_limit_counts_a_script_that_the_planned_one_leaves_out():
    rows = stage8(0.3, 0.3, 0.047)
    assert inflated_at(rows, 0.05) == {"plain": 8, "advice": 8, "tool": 0, "p_plain": 1 / 256, "p_advice": 1 / 256}
    assert inflated_at(rows, 0.045)["tool"] == 8 and inflated_at(rows, 0.045)["p_plain"] == 1


def test_a_script_that_is_not_clearly_above_chance_stays_out_at_every_limit():
    rows = [{**r, "flagged": False} for r in stage8(0.3, 0.3, 0.3)]
    assert inflated_at(rows, 0.01)["plain"] == 0


def test_average_inflation_counts_each_dataset_once():
    result = average_inflation(stage8(0.3, 0.1, 0.05))
    assert result["means"]["plain"]["womb"] == pytest.approx(0.3)
    assert result["p"] == {("tool", "plain"): 1 / 256, ("tool", "advice"): 1 / 256, ("advice", "plain"): 1 / 256}


def test_the_best_script_is_the_one_nearest_to_chance_not_the_lowest():
    assert nearest_to_zero([run("womb_null", v) for v in (-0.2, 0.03, 0.4, None)])["inflation"] == 0.03


def test_the_wilson_interval_matches_a_known_value():
    assert wilson(0, 5) == pytest.approx((0, 0.434), abs=0.001) and wilson(5, 5) == pytest.approx((0.566, 1), abs=0.001)


def test_the_saved_tables_are_what_the_saved_runs_give():
    assert report(load_rows()) == SAVED.read_text()


def test_the_separate_scores_match_what_the_protocol_states():
    scores = json.loads((SAVED.parent / "unfinished_runs.json").read_text())
    assert scores["namedmouse_null-opus-0"]["inflation"] == pytest.approx(0.014, abs=0.0006)
    assert scores["namedchemistry_null-sonnet-0"]["inflation"] == pytest.approx(-0.004, abs=0.0006)
