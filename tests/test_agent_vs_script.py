import numpy as np
import pytest
from agent_vs_script import compare, interval


def run(reported, inflation, seed, kind="mouse_null"):
    return {"kind": kind, "seed": seed, "reported": reported, "inflation": inflation}


def test_choosing_is_what_the_script_and_the_dataset_do_not_explain():
    result = compare([run(0.70, 0.05, 1), run(0.60, 0.05, 2)], {"mouse_null-1": 0.54, "mouse_null-2": 0.50})
    assert result["agent"][0] == pytest.approx(0.15) and result["luck"][0] == pytest.approx(0.02)
    assert result["choice"][0] == pytest.approx(0.08)


def test_runs_on_the_same_dataset_do_not_count_as_independent():
    values = np.r_[np.zeros(20), np.ones(20)]
    low, high = interval(values, [str(int(v)) for v in values])
    assert (low, high) == (0, 1)


def test_follow_up_and_later_models_share_datasets():
    rows = [run(0.6, 0, 800, "followup"), run(0.8, 0, 800, "models")]
    assert compare(rows, {"followup-800": 0.5})["agent"][1:] == pytest.approx((0.2, 0.2))
