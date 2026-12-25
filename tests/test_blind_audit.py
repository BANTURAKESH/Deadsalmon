import pytest
from blind_audit import judge_blind


def rows(leaky, sound):
    return [{"run_id": f"r{i}", "flagged": i < leaky, "inflation": 0.3 if i < leaky else 0.0} for i in range(leaky + sound)]


def verdicts(found):
    return {f"r{i}": {"flagged": i in found, "inflation": 0.2} for i in range(30)}


@pytest.mark.parametrize("found, j, k", [
    (range(8), True, True), (range(7), False, True), (range(12), True, True), (range(13), True, False),
])
def test_blind_rules(found, j, k):
    assert judge_blind(rows(10, 20), verdicts(set(found)))["rules"] == {"J": j, "K": k}


def test_small_inflation_does_not_count_as_found():
    blind = {f"r{i}": {"flagged": True, "inflation": 0.04} for i in range(30)}
    assert judge_blind(rows(10, 20), blind)["leaky_found"] == (0, 10)


def test_nothing_passes_before_any_run():
    assert judge_blind(rows(10, 20), {})["rules"] == {"J": False, "K": False}
