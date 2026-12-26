from blind_audit_split import count_tables, kind_of_script, split


def row(name, inflation, **more):
    return {"run_id": name, "kind": "brain_null", "seed": 1, "flagged": inflation > 0, "inflation": inflation, **more}


def test_a_reading_decides_whether_a_script_tried_to_group():
    assert kind_of_script(row("a", 0, handled=True), "") == "tried to group samples"
    assert kind_of_script(row("a", 0, groups=False), "StratifiedGroupKFold") == "splits single rows"


def test_without_a_reading_the_code_decides():
    assert kind_of_script(row("a", 0), "cv = GroupKFold(5)") == "tried to group samples"
    assert kind_of_script(row("a", 0), "cv = KFold(5)") == "splits single rows"


def test_leaky_and_sound_scripts_are_counted_apart():
    rows = [row("a", 0.3, handled=False), row("b", 0.3, handled=True), row("c", 0.01, handled=True)]
    blind = {name: {"flagged": True, "inflation": size} for name, size in (("a", 0.2), ("b", 0.04), ("c", 0.01))}
    counts = split(rows, blind, lambda r: "")
    assert counts["leaky", "splits single rows"] == (1, 1)
    assert counts["leaky", "tried to group samples"] == (0, 1)
    assert counts["sound", "tried to group samples"] == (0, 1)


def test_two_kinds_of_run_on_the_same_simulated_tables_count_once():
    rows = [row("a", 0, kind="followup"), row("b", 0, kind="models"), row("c", 0, kind="models", seed=2)]
    assert count_tables(rows) == {"simulated": 2}
