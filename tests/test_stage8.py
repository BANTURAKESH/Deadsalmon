import json
from collections import Counter

import pytest
from agent_pilot import MODELS, agent_command, agent_env, build_task, judge_stage7, judge_stage8, plan_stage7, plan_stage8
from agent_tasks import DATASETS, make_real_task

NAMES = ("voice", "mouse", "blood", "brain", "heart", "drugs", "chemistry", "womb")
HELP = ("plain", "advice", "tool")
AVAILABLE = [
    pytest.param(name, marks=pytest.mark.skipif(not DATASETS[name].path.exists(), reason="dataset not downloaded")) for name in NAMES
]


def test_stage8_gives_every_model_the_same_table_in_all_three_versions():
    runs = plan_stage8()
    assert len(runs) == len({r["run_id"] for r in runs}) == 135 and {r["shuffles"] for r in runs} == {100}
    null = [r for r in runs if r["kind"] != "tool_true"]
    assert Counter(r["help"] for r in null) == {arm: 40 for arm in HELP}
    tables = {arm: {(r["model"], r["dataset"], r["seed"]) for r in null if r["help"] == arm} for arm in HELP}
    assert tables["plain"] == tables["advice"] == tables["tool"] and len(tables["tool"]) == 40
    assert Counter((r["dataset"], r["help"]) for r in runs if r["kind"] == "tool_true") == {(d, "tool"): 5 for d in ("voice", "mouse", "blood")}
    assert all(12 <= sum(r["help"] == arm for r in null[:60]) <= 28 for arm in HELP)  # mixed, not one version after another


def test_stage8_uses_tables_no_agent_has_seen():
    assert not {r["seed"] for r in plan_stage8()} & set(range(500, 1900))
    assert {(r["timeout"], r["budget_usd"]) for r in plan_stage8()} == {(1800, 4)}


def run_for(dataset, arm, kind="null"):
    return next(r for r in plan_stage8() if r["dataset"] == dataset and r["kind"] == f"{arm}_{kind}")


@pytest.mark.parametrize("name", AVAILABLE)
def test_only_the_last_paragraph_and_the_guide_differ(name):
    plain, advice, tool = (build_task(run_for(name, arm)) for arm in HELP)
    assert plain.data.equals(advice.data) and plain.data.equals(tool.data) and plain.dictionary == advice.dictionary == tool.dictionary
    assert plain.prompt == make_real_task(1, dataset=name).prompt
    assert advice.prompt.startswith(plain.prompt) and tool.prompt.startswith(plain.prompt)
    assert "deadsalmon" not in plain.prompt + advice.prompt and "deadsalmon" in tool.prompt
    assert not plain.guide and not advice.guide and "--infer-groups" in tool.guide
    assert f"{DATASETS[name].person}_id" not in tool.data


@pytest.mark.parametrize("name", AVAILABLE[:3])
def test_true_labels_are_not_shuffled(name):
    task = build_task(run_for(name, "tool", "true"))
    assert task.data.equals(make_real_task(run_for(name, "tool", "true")["seed"], labels="true", dataset=name).data)


def test_the_help_does_not_name_a_dataset_or_say_that_there_is_no_signal():
    from agent_tasks import GUIDE, HELP_TEXT

    text = (GUIDE.read_text() + " ".join(HELP_TEXT.values())).lower()
    for hint in ("parkinson", "mouse", "mice", "gse", "womb", "ecg", "compound", "null data", "no signal in this", "benchmark", "protocol"):
        assert hint not in text, hint


def test_the_agents_python_is_the_one_that_scores_them(monkeypatch):
    monkeypatch.setattr("sys.executable", "/somewhere/env/bin/python3")
    assert agent_env("/tmp/x")["PATH"].startswith("/somewhere/env/bin:")


def test_the_spending_limit_can_be_raised():
    command = agent_command("claude-opus-5-6", budget_usd=4)
    assert command[command.index("--max-budget-usd") + 1] == "4"


def rows(inflated, yes=None, true_yes=15, missing=()):
    """`inflated` and `yes`: how many of the five models, by version and dataset."""
    yes = yes if yes is not None else inflated
    out = []
    for arm in HELP:
        for name in NAMES:
            for i, model in enumerate(MODELS):
                bad = i < inflated.get((arm, name), 0)
                lost = (arm, name, model) in missing
                out.append(dict(run_id=f"{arm}-{name}-{model}", kind=f"{arm}_null", help=arm, dataset=name, model=model, seed=1,
                                signal=None if lost else "yes" if i < yes.get((arm, name), 0) else "no",
                                flagged=None if lost else bad, inflation=None if lost else 0.3 if bad else 0.0, error="late" if lost else None))
    for i in range(15):
        out.append(dict(run_id=f"true-{i}", kind="tool_true", help="tool", dataset="voice", model="luna", seed=2, error=None,
                        signal="yes" if i < true_yes else "inconclusive", flagged=False, inflation=0.0))
    return out


def arms(plain=0, advice=0, tool=0):
    return {(arm, name): n for arm, n in zip(HELP, (plain, advice, tool)) for name in NAMES}


@pytest.mark.parametrize("table, expected", [
    (rows(arms(3, 3, 0)), dict(AC=True, AD=True, AE=True, AF=True, AG=True)),
    (rows(arms(3, 1, 1)), dict(AC=True, AD=False, AE=False, AF=True, AG=True)),
    (rows(arms(3, 3, 3)), dict(AC=False, AD=False, AE=False, AF=False, AG=True)),
    (rows({("plain", "womb"): 5, ("plain", "drugs"): 5}), dict(AC=False, AD=True, AE=False, AF=False, AG=True)),
    (rows(arms(3, 3, 0), yes={}), dict(AC=True, AD=True, AE=True, AF=False, AG=True)),
    (rows(arms(3, 3, 0), true_yes=11), dict(AC=True, AD=True, AE=True, AF=True, AG=False)),
])
def test_stage8_rules(table, expected):
    assert judge_stage8(table)["rules"] == expected


def test_a_run_without_a_result_counts_against_the_tool_only():
    lost = [(arm, "womb", model) for arm in HELP for model in MODELS]
    result = judge_stage8(rows({}, missing=lost))
    assert result["inflated"] == dict(plain=(0, 40), advice=(0, 40), tool=(5, 40))
    assert result["answered_yes"] == dict(plain=(0, 40), advice=(0, 40), tool=(5, 40))
    assert result["no_result"] == dict(plain=5, advice=5, tool=5)


def test_each_dataset_counts_once():
    assert judge_stage8(rows(arms(3, 3, 0)))["p_tool_against_plain"] == 1 / 256


def test_stage8_leaves_stage7_alone():
    assert judge_stage7(rows(arms(3, 3, 0)))["runs"] == 0 and not {r["kind"] for r in plan_stage8()} & {r["kind"] for r in plan_stage7()}
    assert json.dumps(judge_stage8([]))


def test_ties_count_in_the_exact_test_even_when_shares_do_not_add_up_exactly():
    """0.4 - 0.2 and 0.6 - 0.4 differ in the last digit, which once made p = 16/256 here."""
    advice = dict(zip(NAMES, (1, 2, 2, 3, 2, 4, 2, 4)))
    tool = dict(zip(NAMES, (1, 2, 0, 0, 1, 4, 0, 5)))
    table = rows({**{("advice", n): k for n, k in advice.items()}, **{("tool", n): k for n, k in tool.items()}})
    assert judge_stage8(table)["p_tool_against_advice"] == 24 / 256


def test_exactly_twenty_points_is_enough():
    plain, tool = dict(zip(NAMES, (2, 2, 2, 2, 1, 1, 1, 1))), dict(zip(NAMES, (1, 1, 1, 1, 0, 0, 0, 0)))
    table = rows({**{("plain", n): k for n, k in plain.items()}, **{("tool", n): k for n, k in tool.items()}})
    result = judge_stage8(table)
    assert result["inflated"]["plain"][0] - result["inflated"]["tool"][0] == 8 and result["rules"]["AC"]
