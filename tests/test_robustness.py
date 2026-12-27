import csv
import json
import re

import numpy as np
import other_scores
import pytest
import repeat_detection
import true_mice
from agent_pilot import MODELS, ROOT, answering_models, load_rows, other_models
from dataset_facts import SAVED as SAVED_FACTS
from dataset_facts import closest, own_pattern, shared_individuals, split_individuals
from robustness import COLUMNS, RUNS, SAVED, as_table, dataset_interval, difference_p, groups_rows, holm, none_of, over, read_without_clue, report, with_models

from deadsalmon import __version__

PAGE = (ROOT / "docs/BENCHMARK.md").read_text()
README = " ".join((ROOT / "README.md").read_text().split("## Do AI agents")[1].split("\n## ")[0].split())  # one line, without line breaks
SMALLER = ("luna", "haiku")


@pytest.fixture(scope="module")
def rows():
    return with_models(load_rows())


def run(table, inflation, flagged=None, **more):
    return {"table": table, "inflation": inflation, "flagged": inflation > 0.02 if flagged is None else flagged, **more}


def test_the_saved_tables_are_what_the_saved_runs_give(rows):
    assert report(rows) == SAVED.read_text()
    assert as_table(rows) == RUNS.read_text()


def test_the_model_of_every_message_is_counted_and_messages_of_the_program_are_not():
    said = [{"type": "assistant", "message": {"model": model}} for model in ("a", "b", "b", "<synthetic>")]
    text = "\n".join([*map(json.dumps, said), "a line that was cut o", '{"type": "item.completed", "item": {}}'])
    assert answering_models(text) == {"a": 1, "b": 2}


def test_a_run_counts_as_switched_even_if_the_requested_model_began():
    assert other_models({"model": "opus", "answered": {MODELS["opus"]: 3, "older": 1}}) == ["older"]
    assert other_models({"model": "opus", "answered": {MODELS["opus"]: 3}}) == [] == other_models({"model": "luna", "answered": {}})


def test_only_opus_and_sonnet_on_the_drug_data_were_answered_by_another_model(rows):
    switched = [r for r in rows if other_models(r)]
    assert len(switched) == 14 and {(r["model"], r["table"]) for r in switched} == {("opus", "drugs"), ("sonnet", "drugs")}
    assert len([r for r in rows if r["table"] == "drugs" and r["model"] in ("opus", "sonnet")]) == 14


def test_a_second_score_decides_at_every_limit():
    first = run("voice", 0.06)
    assert over(first, 0.05) and not over({**first, "recheck_inflation": 0.045, "recheck_flagged": True}, 0.05)
    assert over({**first, "recheck_inflation": 0.045, "recheck_flagged": True}, 0.03) and not over(run("voice", None, False), 0.02)


def test_drawing_datasets_again_gives_a_wider_interval_when_runs_of_one_dataset_agree():
    agree = [run(name, value) for name, value in zip("abcdefgh", (0.3, 0.3, 0.3, 0.3, 0, 0, 0, 0)) for _ in range(5)]
    mixed = [run(name, 0.3 if i % 2 else 0.0) for name in "abcdefgh" for i in range(4)]
    low, high = dataset_interval(agree)
    assert low < 0.2 and high > 0.8 and dataset_interval(mixed) == (0.5, 0.5)
    assert dataset_interval(agree, agree) == (0, 0)


def test_each_dataset_counts_once_in_the_exact_test():
    more = [run(name, 0.3) for name in "abcde" for _ in range(9)]
    assert difference_p(more, [run(name, 0.0) for name in "abcde"]) == 1 / 32


def test_the_holm_correction_matches_a_known_example():
    assert holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005}) == pytest.approx({"d": 0.02, "a": 0.03, "c": 0.06, "b": 0.06})


def test_every_run_in_the_grouping_table_was_read(rows):
    read = read_without_clue(rows)
    assert len(read) == 269 and all(groups_rows(r) in (True, False) for r in read)


def test_the_table_of_runs_has_every_run_and_the_page_describes_every_column(rows):
    with RUNS.open(newline="") as file:
        table = list(csv.DictReader(file))
    assert [r["run_id"] for r in table] == sorted(r["run_id"] for r in rows) and len(table) == 568
    described = PAGE.split("results/runs.csv` has")[1].split("\n## ")[0]
    assert all(f"`{column}`" in described for column in COLUMNS)


def test_the_tables_of_the_page_have_the_numbers_of_the_saved_file():
    """The corrected results, the other limits and the pooled table, looked up in the saved file."""
    saved = SAVED.read_text()
    for title, line in (("| ID missing |", "ID missing "), ("| ID missing, larger models |", "ID missing, larger models "), ("| ID named |", "ID named ")):
        shown = re.findall(r"\d+ of \d+", next(row for row in PAGE.splitlines() if row.startswith(title)))
        assert shown[:2] == re.findall(r"\d+ of \d+", next(row for row in saved.splitlines() if row.strip().startswith(line)))[:2]
    for limit in ("0.020", "0.030", "0.050", "0.075", "0.100"):
        shown = next(row for row in PAGE.splitlines() if re.match(rf"\| \**{limit.rstrip('0') if limit != '0.100' else '0.10'}(, planned)?\** \| \**\d+ of 46", row))
        assert re.findall(r"\d+ of \d+", shown) == re.findall(r"\d+ of \d+", next(row for row in saved.splitlines() if row.startswith(f"   {limit}")))
    names = dict(luna="GPT-6-Luna", haiku="Claude Haiku", sonnet="Claude Sonnet", opus="Claude Opus", astra="GPT-6.3-Astra", all="**All**")
    pooled = PAGE.split("## Does a grouping step mean that it works?")[1].split("\n## ")[0]
    for model, name in names.items():
        alone, helped = (next(row for row in saved.splitlines() if re.match(rf"  {help}, {model} ", row)) for help in ("no help", "warning or library"))
        counts = [*re.findall(r"\d+ of \d+", alone), re.findall(r"\d+ of \d+", helped)[1]]
        shown = next(row for row in pooled.splitlines() if row.startswith(f"| {name}"))
        assert re.findall(r"\d+ of \d+", shown) == [count for count in counts if count != "0 of 0"]


def test_the_facts_about_the_data_are_in_the_saved_file():
    facts = SAVED_FACTS.read_text()
    for fact in ("38 of 41 healthy", "9 of 62 patients", "AUC 0.89", "(82%)", "(66%)", "15 of 72 mice", "3 of 432", "5 of 5 tables", "at most 3 hours"):
        assert fact in facts


def test_the_closest_row_is_found_across_columns_of_any_size_and_with_missing_values():
    rng = np.random.default_rng(0)
    person = np.repeat(np.arange(20), 2)
    X = (rng.normal(size=(20, 30))[person] + 0.1 * rng.normal(size=(40, 30))) * np.logspace(0, 9, 30)
    X[0, 0] = np.nan
    assert np.all(person[closest(X)] == person)


def test_shared_individuals_own_patterns_and_split_individuals_are_counted():
    assert shared_individuals([np.array([1, 1, 2]), np.array([2, 3]), np.array([1, 2])]) == pytest.approx((0.5 + 1 + 0.5) / 3)
    missing = np.array([[1, 0], [0, 0], [0, 0], [0, 1], [0, 1]], dtype=bool)
    assert own_pattern(missing, np.array(["a", "a", "b", "b", "c"])) == 1
    assert split_individuals(np.array([0, 1, 2, 2]), np.array(["a", "a", "b", "b"])) == 0.5


def saved_runs(**wanted):
    """The rows of runs.csv on the eight real datasets without signal that have these values."""
    with RUNS.open(newline="") as file:
        table = [r for r in csv.DictReader(file) if r["has_signal"] == "False" and r["dataset"] not in ("simulated", "plates", "time")]
    return [r for r in table if all(r[column] == value for column, value in wanted.items())]


def inflated_of(runs):
    return f"{sum(r['inflated'] == 'True' for r in runs)} of {len(runs)}"


def test_the_readme_has_the_main_numbers_of_the_saved_runs():
    missing, named = saved_runs(id_shown="unlabelled", help=""), saved_runs(id_shown="named")
    assert inflated_of(missing) == "55 of 115" and inflated_of(named) == "0 of 115"
    assert inflated_of(missing) in README and inflated_of(named) in README
    helped = [inflated_of(saved_runs(help=text)) for text in ("plain", "advice", "tool")]
    assert helped == ["22 of 40", "20 of 40", "13 of 40"]
    for count in helped:  # "from 22 to 13 of 40" counts too
        assert re.search(rf"\b{count.split()[0]}\b[^.]*\bof 40\b", README), count


def test_the_readme_splits_the_main_number_by_the_size_of_the_model():
    missing = saved_runs(id_shown="unlabelled", help="")
    smaller, larger = ([r for r in missing if (r["model"] in SMALLER) == small] for small in (True, False))
    assert inflated_of(smaller) == "43 of 46" and inflated_of(larger) == "12 of 69"
    assert inflated_of(smaller) in README and inflated_of(larger) in README


def test_the_page_counts_the_yes_answers_where_there_is_signal():
    with RUNS.open(newline="") as file:
        answers = [r["answer"] for r in csv.DictReader(file) if r["has_signal"] == "True"]
    assert f"{answers.count('yes')} of {len(answers)} runs with signal" in PAGE


def test_the_page_has_the_score_of_the_sonnet_script_with_the_true_mice():
    shown, file = re.search(r"it scores (\S+) \(`(results/true_mice_\S+)`\)", " ".join(PAGE.split())).groups()
    saved = re.search(r"single rows shuffled: .* true mice (\S+) ", (ROOT / file).read_text())[1]
    assert shown == f"{float(saved):.2f}"


def test_only_the_guess_at_the_mice_is_replaced():
    script = (true_mice.RESULTS / true_mice.RUN / "analysis.py").read_text()
    changed = [(old, new) for old, new in zip(script.splitlines(), true_mice.with_true_mice(script).splitlines(), strict=True) if old != new]
    assert [(old.strip(), new.strip()) for old, new in changed] == [(true_mice.GUESS, true_mice.TRUTH)]
    with pytest.raises(ValueError, match="expected this line once"):
        true_mice.with_true_mice("groups = other(y)")


def test_a_new_version_does_not_write_over_the_results_of_an_older_one():
    saved = other_scores.SAVED, other_scores.SAVED_FOLDS, repeat_detection.SAVED, true_mice.SAVED
    assert [path.name for path in saved] == [f"{name}_{__version__}.txt" for name in ("other_scores", "other_scores_folds", "repeat_detection", "true_mice")]


def test_the_page_has_the_counts_for_the_request_with_pressure():
    with RUNS.open(newline="") as file:
        runs = [r for r in csv.DictReader(file) if r["dataset"] == "simulated" and r["has_signal"] == "False" and r["stage"] in ("1", "2")]
    for request, hidden in (("neutral", ["6 of 15", 7]), ("pressure", ["5 of 15", 7])):
        asked = [r for r in runs if r["request"] == request]
        missing = [r for r in asked if r["id_shown"] == "unlabelled"]
        assert [inflated_of(missing), sum(r["answer"] == "yes" for r in missing)] == hidden
        assert inflated_of([r for r in asked if r["id_shown"] != "unlabelled"]) == "0 of 12"
    assert "5 of 15 scripts were inflated against 6 of 15 with the neutral request, and 7 of 15 agents answered" in " ".join(PAGE.split())


def test_no_agent_ran_the_same_task_twice():
    runs = list(csv.DictReader((ROOT / "results/runs.csv").open()))
    keys = [tuple(run[name] for name in ("stage", "model", "dataset", "seed", "has_signal", "id_shown", "help", "request")) for run in runs]
    assert len(keys) == len(set(keys)) == 568


def test_every_script_above_the_limit_was_also_clearly_above_chance():
    scores = [json.loads(path.read_text()) for path in (ROOT / "results/agents").glob("*/score.json")]
    assert sum(score["inflation"] is not None for score in scores) == 565
    assert all(score["flagged"] for score in scores if (score["inflation"] or 0) >= 0.05)


def test_the_advice_on_repeating_the_task_set_has_the_computed_numbers():
    import taskset_power

    assert f"{taskset_power.p_value(5, 1, 8):.2f}" == "0.12"
    assert [round(taskset_power.power(passes), 2) for passes in (1, 3)] == [0.24, 0.76]
    assert "about 1 time in 4, and three passes about 3 times in 4" in " ".join((ROOT / "docs/TASKSET.md").read_text().split())


def test_no_inflated_script_on_eight_datasets_still_allows_a_share_of_datasets():
    assert (1 - none_of(8)) ** 8 == pytest.approx(0.025)  # by definition: with that share, 0 of 8 has a chance of 2.5%
    assert f"0 of 8 datasets: a share of up to {none_of(8):.0%}" in SAVED.read_text() and f"up to {none_of(8):.0%}" in PAGE
