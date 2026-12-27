"""The summary of the rerun of stage 8 counts and compares the right scripts. No script is run here."""

import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))

import stage8_errors


def row(version, dataset, before, now, flagged=True, problem=""):
    return {"run_id": f"{version}-{dataset}", "version": version, "dataset": dataset, "saved_inflation": str(before), "new_inflation": str(now),
            "standard_error": "0.001", "flagged": str(flagged), "problem": problem}


def test_the_scripts_without_signal_are_the_120_of_stage_8():
    runs = stage8_errors.runs()
    assert len(runs) == 120 and {run["shuffles"] for run in runs} == {100}


def test_the_summary_counts_inflated_scripts_and_names_those_that_crossed_the_limit():
    rows = [row(version, f"d{i}", 0.2 if version == "plain" else 0.0, 0.2 if version == "plain" else 0.0) for i in range(5) for version in ("plain", "advice", "tool")]
    rows += [row("tool", "d5", 0.049, 0.06)]
    text = stage8_errors.report(rows)
    assert "16 of 16 scripts ran again" in text and "plain   inflated again  5 of 5" in text
    assert "now: 1\n  tool-d5: +0.0490 before, +0.0600 now" in text
    assert f"p = {7 / 64:.3f}" in text  # five datasets lean one way and one the other


def test_an_excess_that_is_not_clear_is_not_inflated():
    assert stage8_errors.inflated(row("tool", "d", 0.1, 0.1)) and not stage8_errors.inflated(row("tool", "d", 0.1, 0.1, flagged=False))


def test_scripts_that_failed_are_named_and_never_count_as_not_inflated():
    rows = [row("plain", f"d{i}", 0.2, 0.2) for i in range(5)] + [row("tool", f"d{i}", 0.2, 0.2, problem="no such module") for i in range(5)]
    text = stage8_errors.report(rows)
    assert "5 of 10 scripts ran again" in text and "tool-d0: no such module" in text
    assert "Rule AC is not tested again, because 5 scripts are missing." in text and "p = " not in text


def test_the_rerun_stops_when_the_scripts_would_not_find_the_library_their_agents_had(monkeypatch):
    monkeypatch.setattr(stage8_errors, "library_of_scripts", lambda: "none")
    with pytest.raises(SystemExit, match="0.0.1"):
        stage8_errors.check_library()
    monkeypatch.setattr(stage8_errors, "library_of_scripts", lambda: "0.0.1")
    stage8_errors.check_library()


def test_the_summary_also_averages_both_sets_of_shuffles():
    rows = [row("plain", f"d{i}", 0.2, 0.2) for i in range(6)] + [row("tool", f"d{i}", 0.0, 0.0) for i in range(5)] + [row("tool", "d5", 0.04, 0.07)]
    text = stage8_errors.report(rows)
    assert "Average of both sets of shuffles: plain 6, advice 0, tool 1 inflated, one-sided p = 0.0312 against no help" in text
    assert "when the scripts on one dataset shift together" in text


def test_a_share_below_all_is_never_printed_as_all():
    assert stage8_errors.share([True] * 1999 + [False]) == "99.95%"
    assert stage8_errors.share([True] * 2000) == "100.00%"


def shares(text, how="when the scripts on one dataset shift together"):
    """The three printed shares of draws with p < 0.05: around the planned averages, the new ones and the average of both."""
    line = next(line for line in text.splitlines() if how in line)
    return [float(found) for found in re.findall(r"([\d.]+)% around", line)]


def test_the_draws_start_from_the_planned_averages_from_the_new_ones_and_from_both():
    rows = [row("plain", f"d{i}", 0.2, 0.2) for i in range(6)] + [row("tool", f"d{i}", 0.2, 0.0) for i in range(6)]
    assert shares(stage8_errors.report(rows)) == [0, 100, 0]  # planned: all inflated, new: none with the library, average: 0.1


def test_the_average_of_both_sets_is_drawn_with_a_smaller_error():
    """Only the script on d4 can cross the limit, and p stays below 0.05 while it does not. By hand: one error away is 84%, 1.41 errors 92%."""
    rows = [row("plain", f"d{i}", 0.2, 0.2) for i in range(5)] + [row("tool", f"d{i}", 0.0, 0.0) for i in range(4)]
    rows.append({**row("tool", "d4", 0.04, 0.04), "standard_error": "0.01"})
    planned, new, both = shares(stage8_errors.report(rows))
    assert planned == new == pytest.approx(84.1, abs=1) and both == pytest.approx(92.1, abs=1)


def test_the_summary_also_compares_the_library_with_the_warning():
    rows = [row(version, f"d{i}", 0.2, 0.2) for i in range(5) for version in ("plain", "advice")] + [row("tool", f"d{i}", 0.2 if i else 0.0, 0.0) for i in range(5)]
    text = stage8_errors.report(rows)
    assert "Planned shuffles: plain 5, advice 5, tool 4 inflated, one-sided p = 0.5000 against no help, 0.5000 against the warning" in text
    assert "New shuffles: plain 5, advice 5, tool 0 inflated, one-sided p = 0.0312 against no help, 0.0312 against the warning" in text


def test_the_new_shuffles_are_compared_at_other_limits_too():
    rows = [row("plain", f"d{i}", 0.2, 0.2) for i in range(5)] + [row("tool", f"d{i}", 0.0, 0.042) for i in range(5)]
    assert "On the new shuffles, one-sided p against no help at other limits: 1.0000 at 0.03, 1.0000 at 0.04, 0.0312 at 0.045" in stage8_errors.report(rows)


def test_the_summary_says_how_far_each_dataset_moved():
    rows = [row("plain", "a", 0.2, 0.2 + 0.003 * 2 ** 0.5), row("tool", "a", 0.0, 0.001 * 2 ** 0.5), row("plain", "b", 0.2, 0.2)]
    text = stage8_errors.report(rows)
    assert "a +2.0 (2 of 2 rose)" in text and "b +0.0 (0 of 1 rose)" in text


def test_the_saved_summary_is_what_the_saved_scores_give_and_the_page_has_its_numbers():
    with stage8_errors.SAVED.open() as file:
        text = stage8_errors.report(list(stage8_errors.csv.DictReader(file)))
    assert text == stage8_errors.SUMMARY.read_text() and "added afterwards" in text.splitlines()[0]
    page = " ".join((stage8_errors.ROOT / "docs/BENCHMARK.md").read_text().split())
    planned, new, both = (f"{share:.0f}%" for share in shares(text))
    assert f"{planned} of the draws around the planned averages, {new} around the new ones and {both} around the average of both" in page
    for name in ("Planned shuffles", "New shuffles", "Average of both"):
        line = next(line for line in text.splitlines() if line.startswith(name))
        counts, p = re.findall(r"(?:plain|advice|tool) (\d+)", line), re.findall(r"(0\.\d{4}) against", line)
        *shown, help_p, warning_p = re.search(rf"\| {name} \| (\d+) of 40 \| (\d+) of 40 \| (\d+) of 40 \| (\S+) \| (\S+) \|", page).groups()
        assert shown == counts and [float(help_p), float(warning_p)] == pytest.approx([float(value) for value in p], abs=0.004)
