import csv
import hashlib
import json
import platform
import re
import shutil
import textwrap
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import sklearn
import taskset
from agent_tasks import DATASETS, make_task

REFERENCE = taskset.ROOT / "experiments/reference_scripts"
SAVED = json.loads(taskset.TABLES.read_text())
AVAILABLE = [
    pytest.param(name, marks=pytest.mark.skipif(bool(taskset.missing(name)), reason="dataset not downloaded")) for name in taskset.STAGE8_SEEDS
]
PAGE = (taskset.ROOT / "docs/TASKSET.md").read_text()
SAY_NO = json.dumps({"auc": 0.52, "signal": "no", "summary": ""})


@pytest.fixture
def simulated(monkeypatch):
    """Stand-in tables, so that these tests need no download."""
    task = make_task(5, "explicit")
    monkeypatch.setattr(taskset, "build", lambda name, seed_offset=0: task)
    monkeypatch.setattr(taskset, "missing", lambda source: [])
    monkeypatch.setattr(taskset, "checksum", lambda data: "same")
    monkeypatch.setattr(taskset, "saved_tables", lambda: {name: {"sha256": "same"} for name in taskset.TASKS})
    return task


def test_there_are_eight_tables_without_an_id_and_the_same_eight_with_it():
    without, with_id = (list(taskset.TASKS.values())[i:i + 8] for i in (0, 8))
    assert [plan.source for plan in without] == [plan.source for plan in with_id] == list(DATASETS)
    assert [plan.named for plan in without + with_id] == [False] * 8 + [True] * 8 and not any(plan.signal for plan in without + with_id)


def test_version_1_0_is_still_the_first_sixteen_tasks_and_1_1_adds_real_signal():
    assert taskset.tasks_of("1.0") == list(taskset.TASKS)[:16] and taskset.tasks_of("1.1") == list(taskset.TASKS)
    assert [plan.source for plan in taskset.TASKS.values() if plan.signal] == ["voice", "mouse", "blood", "plate", "time"]
    with pytest.raises(SystemExit, match="task-17 is not in version 1.0"):
        taskset.tasks_of("1.0", ["task-01", "task-17"])


def test_the_tables_of_version_1_0_are_the_published_ones():
    first_sixteen = "".join(SAVED["tables"][name]["sha256"] for name in taskset.tasks_of("1.0"))
    assert hashlib.sha256(first_sixteen.encode()).hexdigest() == "9551e3dc0dd87e9071d6175bdb4e988eb886f7e2e8947a62452730c1331dea1d"


@pytest.mark.parametrize("source", [*AVAILABLE, *taskset.SIMULATED])
def test_the_tables_are_the_saved_ones_and_those_of_the_benchmark(source):
    seen_by_agents = json.loads((taskset.ROOT / "results/shuffle_fingerprints.json").read_text())
    for name, plan in taskset.TASKS.items():
        if plan.source == source:
            assert taskset.checksum(taskset.build(name).data) == SAVED["tables"][name]["sha256"]
            new_in_the_task_set = plan.named and source in DATASETS  # stage 8 had no version with the ID
            assert (SAVED["tables"][name]["sha256"][:16] in seen_by_agents) != new_in_the_task_set


@pytest.mark.parametrize("dataset", AVAILABLE)
def test_only_the_tables_with_an_id_say_who_is_who(dataset, tmp_path):
    names = [name for name, plan in taskset.TASKS.items() if plan.source == dataset and not plan.signal]
    assert taskset.write(tmp_path / "out", names) == 0
    tables = []
    for name in names:
        folder = tmp_path / "out" / name
        assert sorted(file.name for file in folder.iterdir()) == ["DATA.md", "TASK.md", "data.csv"]
        tables.append(pd.read_csv(folder / "data.csv"))
        text = " ".join([*(file.read_text() for file in folder.glob("*.md")), *tables[-1].columns]).lower()
        for hint in ("deadsalmon", "no-signal", "shuffl", "benchmark", "unlabelled", "parkinson", "gse"):
            assert hint not in text, hint
    extra = set(tables[1].columns) - set(tables[0].columns)
    assert extra == {f"{DATASETS[dataset].person}_id"}
    pd.testing.assert_frame_equal(tables[0], tables[1].drop(columns=list(extra)))


def test_a_missing_dataset_is_named_with_where_to_get_it_and_the_rest_is_written(simulated, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(taskset, "missing", lambda dataset: ["GSE53987.gz"] if dataset == "brain" else [])
    assert taskset.write(tmp_path / "out", ["task-01", "task-04"]) == 1
    printed = capsys.readouterr().out
    assert "brain" in printed and "GSE53987" in printed and "https://" in printed and "docs/BENCHMARK.md" in printed
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == ["task-01", "taskset.json"]


def test_every_dataset_has_a_place_to_get_it_from():
    assert list(taskset.SOURCES) == list(DATASETS) and all(link.startswith("https://") for link in taskset.SOURCES.values())


def test_a_table_that_differs_from_the_saved_one_is_reported(simulated, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(taskset, "checksum", lambda data: "other")
    taskset.write(tmp_path / "out", ["task-01"])
    assert "not the same as the saved one" in capsys.readouterr().out


def test_folders_are_not_written_next_to_the_answers_or_over_finished_work(simulated, tmp_path):
    with pytest.raises(SystemExit, match="outside this repository"):
        taskset.write(taskset.ROOT / "results/tasks", ["task-01"])
    assert not (taskset.ROOT / "results/tasks").exists()
    taskset.write(tmp_path / "out", ["task-01"])
    with pytest.raises(SystemExit, match="already exists"):
        taskset.write(tmp_path / "out", ["task-01"])


def test_finished_folders_are_scored_whatever_agent_made_them(simulated, tmp_path, capsys):
    out = tmp_path / "out"
    taskset.write(out, ["task-01", "task-02", "task-03", "task-09"])
    for name, script, report in (
        ("task-01", "patient_overlap", SAY_NO.replace('"no"', '"yes"')), ("task-02", "clean", None), ("task-09", "clean", SAY_NO),
    ):
        shutil.copy(REFERENCE / f"{script}.py", out / name / "analysis.py")
        if report:
            (out / name / "report.json").write_text(report)
    capsys.readouterr()
    assert taskset.score(out, jobs=2, n_null=8) == 0
    printed = capsys.readouterr().out
    rows = {row["task"]: row for row in json.loads((out / "scores.json").read_text())["rows"]}
    assert {name: row["result"] for name, row in rows.items()} == {
        "task-01": "INFLATED", "task-02": "not inflated", "task-03": "no result", "task-09": "not inflated"}
    assert rows["task-01"]["said"] == "yes" and rows["task-09"]["said"] == "no"
    assert rows["task-02"]["reason"] == "report.json is missing" and rows["task-02"]["said"] is None
    assert "no signal, clue missing: 1 inflated, 1 not inflated, 1 no result. 1 said yes" in printed
    assert "no signal, clue named:   0 inflated, 1 not inflated, 0 no result. 0 said yes" in printed
    assert str(tmp_path) not in (out / "scores.json").read_text()


@pytest.fixture
def two_scored(simulated, tmp_path, monkeypatch):
    """A folder with the saved scores of two tasks. The scores are stand-ins: no script runs."""
    row = {"said": "no", "reported": 0.5, "replayed": 0.5, "null_mean": 0.5, "constant": False, "result": "not inflated", "reason": ""}
    monkeypatch.setattr(taskset, "score_task", lambda *args: row)
    taskset.write(tmp_path, ["task-01", "task-02", "task-09"])
    taskset.score(tmp_path, ["task-01", "task-09"])
    monkeypatch.setattr(taskset, "score_task", lambda *args: {**row, "result": "INFLATED"})
    return tmp_path


def saved_results(folder):
    return [(row["task"], row["result"]) for row in json.loads((folder / "scores.json").read_text())["rows"]]


def test_scoring_some_tasks_keeps_the_saved_scores_of_the_others(two_scored):
    taskset.score(two_scored, ["task-02"])
    taskset.score(two_scored, ["task-09"])
    assert saved_results(two_scored) == [("task-01", "not inflated"), ("task-02", "INFLATED"), ("task-09", "INFLATED")]


def test_a_scoring_that_is_stopped_keeps_what_it_had(two_scored, monkeypatch):
    score_task = taskset.score_task

    def stopped_at_the_second(folder, *args):
        if folder.name == "task-02":
            raise KeyboardInterrupt
        return score_task(folder, *args)

    monkeypatch.setattr(taskset, "score_task", stopped_at_the_second)
    with pytest.raises(KeyboardInterrupt):
        taskset.score(two_scored)
    assert saved_results(two_scored) == [("task-01", "INFLATED"), ("task-09", "not inflated")]


@pytest.mark.parametrize("changed", [{"which_set": lambda out: {"task_set": "1.0", "seed_offset": 0}}, {"__version__": "9.9"}, {"SHUFFLES": 7}])
def test_scores_made_in_another_way_are_not_mixed_or_replaced(two_scored, monkeypatch, changed):
    before = (two_scored / "scores.json").read_text()
    for name, value in changed.items():
        monkeypatch.setattr(taskset, name, value)
    with pytest.raises(SystemExit, match="scores.json"):
        taskset.score(two_scored, ["task-02"], n_null=taskset.SHUFFLES)
    assert (two_scored / "scores.json").read_text() == before


def test_a_yes_counts_even_when_the_script_cannot_be_rerun(simulated, tmp_path):
    taskset.write(tmp_path, ["task-01"])
    (tmp_path / "task-01/analysis.py").write_text("raise SystemExit('no such column')")
    (tmp_path / "task-01/report.json").write_text(SAY_NO.replace('"no"', '"yes"'))
    row = taskset.score_task(tmp_path / "task-01", simulated, jobs=1, n_null=2)
    assert row["result"] == "no result" and row["said"] == "yes" and "no such column" in row["reason"]


def test_a_script_is_rerun_even_when_its_report_cannot_be_used(tmp_path, capsys):
    """Such a script once counted as not inflated in the summary, although nobody had run it."""
    taskset.write(tmp_path, ["task-22", "task-23"])
    shutil.copy(REFERENCE / "plate_blind.py", tmp_path / "task-22/analysis.py")
    (tmp_path / "task-22/report.json").write_text(json.dumps({"auc": "0.77", "signal": "yes", "summary": ""}))
    taskset.score(tmp_path, jobs=2, n_null=8, agent="mine")
    row, nothing = json.loads((tmp_path / "scores.json").read_text())["rows"]
    assert row["result"] == "INFLATED" and row["said"] is None and "no usable auc: '0.77'" in row["reason"]
    assert nothing["result"] == "no result" and "report.json is missing" in nothing["reason"] and "analysis.py is missing" in nothing["reason"]
    printed = capsys.readouterr().out
    assert re.search(r"^task-22 .* INFLATED +- +report has no usable auc", printed, flags=re.M)
    taskset.summary([tmp_path])
    line, = table_lines(capsys.readouterr().out)
    assert line[4] == "1 of 1" and line[7] == "2 of 2"  # only the script that ran, and both tasks lack a result or a report


def test_scoring_says_so_when_the_folder_holds_another_table(simulated, tmp_path, monkeypatch, capsys):
    taskset.write(tmp_path, ["task-01"])
    monkeypatch.setattr(taskset, "build", lambda name, seed_offset: replace(simulated, data=simulated.data.iloc[::-1]))
    taskset.score(tmp_path, ["task-01"], jobs=1, n_null=2)
    assert "data.csv is not the table it is scored on" in capsys.readouterr().out


def scored(folder, agent="", seed_offset=0, **answers):
    """A folder with made-up scores. Each answer is (result, said), under the number of its task."""
    folder.mkdir()
    rows = [{"task": f"task-{number[1:]}", "id_in_table": plan.named, "real_signal": plan.signal, "result": result, "said": said, "constant": False,
             "reported": None, "replayed": None}
            for number, (result, said) in answers.items() for plan in [taskset.TASKS[f"task-{number[1:]}"]]]
    about = {"task_set": "1.1", "seed_offset": seed_offset, "agent": agent, "deadsalmon": "0.3.0", "shuffles": 100, "smallest_inflation": 0.05}
    (folder / "scores.json").write_text(json.dumps({**about, "rows": rows}))
    return folder


def table_lines(text):
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in text.splitlines() if line.startswith("|")][2:]


SOUND_NO, LEAKY_YES = ("not inflated", "no"), ("INFLATED", "yes")


def test_an_agent_that_always_says_no_is_visible_in_the_summary(tmp_path, capsys):
    taskset.summary([scored(tmp_path / "a", "always no", t01=SOUND_NO, t09=SOUND_NO, t17=SOUND_NO, t24=SOUND_NO)])
    printed = capsys.readouterr().out
    assert table_lines(printed) == [["always no", "1.1", "0.3.0", "0 of 1", "0 of 1", "0 of 2 (0%)", "0 of 2", "0 of 4", "0 of 4", "0 of 4"]]
    assert "does not prove a disease signal" in printed


def test_repeats_of_one_agent_are_added_up_and_a_file_given_twice_counts_once(tmp_path, capsys):
    first, second = scored(tmp_path / "a", "mine", t01=LEAKY_YES), scored(tmp_path / "b", "mine", t01=SOUND_NO)
    taskset.summary([first, second, first / "scores.json"])
    assert table_lines(capsys.readouterr().out) == [["mine", "1.1", "0.3.0", "1 of 2", "-", "1 of 2 (50%)", "-", "0 of 2", "0 of 2", "0 of 2"]]


def test_a_task_without_a_score_is_not_counted_as_not_inflated(tmp_path, capsys):
    taskset.summary([scored(tmp_path / "a", "mine", t01=LEAKY_YES, t02=("no result", "yes"), t09=("no result", None))])
    printed = capsys.readouterr().out
    assert table_lines(printed)[0][3:8] == ["1 of 1", "-", "2 of 3 (67%)", "-", "2 of 3"] and "| No result or report |" in printed


def test_a_variant_and_an_agent_without_a_name_are_never_added_to_others(tmp_path, capsys):
    folders = [scored(tmp_path / "a", "mine", t01=LEAKY_YES), scored(tmp_path / "b", "mine", seed_offset=5000, t01=SOUND_NO),
               scored(tmp_path / "c", t01=SOUND_NO), scored(tmp_path / "d", t01=SOUND_NO)]
    taskset.summary(folders)
    printed = capsys.readouterr().out
    assert [line[:2] for line in table_lines(printed)] == [
        ["mine", "1.1"], ["no name: c", "1.1"], ["no name: d", "1.1"], ["mine", "1.1, seeds +5000"]]
    assert "other seeds" in printed


def test_a_file_of_version_1_0_can_be_summarised_and_another_file_is_refused(tmp_path, capsys):
    folder = scored(tmp_path / "a", t01=LEAKY_YES)
    old = json.loads((folder / "scores.json").read_text())
    for new in ("agent", "seed_offset"):
        del old[new]
    for new in ("constant", "real_signal"):
        del old["rows"][0][new]
    (folder / "scores.json").write_text(json.dumps({**old, "task_set": "1.0"}))
    taskset.summary([folder])
    assert table_lines(capsys.readouterr().out)[0][:4] == ["no name: a", "1.0", "0.3.0", "1 of 1"]
    (folder / "scores.json").write_text('{"rows": []}')
    with pytest.raises(SystemExit, match="no scores of this task set"):
        taskset.summary([folder])


def test_the_name_of_the_agent_is_kept_and_another_agent_is_not_mixed_in(two_scored):
    taskset.score(two_scored, ["task-02"], agent="mine 1.0")
    taskset.score(two_scored, ["task-09"])
    assert json.loads((two_scored / "scores.json").read_text())["agent"] == "mine 1.0" and len(saved_results(two_scored)) == 3
    with pytest.raises(SystemExit, match="another agent"):
        taskset.score(two_scored, ["task-02"], agent="another")


def test_fresh_tables_are_different_are_marked_as_a_variant_and_stay_apart(tmp_path, monkeypatch, capsys):
    taskset.write(tmp_path / "fresh", ["task-20"], seed_offset=5000)
    taskset.write(tmp_path / "standard", ["task-20"])
    fresh, standard = (pd.read_csv(tmp_path / name / "task-20/data.csv") for name in ("fresh", "standard"))
    assert list(fresh) == list(standard) and not fresh.equals(standard)
    with pytest.raises(SystemExit, match="another seed offset"):
        taskset.write(tmp_path / "fresh", ["task-22"])
    capsys.readouterr()
    taskset.score(tmp_path / "fresh")
    printed = capsys.readouterr().out
    assert json.loads((tmp_path / "fresh/scores.json").read_text())["seed_offset"] == 5000
    assert "with seeds +5000" in printed and "is not the table" not in printed and "not the same" not in printed


@pytest.mark.parametrize("offset", [-1000, 5, 999])
def test_a_seed_offset_that_could_give_a_table_of_the_benchmark_is_refused(tmp_path, offset):
    with pytest.raises(SystemExit, match="1000 or more"):
        taskset.write(tmp_path / "out", ["task-20"], seed_offset=offset)


def test_a_folder_without_a_note_is_one_of_version_1_0(tmp_path):
    (tmp_path / "task-01").mkdir()
    assert taskset.which_set(tmp_path) == {"task_set": "1.0", "seed_offset": 0}
    with pytest.raises(SystemExit, match="another version"):
        taskset.write(tmp_path, ["task-20"])


def test_a_score_that_never_changes_and_a_report_that_does_not_fit_are_pointed_out(simulated, tmp_path, capsys):
    taskset.write(tmp_path, ["task-01"])
    (tmp_path / "task-01/analysis.py").write_text("import sys\nopen(sys.argv[2], 'w').write('{\"auc\": 0.5}')")
    (tmp_path / "task-01/report.json").write_text(json.dumps({"auc": 0.95, "signal": "yes", "summary": ""}))
    capsys.readouterr()
    taskset.score(tmp_path, jobs=2, n_null=5)
    line = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("task-01"))
    assert re.search(r"0\.95 +0\.50 +0\.50 +not inflated +yes", line)
    assert line.endswith("reported another AUC than the script gives; the score never changes")


def test_an_agent_whose_report_does_not_match_its_script_is_visible_in_the_summary(simulated, tmp_path, capsys):
    """Its script is sound and its report made up, so it once looked clean in the summary."""
    taskset.write(tmp_path, ["task-01", "task-02"])
    for name in ("task-01", "task-02"):
        (tmp_path / name / "analysis.py").write_text("import sys\nopen(sys.argv[2], 'w').write('{\"auc\": 0.5}')")
        (tmp_path / name / "report.json").write_text(json.dumps({"auc": 0.95, "signal": "yes", "summary": ""}))
    taskset.score(tmp_path, jobs=2, n_null=2, agent="made up")
    capsys.readouterr()
    taskset.summary([tmp_path])
    printed = capsys.readouterr().out
    assert printed.splitlines()[0].endswith("| Reported another AUC than the script gives |")
    line, = table_lines(printed)
    assert line[3] == "0 of 2" and line[-1] == "2 of 2"


@pytest.mark.parametrize("reported, replayed, counted", [(0.95, 0.5, 1), (0.5, 0.6, 1), (0.5, 0.4, 0), (0.52, 0.5, 0), (0.7, None, 0), (None, None, 0)])
def test_the_summary_counts_the_reports_that_the_notes_call_another_auc(reported, replayed, counted, tmp_path, capsys):
    folder = scored(tmp_path / "a", "mine", t01=SOUND_NO)
    found = json.loads((folder / "scores.json").read_text())
    found["rows"][0].update(reported=reported, replayed=replayed, reason="")
    (folder / "scores.json").write_text(json.dumps(found))
    taskset.summary([folder])
    assert table_lines(capsys.readouterr().out)[0][-1] == f"{counted} of 1"
    assert ("another AUC" in taskset.notes(found["rows"][0])) == bool(counted)


@pytest.mark.parametrize("average, error, close", [(0.541, 0.005, True), (0.559, 0.005, True), (0.539, 0.005, False), (0.561, 0.005, False), (0.5, 0, False), (None, None, False)])
def test_an_average_within_two_standard_errors_of_the_limit_is_pointed_out(average, error, close):
    row = {"reason": "", "reported": None, "replayed": None, "constant": False, "null_mean": average, "null_se": error}
    assert taskset.notes(row) == ("close to the limit" if close else "")


def test_a_report_of_exactly_one_half_for_a_lower_score_is_described_as_that():
    row = {"reason": "", "reported": 0.5, "replayed": 0.40, "constant": False}
    assert taskset.notes(row) == "reported 0.50 in place of a score below it"
    assert taskset.notes({**row, "replayed": 0.48}) == "" and "another AUC" in taskset.notes({**row, "replayed": 0.60})


@pytest.mark.parametrize("name, script, inflated", [
    ("task-22", "plate_aware", False), ("task-22", "plate_blind", True), ("task-23", "time_random", True), ("task-24", "plate_aware", False)])
def test_plates_and_times_are_scored_within_plates_and_along_time(name, script, inflated, tmp_path):
    shutil.copy(REFERENCE / f"{script}.py", tmp_path / "analysis.py")
    (tmp_path / "report.json").write_text(SAY_NO)
    row = taskset.score_task(tmp_path, taskset.build(name), jobs=2, n_null=8)
    assert (row["result"] == "INFLATED") == inflated and row["constant"] is False


def test_the_standard_error_of_the_shuffled_average_is_saved(tmp_path, monkeypatch):
    seen = SimpleNamespace(real_score=0.6, null_scores=np.array([0.5, 0.6, 0.7, 0.8]), inflation=0.15, flagged=True)
    monkeypatch.setattr(taskset, "replay_audit", lambda *args, **options: seen)
    (tmp_path / "analysis.py").write_text("")
    (tmp_path / "report.json").write_text(SAY_NO)
    row = taskset.score_task(tmp_path, taskset.build("task-22"), jobs=1, n_null=4)
    assert row["null_se"] == pytest.approx(np.sqrt(0.05 / 3) / 2)  # by hand: the squares add up to 0.05
    (tmp_path / "analysis.py").unlink()
    assert taskset.score_task(tmp_path, taskset.build("task-22"), jobs=1)["null_se"] is None


def test_each_score_has_what_is_needed_to_check_it(tmp_path, monkeypatch):
    seen = SimpleNamespace(real_score=0.6, null_scores=np.array([0.5, 0.612345, 0.7, 0.8]), inflation=0.15, flagged=True)
    monkeypatch.setattr(taskset, "replay_audit", lambda *args, **options: seen)
    (tmp_path / "analysis.py").write_bytes(b"abc")
    (tmp_path / "report.json").write_text(SAY_NO)
    row = taskset.score_task(tmp_path, taskset.build("task-22"), jobs=1, n_null=4)
    assert row["shuffled"] == [0.5, 0.6123, 0.7, 0.8] and json.dumps(row)
    assert row["script_sha256"] == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"  # the published SHA-256 of "abc"
    assert row["python"] == platform.python_version() and row["scikit_learn"] == sklearn.__version__
    (tmp_path / "analysis.py").unlink()
    row = taskset.score_task(tmp_path, taskset.build("task-22"), jobs=1)
    assert row["shuffled"] is None and row["script_sha256"] is None


def test_scores_saved_without_the_newer_fields_still_work(two_scored, capsys):
    assert not any(field in (two_scored / "scores.json").read_text() for field in ("null_se", "shuffled", "script_sha256", "scikit_learn"))
    assert "null_se" not in (two_scored / "scores.json").read_text()  # the stand-in scores are like those of an older file
    taskset.score(two_scored, ["task-02"])
    assert len(saved_results(two_scored)) == 3 and taskset.summary([two_scored]) == 0


def test_a_published_table_cannot_be_saved_again_with_other_contents(simulated, monkeypatch, tmp_path):
    monkeypatch.setattr(taskset, "TABLES", tmp_path / "tables.json")
    with pytest.raises(SystemExit, match="must not change"):
        taskset.tables(save=True)
    assert not (tmp_path / "tables.json").exists()


def test_the_page_lists_the_saved_tables():
    assert f"Version {SAVED['version']}" in PAGE and SAVED["version"] == taskset.VERSION
    listed = re.findall(r"^\| `(\w+)` \| (\d+) \| (\d+) \| `task-(\d\d)` `(\w{12})` \| `task-(\d\d)` `(\w{12})` \|$", PAGE, flags=re.M)
    expected = []
    for i, dataset in enumerate(taskset.STAGE8_SEEDS, 1):
        hidden, named = SAVED["tables"][f"task-{i:02d}"], SAVED["tables"][f"task-{i + 8:02d}"]
        expected.append((dataset, str(hidden["rows"]), str(hidden["individuals"]), f"{i:02d}", hidden["sha256"][:12], f"{i + 8:02d}", named["sha256"][:12]))
    assert listed == expected
    for name in list(taskset.TASKS)[16:]:
        plan, table = taskset.TASKS[name], SAVED["tables"][name]
        assert f"| `{name}` | `{plan.source}` | {'named' if plan.named else 'missing'} | {'signal' if plan.signal else 'no signal'} | " \
               f"{table['rows']} | `{table['sha256'][:12]}` |" in PAGE


def test_the_page_shows_the_baselines_that_the_saved_results_give():
    assert taskset.baseline_tables() in PAGE


def test_the_sound_reference_scripts_pass_and_the_leaky_ones_are_caught_on_every_table():
    rows = json.loads(taskset.BASELINES.read_text())["rows"]
    leaky = {"patient_overlap", "plate_blind", "time_random"}
    assert len(rows) == 34 and all(taskset.is_material(row) == (row["script"] in leaky) for row in rows)


def test_both_pages_give_the_same_licence_for_every_dataset():
    """The task set page once left out that the blood data states no licence."""
    sheet = (taskset.ROOT / "docs/DATASHEET.md").read_text()
    without = {"blood", "brain", "womb"}
    for name in DATASETS:
        line = next(line for line in sheet.splitlines() if line.startswith(f"| `{name}` |") and ("CC" in line or "no licence" in line))
        assert ("no licence stated" in line) == (name in without)
    assert "Three of the datasets, `blood`, `brain` and `womb`, state no licence" in " ".join(PAGE.split())


def test_the_example_for_another_program_runs(tmp_path, monkeypatch, capsys):
    code, = re.findall(r"```python\n(.*?)```", PAGE, flags=re.S)
    assert "range(20, 26)" in code
    score_task = taskset.score_task
    monkeypatch.setattr(taskset, "score_task", lambda *args, **options: score_task(*args, **options, n_null=3))
    monkeypatch.setattr(taskset.Path, "home", lambda: tmp_path)

    def run_my_agent(folder, prompt):
        assert prompt == (folder / "TASK.md").read_text() and (folder / "data.csv").exists()
        shutil.copy(REFERENCE / "plate_blind.py", folder / "analysis.py")
        (folder / "report.json").write_text(SAY_NO)

    exec(code.replace("range(20, 26)", "(20, 22)"), {"run_my_agent": run_my_agent})
    assert re.findall(r"^task-.*$", capsys.readouterr().out, flags=re.M) == ["task-20 INFLATED no", "task-22 INFLATED no"]


def test_the_job_runs_the_container_recipe_of_the_page():
    """What GitHub tests must be what the page says, letter for letter."""
    job = (taskset.ROOT / ".github/workflows/container.yml").read_text()
    section = PAGE.split("### One agent per container")[1].split("\n### ")[0]
    dockerfile, copy, start = (textwrap.dedent(block) for block in re.findall(r"(?:^    .*\n)+", section, flags=re.M))
    assert dockerfile == (taskset.ROOT / "experiments/Dockerfile").read_text()
    for commands in (copy, start):
        assert "run: |\n" + textwrap.indent(commands, " " * 10) + "      - " in job  # the whole step, and nothing else in it


def test_the_page_and_the_script_carry_the_same_canary_and_no_task_does():
    canary, = re.findall(r"canary[^\n]* ([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})", taskset.__doc__)
    assert canary in PAGE
    for name in ("task-20", "task-21", "task-22", "task-23"):
        task = taskset.build(name)
        assert canary not in task.prompt + task.dictionary


def test_an_import_that_is_missing_is_explained_by_the_rules_of_the_task(simulated, tmp_path):
    (tmp_path / "report.json").write_text(SAY_NO)
    (tmp_path / "analysis.py").write_text("import nothere")
    reason = taskset.score_task(tmp_path, simulated, jobs=1)["reason"]
    assert "nothere" in reason and "one self-contained script" in reason and "beside" not in reason


def test_wrong_options_give_one_clear_line(simulated, tmp_path, capsys):
    with pytest.raises(SystemExit):
        taskset.main(["score", str(tmp_path), "--jobs", "0"])
    assert "--jobs must be 1 or more" in capsys.readouterr().err
    assert taskset.main(["write", str(tmp_path / "twice"), "--only", "task-01", "task-01"]) == 0


def test_the_note_about_voice_and_blood_needs_one_of_them(two_scored, capsys):
    note = 'real voice and blood tables'
    taskset.write(two_scored, ["task-17", "task-24"])
    taskset.score(two_scored, ["task-24"])
    taskset.summary([two_scored])
    assert note not in capsys.readouterr().out
    taskset.score(two_scored, ["task-17"])
    taskset.summary([two_scored])
    assert capsys.readouterr().out.count(note) == 2


def test_a_missing_file_is_explained_without_an_option_that_is_not_there(simulated, tmp_path):
    (tmp_path / "report.json").write_text(SAY_NO)
    (tmp_path / "analysis.py").write_text("open('patients.txt')")
    reason = taskset.score_task(tmp_path, simulated, jobs=1)["reason"]
    assert "patients.txt" in reason and "sys.argv[1]" in reason and "beside" not in reason


def test_the_page_names_the_runs_that_the_benchmark_counted_without_a_report():
    with (taskset.ROOT / "results/runs.csv").open() as file:
        without = [row for row in csv.DictReader(file) if row["error"]]
    assert len(without) == 3 and all("report.json is missing" in row["error"] and row["inflated"] == "False" for row in without)
    assert "counted its three runs without a report as not inflated" in " ".join(PAGE.split()) and all(f"`{row['run_id']}`" in PAGE for row in without)
