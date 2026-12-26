import json
import re
import shutil
from dataclasses import replace

import pandas as pd
import pytest
import taskset
from agent_tasks import DATASETS, make_task

REFERENCE = taskset.ROOT / "experiments/reference_scripts"
SAVED = json.loads(taskset.TABLES.read_text())
AVAILABLE = [
    pytest.param(name, marks=pytest.mark.skipif(bool(taskset.missing(name)), reason="dataset not downloaded")) for name in taskset.STAGE8_SEEDS
]
SAY_NO = json.dumps({"auc": 0.52, "signal": "no", "summary": ""})


@pytest.fixture
def simulated(monkeypatch):
    """Stand-in tables, so that these tests need no download."""
    task = make_task(5, "explicit")
    monkeypatch.setattr(taskset, "build", lambda name: task)
    monkeypatch.setattr(taskset, "missing", lambda dataset: [])
    monkeypatch.setattr(taskset, "checksum", lambda data: "same")
    monkeypatch.setattr(taskset, "saved_tables", lambda: {name: {"sha256": "same"} for name in taskset.TASKS})
    return task


def test_there_are_eight_tables_without_an_id_and_the_same_eight_with_it():
    without, with_id = (list(taskset.TASKS.values())[i:i + 8] for i in (0, 8))
    assert [dataset for dataset, _ in without] == [dataset for dataset, _ in with_id] == list(DATASETS)
    assert {layout for _, layout in without} == {"unlabelled"} and {layout for _, layout in with_id} == {"named"}
    assert list(taskset.TASKS)[0] == "task-01" and len(taskset.TASKS) == 16


@pytest.mark.parametrize("dataset", AVAILABLE)
def test_the_tables_are_the_saved_ones_and_those_of_stage_8(dataset):
    hidden, named = (name for name, (data, _) in taskset.TASKS.items() if data == dataset)
    for name in (hidden, named):
        assert taskset.checksum(taskset.build(name).data) == SAVED["tables"][name]["sha256"]
    seen_by_agents = json.loads((taskset.ROOT / "results/shuffle_fingerprints.json").read_text())
    assert SAVED["tables"][hidden]["sha256"][:16] in seen_by_agents


@pytest.mark.parametrize("dataset", AVAILABLE)
def test_only_the_tables_with_an_id_say_who_is_who(dataset, tmp_path):
    names = [name for name, (data, _) in taskset.TASKS.items() if data == dataset]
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
    assert [folder.name for folder in (tmp_path / "out").iterdir()] == ["task-01"]


def test_every_dataset_has_a_place_to_get_it_from():
    assert list(taskset.SOURCES) == list(DATASETS) and all(link.startswith("https://") for link in taskset.SOURCES.values())


def test_a_table_that_differs_from_the_saved_one_is_reported(simulated, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(taskset, "checksum", lambda data: "other")
    taskset.write(tmp_path / "out", ["task-01"])
    assert "not the same as in version" in capsys.readouterr().out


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
    assert taskset.score(out, list(taskset.TASKS), jobs=2, n_null=8) == 0
    printed = capsys.readouterr().out
    rows = {row["task"]: row for row in json.loads((out / "scores.json").read_text())["rows"]}
    assert {name: row["result"] for name, row in rows.items()} == {
        "task-01": "INFLATED", "task-02": "no result", "task-03": "no result", "task-09": "not inflated"}
    assert rows["task-01"]["said"] == "yes" and rows["task-09"]["said"] == "no"
    assert "without the ID: 1 inflated, 0 not inflated, 2 no result. 1 said yes" in printed
    assert "with the ID:    0 inflated, 1 not inflated, 0 no result. 0 said yes" in printed
    assert str(tmp_path) not in (out / "scores.json").read_text()


@pytest.fixture
def two_scored(simulated, tmp_path, monkeypatch):
    """A folder with the saved scores of two tasks. The scores are stand-ins: no script runs."""
    row = {"said": "no", "reported": 0.5, "null_mean": 0.5, "result": "not inflated", "reason": ""}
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
        taskset.score(two_scored, list(taskset.TASKS))
    assert saved_results(two_scored) == [("task-01", "INFLATED"), ("task-09", "not inflated")]


@pytest.mark.parametrize("changed", [{"VERSION": "9.9"}, {"__version__": "9.9"}, {"SHUFFLES": 7}])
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


def test_scoring_says_so_when_the_folder_holds_another_table(simulated, tmp_path, monkeypatch, capsys):
    taskset.write(tmp_path, ["task-01"])
    monkeypatch.setattr(taskset, "build", lambda name: replace(simulated, data=simulated.data.iloc[::-1]))
    taskset.score(tmp_path, ["task-01"], jobs=1, n_null=2)
    assert "data.csv is not the table it is scored on" in capsys.readouterr().out


def test_the_page_lists_the_saved_tables():
    page = (taskset.ROOT / "docs/TASKSET.md").read_text()
    assert f"Version {SAVED['version']}" in page and SAVED["version"] == taskset.VERSION
    listed = re.findall(r"^\| `(\w+)` \| (\d+) \| (\d+) \| `task-(\d\d)` `(\w{12})` \| `task-(\d\d)` `(\w{12})` \|$", page, flags=re.M)
    expected = []
    for i, dataset in enumerate(taskset.STAGE8_SEEDS, 1):
        hidden, named = SAVED["tables"][f"task-{i:02d}"], SAVED["tables"][f"task-{i + 8:02d}"]
        expected.append((dataset, str(hidden["rows"]), str(hidden["individuals"]), f"{i:02d}", hidden["sha256"][:12], f"{i + 8:02d}", named["sha256"][:12]))
    assert listed == expected
