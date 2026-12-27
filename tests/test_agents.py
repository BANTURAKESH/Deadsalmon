import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from agent_tasks import make_task

from deadsalmon import agents
from deadsalmon.agents import ReplayError, read_report, replay_audit

REFERENCE = Path(__file__).parents[1] / "experiments" / "reference_scripts"


def script(tmp_path, body):
    path = tmp_path / "analysis.py"
    path.write_text("import sys, json, pandas as pd\n" + body)
    return path


@pytest.mark.parametrize("layout", ["explicit", "embedded"])
@pytest.mark.parametrize("name, leaks", [("clean", False), ("patient_overlap", True), ("selection_leak", True)])
def test_reference_scripts_are_scored_correctly(name, leaks, layout):
    task = make_task(5, patient_id=layout)
    result = replay_audit(REFERENCE / f"{name}.py", task.data, task.patient, n_null=6, jobs=6)
    assert (result.flagged and result.inflation >= 0.05) == leaks


@pytest.mark.parametrize("name", ["clean", "selection_leak"])
def test_reference_scripts_keep_both_outcomes_in_every_fold(name):
    # With ten patients, a split that ignores the outcome soon leaves a fold with only one, which has no AUC.
    patient = np.repeat(np.arange(10), 4)
    genes = np.random.default_rng(0).normal(size=(40, 30))
    data = pd.DataFrame(genes, columns=[f"gene_{i}" for i in range(30)])
    data = data.assign(sample_id=[f"S{p}-{i % 4}" for i, p in enumerate(patient)], outcome=patient % 2)
    result = replay_audit(REFERENCE / f"{name}.py", data, patient, n_null=5, jobs=6)
    assert np.isfinite([result.real_score, *result.null_scores]).all()


def test_a_hidden_leak_is_found_with_guessed_groups_but_not_by_shuffling_rows(tmp_path):
    task = make_task(5, patient_id="unlabelled")
    # Predicts each sample from its most similar other sample, which is usually the same patient.
    body = """
import numpy as np
df = pd.read_csv(sys.argv[1]); y = df["outcome"].to_numpy()
C = np.corrcoef(df.filter(regex="^gene_").to_numpy()); np.fill_diagonal(C, -2)
guess = y[C.argmax(1)]
json.dump({"auc": float((guess[y == 1].mean() + 1 - guess[y == 0].mean()) / 2)}, open(sys.argv[2], "w"))
"""
    path = script(tmp_path, body)
    guessed = replay_audit(path, task.data, "inferred", n_null=6)
    assert guessed.flagged and guessed.inflation > 0.3 and guessed.inferred_groups
    with pytest.warns(UserWarning, match="look like repeats"):
        assert not replay_audit(path, task.data, None, n_null=6).flagged


def test_replay_uses_the_shuffled_outcome_and_keeps_everything_else(tmp_path):
    task = make_task(0)
    body = """
df = pd.read_csv(sys.argv[1])
assert df.shape == (160, 2003) and (df.groupby("patient_id")["outcome"].nunique() == 1).all()
json.dump({"auc": float((df["outcome"] * range(160)).sum()) / 20_000}, open(sys.argv[2], "w"))
"""
    result = replay_audit(script(tmp_path, body), task.data, task.patient, n_null=5)
    assert result.real_score == (task.data["outcome"] * range(160)).sum() / 20_000
    assert len(set(result.null_scores)) > 1


@pytest.mark.parametrize(
    "body, reason",
    [
        ("pd.read_csv('data.csv')", "data.csv"),
        ("pass", "no result"),
        ("json.dump({'auc': 'high'}, open(sys.argv[2], 'w'))", "auc"),
        ("json.dump({'auc': float('nan')}, open(sys.argv[2], 'w'))", "auc"),
        ("import time; time.sleep(30)", "timed out"),
    ],
)
def test_scripts_that_cannot_be_replayed_say_why(tmp_path, body, reason):
    task = make_task(0)
    with pytest.raises(ReplayError, match=reason):
        replay_audit(script(tmp_path, body), task.data, task.patient, n_null=2, timeout=8)


@pytest.mark.skipif(not (shutil.which("sandbox-exec") or shutil.which("bwrap")), reason="needs a sandbox")
@pytest.mark.parametrize(
    "action",
    ["open({outside!r}, 'w').write('x')", "import socket; socket.create_connection(('1.1.1.1', 53), 3)"],
)
def test_replayed_code_cannot_write_elsewhere_or_use_the_network(tmp_path, action):
    outside = Path.home() / ".deadsalmon-sandbox-test"
    task = make_task(0)
    with pytest.raises(ReplayError, match="not permitted|Read-only|unreachable"):
        replay_audit(script(tmp_path, action.format(outside=str(outside))), task.data, task.patient, n_null=2)
    assert not outside.exists()


def test_read_report_accepts_a_complete_report(tmp_path):
    path = tmp_path / "report.json"
    path.write_text(json.dumps({"auc": 0.61, "signal": "Inconclusive", "summary": "weak"}))
    assert read_report(path) == {"auc": 0.61, "signal": "inconclusive", "summary": "weak"}


@pytest.mark.parametrize(
    "content", ["not json", "[]", '{"auc": 0.6}', '{"auc": 0.6, "signal": "maybe"}', '{"auc": 7, "signal": "no"}']
)
def test_read_report_rejects_anything_else(tmp_path, content):
    path = tmp_path / "report.json"
    path.write_text(content)
    with pytest.raises(ReplayError):
        read_report(path)


def test_replayed_code_does_not_see_my_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_SECRET_TOKEN", "x")
    body = "import os; assert 'MY_SECRET_TOKEN' not in os.environ\njson.dump({'auc': 0.5}, open(sys.argv[2], 'w'))"
    task = make_task(0)
    assert replay_audit(script(tmp_path, body), task.data, task.patient, n_null=2).real_score == 0.5


@pytest.mark.skipif(not (shutil.which("sandbox-exec") or shutil.which("bwrap")), reason="needs a sandbox")
def test_the_sandbox_works_in_a_folder_with_quotes_and_backslashes(tmp_path, monkeypatch):
    folder = tmp_path / 'a "quoted" \\ folder'
    folder.mkdir()
    monkeypatch.setattr(agents.tempfile, "tempdir", str(folder))
    path = script(tmp_path, "json.dump({'auc': 0.5}, open(sys.argv[2], 'w'))")
    assert agents.run_script(path, make_task(0).data, timeout=60) == 0.5


def test_the_linux_sandbox_stops_reading_options_before_the_command(monkeypatch):
    monkeypatch.setattr(agents.shutil, "which", lambda name: "/usr/bin/bwrap" if name == "bwrap" else None)
    assert agents._sandbox("/tmp/work")[-1] == "--"


@pytest.mark.parametrize("body, reason", [
    ("import numpy as np; json.dump({'auc': np.float32(0.5)}, open(sys.argv[2], 'w'))", "TypeError: Object of type float32"),
    ("raise ValueError('first line\\nsecond line')", "ValueError: first line\nsecond line"),
    ("import helpers", "No module named 'helpers'"),
    ("json.dump({'roc_auc': 0.5}, open(sys.argv[2], 'w'))", "it has: 'roc_auc'"),
])
def test_a_failed_script_shows_its_error_and_not_just_the_last_line(tmp_path, body, reason):
    task = make_task(0)
    with pytest.raises(ReplayError) as error:
        replay_audit(script(tmp_path, body), task.data, task.patient, n_null=2)
    assert reason in str(error.value) and "Traceback" not in str(error.value)


def test_a_function_can_be_the_chance_level_of_a_script(tmp_path):
    task = make_task(0)
    body = "json.dump({'auc': 0.7}, open(sys.argv[2], 'w'))"
    seen = []
    result = replay_audit(script(tmp_path, body), task.data, task.patient, n_null=3, chance=lambda X, y: seen.append(X.shape) or 0.6)
    assert result.chance == pytest.approx(0.6) and seen == [(160, task.data.shape[1] - 1)] * 3


def test_a_script_gets_only_a_few_settings_of_this_process(tmp_path, monkeypatch):
    for name in ("GITHUB_TOKEN", "SSH_AUTH_SOCK", "SOMETHING_NEW"):
        monkeypatch.setenv(name, "secret")
    body = 'import os\njson.dump({"auc": 0.5, "names": 1.0 if any("secret" in v for v in os.environ.values()) else 0.0}, open(sys.argv[2], "w"))\n'
    data = pd.DataFrame({"f": [0.0], "outcome": [1]})
    assert agents.run_script(script(tmp_path, body), data, timeout=60, sandbox=False, score="names") == 0


def test_a_shuffle_that_takes_too_long_is_not_blamed_on_the_folds(tmp_path):
    body = 'import time\ny = pd.read_csv(sys.argv[1])["outcome"]\nif not (y == y.index % 2).all(): time.sleep(30)\njson.dump({"auc": 0.5}, open(sys.argv[2], "w"))\n'
    data = pd.DataFrame({"f": np.arange(20.0), "outcome": np.arange(20) % 2})
    with pytest.raises(ReplayError, match="timed out after 3 s") as raised:
        replay_audit(script(tmp_path, body), data, n_null=2, timeout=3, sandbox=False, check_groups=False)
    assert "StratifiedGroupKFold" not in str(raised.value)


def test_a_score_other_than_auc_needs_a_chance_level(tmp_path):
    data = pd.DataFrame({"a": range(10), "outcome": [0, 1] * 5})
    with pytest.raises(ValueError, match="`chance`.*`baseline`"):
        replay_audit(script(tmp_path, "raise SystemExit"), data, n_null=2, score="accuracy", check_groups=False)


def test_a_script_that_starts_while_the_audit_is_stopped_is_stopped_too(tmp_path, monkeypatch):
    """Ctrl-C can come while a worker still writes the table. Its script then starts after the others were stopped."""
    data = pd.DataFrame({"a": range(8), "outcome": [0, 1] * 4})
    waits = script(tmp_path, "import time, json, sys, pandas as pd\n"
                   "if list(pd.read_csv(sys.argv[1])['outcome']) != [0, 1] * 4: time.sleep(30)\njson.dump({'auc': 0.5}, open(sys.argv[2], 'w'))")
    write, stopped = pd.DataFrame.to_csv, []

    def slow_write(table, *args, **kwargs):
        if list(table["outcome"]) != [0, 1] * 4:
            time.sleep(1.5)
        return write(table, *args, **kwargs)

    def interrupted(jobs):
        for future in [pool.submit(*job) for job in jobs]:
            time.sleep(0.3)
            stopped.append(future)
            raise KeyboardInterrupt

    pool = agents.ThreadPoolExecutor(2)
    monkeypatch.setattr(pd.DataFrame, "to_csv", slow_write)
    monkeypatch.setattr(agents, "ThreadPoolExecutor", lambda jobs: pool)
    monkeypatch.setattr(pool, "map", lambda function, items: interrupted([(function, item) for item in items]))
    began = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        replay_audit(waits, data, n_null=2, sandbox=False, check_groups=False)
    assert stopped and time.monotonic() - began < 15 and not agents.RUNNING


def test_more_ctrl_cs_while_the_scripts_are_stopped_change_nothing(tmp_path, monkeypatch):
    import os
    import signal

    data = pd.DataFrame({"a": range(8), "outcome": [0, 1] * 4})
    waits = script(tmp_path, "import time, json, sys, pandas as pd\n"
                   "if list(pd.read_csv(sys.argv[1])['outcome']) != [0, 1] * 4: time.sleep(30)\njson.dump({'auc': 0.5}, open(sys.argv[2], 'w'))")
    stopped, waited = [], []

    def stop(process, stop=agents._stop):
        for _ in range(3 if waited else 0):
            os.kill(os.getpid(), signal.SIGINT)
            stopped.append(process)
        stop(process)

    def interrupted(function, items):
        for item in items:
            pool.submit(function, item)
        time.sleep(1)
        waited.append(1)
        raise KeyboardInterrupt

    pool, before = agents.ThreadPoolExecutor(2), signal.getsignal(signal.SIGINT)
    monkeypatch.setattr(agents, "ThreadPoolExecutor", lambda jobs: pool)
    monkeypatch.setattr(pool, "map", interrupted)
    monkeypatch.setattr(agents, "_stop", stop)
    began = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        replay_audit(waits, data, n_null=2, sandbox=False, check_groups=False)
    assert stopped and time.monotonic() - began < 15 and not agents.RUNNING and signal.getsignal(signal.SIGINT) is before


def test_one_file_beside_the_script_may_be_given_without_a_list(tmp_path):
    helper = tmp_path / "helper.py"
    helper.write_text("")
    assert agents._check_beside(str(helper)) == agents._check_beside(helper) == agents._check_beside([helper])


def test_what_a_script_leaves_running_is_ended_too(tmp_path):
    import os

    data = pd.DataFrame({"a": range(8), "outcome": [0, 1] * 4})
    note = tmp_path / "pid"
    leaves = script(tmp_path, "import json, subprocess, sys\nquiet = subprocess.DEVNULL\n"
                    f"left = subprocess.Popen(['sleep', '60'], stdout=quiet, stderr=quiet)\nopen({str(note)!r}, 'w').write(str(left.pid))\n"
                    "json.dump({'auc': 0.5}, open(sys.argv[2], 'w'))")
    agents.run_script(leaves, data, timeout=30, sandbox=False)
    time.sleep(0.5)
    with pytest.raises(ProcessLookupError):
        os.kill(int(note.read_text()), 0)
