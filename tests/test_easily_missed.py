"""Behaviour that a review could break in a copy of the library without any test failing."""

import json
import time

import numpy as np
import pandas as pd
import pytest

from deadsalmon import audit, find_groups
from deadsalmon.agents import ReplayError, TimedOut, replay_audit
from deadsalmon.cli import main

START = "import json, os, subprocess, sys, time\nimport pandas as pd\ntable = pd.read_csv(sys.argv[1])\n"
WRITE = "\njson.dump({'auc': auc}, open(sys.argv[2], 'w'))\n"
PLACES_OF_THE_ONES = "auc = float((table['outcome'] * table.index).sum() / table.index.to_numpy().sum())"


@pytest.fixture
def files(tmp_path):
    """Write a script, and a table of 40 rows with the first 20 outcomes 0, too narrow to be searched for repeats."""
    table = pd.DataFrame({"outcome": np.repeat([0, 1], 20), "f1": np.arange(40)})
    table.to_csv(tmp_path / "data.csv", index=False)

    def make(body):
        (tmp_path / "analysis.py").write_text(START + body + WRITE)
        return tmp_path / "analysis.py", table

    return make


def replay(capsys, folder, *options):
    assert main(["replay", str(folder / "analysis.py"), str(folder / "data.csv"), "--n-null", "4", "--json", *options]) == 0
    return json.loads(capsys.readouterr().out)


def test_no_repeats_on_the_command_line_reaches_the_verdict(files, tmp_path, capsys):
    files("auc = 0.5 + 0.02 * (table['outcome'][:20].mean() - 0.5)")
    assert replay(capsys, tmp_path)["verdict"] == "cannot tell"
    assert replay(capsys, tmp_path, "--no-repeats")["verdict"] == "no inflation found"


def test_the_seed_on_the_command_line_changes_the_shuffles(files, tmp_path, capsys):
    files(PLACES_OF_THE_ONES)
    first, again, other = (replay(capsys, tmp_path, "--no-repeats", "--seed", seed)["null_scores"] for seed in ("1", "1", "2"))
    assert first == again != other


def test_a_gap_in_a_column_of_number_ids_is_refused():
    patient = np.repeat(np.arange(10.0), 4)
    patient[[3, 17]] = np.nan
    for groups in (patient, pd.Series(patient)):
        with pytest.raises(ValueError, match="groups has missing values"):
            audit(lambda X, y: 0.5, np.zeros((40, 1)), np.tile([0, 1], 20), groups=groups)


@pytest.mark.parametrize("people", [300, 750])
def test_repeats_are_found_in_tables_with_more_than_a_thousand_rows(people):
    rng = np.random.default_rng(0)
    person = rng.permutation(np.repeat(np.arange(people), 4))
    X = rng.normal(size=(people, 60))[person] + 0.5 * rng.normal(size=(len(person), 60))
    found = find_groups(X)
    assert found.checked and found.suspicious
    with pytest.warns(UserWarning, match="look like repeats"):
        audit(lambda X, y: 0.5, X, person % 2, n_null=2)


def test_a_process_started_by_the_script_dies_with_it_at_the_timeout(files, tmp_path):
    """Without the sandbox, because on Linux that would end the child anyway."""
    beats = tmp_path / "beats"
    child = f"import time\nfor _ in range(300):\n    open({str(beats)!r}, 'a').write('x')\n    time.sleep(0.1)"
    script, table = files(f"subprocess.Popen([sys.executable, '-c', {child!r}])\ntime.sleep(30)\nauc = 0.5")
    with pytest.raises(TimedOut):
        replay_audit(script, table, n_null=2, timeout=4, sandbox=False)
    counted = beats.stat().st_size
    time.sleep(1)
    assert counted and beats.stat().st_size == counted


def test_scripts_run_with_one_thread_whatever_this_computer_is_set_to(files, monkeypatch):
    names = ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "LOKY_MAX_CPU_COUNT"]
    for name in names:
        monkeypatch.setenv(name, "8")
    script, table = files(f"assert [os.environ.get(name) for name in {names}] == ['1'] * 5\nauc = 0.5")
    assert replay_audit(script, table, n_null=2).real_score == 0.5


def test_a_script_that_only_fails_on_shuffled_outcomes_gets_an_explanation_about_folds(files):
    script, table = files("if table['outcome'][:20].any():\n    raise ValueError('only one class in fold 3')\nauc = 0.5")
    with pytest.raises(ReplayError, match="only one class in fold 3.*not on shuffled ones.*StratifiedGroupKFold.*scikit-learn 1.8"):
        replay_audit(script, table, n_null=2)


def test_a_script_that_never_works_gets_no_explanation_about_folds(files):
    script, table = files("raise ValueError('no gene columns')")
    with pytest.raises(ReplayError, match="no gene columns") as problem:
        replay_audit(script, table, n_null=2)
    assert "shuffled" not in str(problem.value)
