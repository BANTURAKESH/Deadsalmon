import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from deadsalmon import agents
from deadsalmon.cli import main

NEAREST = """
import sys, json, numpy as np, pandas as pd
df = pd.read_csv(sys.argv[1]); y = df["outcome"].to_numpy()
C = np.corrcoef(df.filter(regex="^f").to_numpy()); np.fill_diagonal(C, -2)
guess = y[C.argmax(1)]
json.dump({"auc": float((guess[y == 1].mean() + 1 - guess[y == 0].mean()) / 2)}, open(sys.argv[2], "w"))
"""
COIN = """
import sys, json, hashlib
n = int(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest(), 16) % 1000
json.dump({"auc": 0.45 + n / 10_000}, open(sys.argv[2], "w"))
"""


@pytest.fixture
def files(tmp_path):
    rng = np.random.default_rng(0)
    person = np.repeat(np.arange(30), 4)
    X = rng.normal(size=(30, 400))[person] + rng.normal(size=(120, 400))
    data = pd.DataFrame(X.round(3), columns=[f"f{i}" for i in range(400)])
    data.insert(0, "outcome", person % 2)
    data.insert(0, "patient", [f"{n:03d}" for n in person])
    data.insert(0, "site", person % 3)
    data.to_csv(tmp_path / "data.csv", index=False)

    def make(body):
        (tmp_path / "analysis.py").write_text(body)
        return [str(tmp_path / "analysis.py"), str(tmp_path / "data.csv")]

    return make


def run(capsys, *arguments):
    code = main(["replay", *arguments])
    return code, capsys.readouterr()


def test_replay_reports_a_leak_as_json(files, capsys):
    code, out = run(capsys, *files(NEAREST), "--groups", "patient", "--n-null", "5", "--json")
    result = json.loads(out.out)
    assert code == 0 and result["flagged"] and result["inflation"] > 0.3 and result["groups"] == "patient"
    assert len(result["null_scores"]) == 5 and result["real_score"] > 0.9


def test_replay_explains_the_result_in_words(files, capsys):
    _, out = run(capsys, *files(NEAREST), "--groups", "patient", "--n-null", "5")
    assert "INFLATED" in out.out and "patient" in out.out


def test_a_clean_result_from_guessed_groups_is_not_called_clean(files, capsys):
    _, out = run(capsys, *files(COIN), "--infer-groups", "--n-null", "5")
    assert out.out.startswith("Cannot tell.")


def test_fail_if_inflated_sets_the_exit_code(files, capsys):
    arguments = ["--groups", "patient", "--n-null", "5", "--fail-if-inflated"]
    assert run(capsys, *files(NEAREST), *arguments)[0] == 1
    assert run(capsys, *files(COIN), *arguments)[0] == 0


def test_the_script_gets_the_same_text_as_the_file_except_hidden_columns(files, capsys):
    check = """
import sys, json
rows = [line.split(",") for line in open(sys.argv[1]).read().splitlines()]
assert rows[0][:3] == ["site", "outcome", "f0"], rows[0][:3]
assert len(rows) == 121
json.dump({"auc": 0.5 + 0.001 * int(rows[1][1])}, open(sys.argv[2], "w"))
"""
    code, out = run(capsys, *files(check), "--groups", "patient", "--hide", "patient", "--n-null", "3")
    assert code == 0, out.err
    kept = "import sys, json\nassert open(sys.argv[1]).read().splitlines()[1].startswith('0,000,')\njson.dump({'auc': .5}, open(sys.argv[2], 'w'))"
    assert run(capsys, *files(kept), "--groups", "patient", "--n-null", "3")[0] == 0


def test_strata_keep_labels_inside_a_site(files, capsys):
    count = """
import sys, json, pandas as pd
df = pd.read_csv(sys.argv[1])
assert (df.groupby("site")["outcome"].sum() == 20).all()
json.dump({"auc": 0.5}, open(sys.argv[2], "w"))
"""
    code, out = run(capsys, *files(count), "--groups", "patient", "--strata", "site", "--n-null", "3")
    assert code == 0, out.err


@pytest.mark.parametrize("arguments, reason", [
    (["--groups", "nobody"], "nobody"), (["--outcome", "nothing"], "nothing"), (["--strata", "nowhere"], "nowhere"),
    (["--order", "never"], "never"),
])
def test_missing_columns_are_named(files, capsys, arguments, reason):
    code, out = run(capsys, *files(COIN), *arguments)
    assert code == 2 and reason in out.err


def test_a_script_that_fails_gives_the_reason_and_exit_code_2(files, capsys):
    code, out = run(capsys, *files("raise SystemExit('no gene columns')"), "--groups", "patient")
    assert code == 2 and "no gene columns" in out.err


def test_without_a_sandbox_nothing_runs_unless_asked(files, capsys, monkeypatch):
    monkeypatch.setattr(agents.shutil, "which", lambda name: None)
    code, out = run(capsys, *files(COIN), "--groups", "patient", "--n-null", "3")
    assert code == 2 and "bubblewrap" in out.err and "--no-sandbox" in out.err
    assert run(capsys, *files(COIN), "--groups", "patient", "--n-null", "3", "--no-sandbox")[0] == 0


def test_the_linux_sandbox_blocks_the_network_and_writes(monkeypatch):
    monkeypatch.setattr(agents.shutil, "which", lambda name: "/usr/bin/bwrap" if name == "bwrap" else None)
    command = agents._sandbox("/tmp/work")
    joined = " ".join(command)
    assert command[0] == "bwrap" and "--unshare-net" in command and "--die-with-parent" in command
    assert joined.index("--ro-bind / /") < joined.index("--bind /tmp/work /tmp/work")


def test_the_command_is_available_as_a_module():
    done = subprocess.run([sys.executable, "-m", "deadsalmon", "--help"], capture_output=True, text=True, env={"PYTHONPATH": "src"})
    assert done.returncode == 0 and "replay" in done.stdout


def test_the_warning_about_repeats_names_the_command_line_option(files, capsys):
    code, out = run(capsys, *files(NEAREST), "--n-null", "3")
    assert code == 0 and "--infer-groups" in out.err and 'groups="inferred"' not in out.err


ONE_EPISODE = """
import sys, json, pandas as pd
df = pd.read_csv(sys.argv[1]).sort_values(["pump", "minute"])
assert (df.groupby("pump")["outcome"].apply(lambda y: (y.diff().fillna(0) != 0).sum()) <= 2).all()
assert not df.filter(regex="^(hour|time)$").shape[1]
json.dump({"auc": 0.5}, open(sys.argv[2], "w"))
"""


@pytest.fixture
def series(tmp_path):
    """Two pumps with 60 hourly rows each, in mixed order. Each has one episode, which rotating keeps in one piece."""
    hour = np.tile(np.arange(60), 2)
    data = pd.DataFrame({"pump": np.repeat(["a", "b"], 60), "hour": hour, "minute": hour * 60, "outcome": (hour >= 30).astype(int)})
    data["time"] = (pd.Timestamp("2026-01-30") + pd.to_timedelta(hour, "h")).strftime("%Y-%m-%dT%H:%M")
    data = data.sample(frac=1, random_state=0)

    def make(**columns):
        (tmp_path / "analysis.py").write_text(ONE_EPISODE)
        data.assign(**columns).to_csv(tmp_path / "data.csv", index=False)
        return [str(tmp_path / "analysis.py"), str(tmp_path / "data.csv"), "--groups", "pump", "--n-null", "4"]

    return make


@pytest.mark.parametrize("column", ["hour", "time"])
def test_order_follows_numbers_and_iso_times(series, capsys, column):
    code, out = run(capsys, *series(), "--order", column, "--hide", "hour", "--hide", "time", "--json")
    assert code == 0, out.err
    assert json.loads(out.out)["order"] == column


def test_order_is_named_in_words(series, capsys):
    _, out = run(capsys, *series(), "--order", "hour", "--hide", "hour", "--hide", "time")
    assert "rotated along `hour` within each `pump`" in out.out


@pytest.mark.parametrize("values, reason", [("", "empty"), (["7", ""] * 60, "empty"), (["7", "late"] * 60, "numbers and text")])
def test_an_order_column_that_cannot_be_sorted_is_refused(series, capsys, values, reason):
    code, out = run(capsys, *series(hour=values), "--order", "hour")
    assert code == 2 and "`hour`" in out.err and reason in out.err


def test_order_does_not_mix_with_strata_or_guessed_groups(files, capsys):
    with pytest.raises(SystemExit) as stopped:
        run(capsys, *files(COIN), "--order", "f0", "--strata", "site")
    assert stopped.value.code == 2 and "--strata" in capsys.readouterr().err
    code, out = run(capsys, *files(COIN), "--order", "f0", "--infer-groups")
    assert code == 2 and "--infer-groups" in out.err


@pytest.mark.skipif(shutil.which("sandbox-exec") is None, reason="macOS only")
def test_inside_another_sandbox_it_says_what_to_do(files):
    script, data = files(COIN)
    outer = ["sandbox-exec", "-p", "(version 1)(allow default)"]
    command = [*outer, sys.executable, "-m", "deadsalmon", "replay", script, data, "--groups", "patient", "--n-null", "2"]
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).parents[1] / "src")}
    refused = subprocess.run(command, capture_output=True, text=True, env=env)
    assert refused.returncode == 2 and "already inside one" in refused.stderr and "--no-sandbox" in refused.stderr
    assert subprocess.run([*command, "--no-sandbox"], capture_output=True, text=True, env=env).returncode == 0


def test_a_mistyped_script_is_an_error_and_not_an_inflated_result(files, capsys):
    _, data = files(COIN)
    code, out = run(capsys, "no_such_script.py", data, "--groups", "patient", "--fail-if-inflated")
    assert code == 2 and "no_such_script.py" in out.err


def test_the_outcome_cannot_be_hidden_from_the_script(files, capsys):
    code, out = run(capsys, *files(COIN), "--hide", "outcome")
    assert code == 2 and "--hide" in out.err and "outcome" in out.err


def test_a_missing_outcome_column_says_how_to_name_it(files, capsys):
    script, data = files(COIN)
    pd.read_csv(data).rename(columns={"outcome": "label"}).to_csv(data, index=False)
    code, out = run(capsys, script, data)
    assert code == 2 and "--outcome" in out.err


def test_a_hidden_column_that_does_not_exist_is_named(files, capsys):
    code, out = run(capsys, *files(COIN), "--hide", "nobody")
    assert code == 2 and "nobody" in out.err


@pytest.mark.parametrize("option", ["--groups", "--strata"])
def test_empty_cells_in_ids_and_sites_are_refused(files, capsys, option):
    script, data = files(COIN)
    table = pd.read_csv(data, dtype=str)
    table.loc[3, "patient"] = ""
    table.to_csv(data, index=False)
    code, out = run(capsys, script, data, option, "patient")
    assert code == 2 and "`patient`" in out.err and "empty" in out.err


@pytest.mark.parametrize("value", ["-0.1", "nan"])
def test_an_impossible_margin_is_refused(files, capsys, value):
    code, out = run(capsys, *files(NEAREST), "--groups", "patient", "--min-inflation", value)
    assert code == 2 and "--min-inflation" in out.err


def test_the_version_is_shown(capsys):
    with pytest.raises(SystemExit) as stopped:
        main(["--version"])
    assert stopped.value.code == 0 and "deadsalmon 0." in capsys.readouterr().out


def test_a_script_that_fails_after_writing_its_result_is_not_scored(files, capsys):
    late = "import sys, json\njson.dump({'auc': .5}, open(sys.argv[2], 'w'))\nraise SystemExit('failed late')"
    code, out = run(capsys, *files(late), "--groups", "patient", "--n-null", "2")
    assert code == 2 and "failed late" in out.err


def rewrite(data, change):
    text = Path(data).read_text()
    Path(data).write_text(change(text))


def test_row_names_without_a_column_name_are_refused(files, capsys):
    script, data = files(COIN)
    rewrite(data, lambda text: "\n".join(line if i == 0 else f"row{i},{line}" for i, line in enumerate(text.splitlines())))
    code, out = run(capsys, script, data)
    assert code == 2 and "more values per row than column names" in out.err


@pytest.mark.parametrize("day", ["7/1/2023", "01.02.2023"])
def test_dates_that_do_not_sort_as_text_are_refused(series, capsys, day):
    code, out = run(capsys, *series(hour=day), "--order", "hour")
    assert code == 2 and "`hour`" in out.err and "2024-01-31" in out.err


@pytest.mark.parametrize("gap", ["NA", "nan", "NaN", " "])
def test_the_usual_words_for_a_missing_id_are_refused(files, capsys, gap):
    script, data = files(COIN)
    table = pd.read_csv(data, dtype=str)
    table.loc[3, "patient"] = gap
    table.to_csv(data, index=False)
    code, out = run(capsys, script, data, "--groups", "patient")
    assert code == 2 and "`patient` has empty or NA cells" in out.err


@pytest.mark.parametrize("option", ["--outcome", "--hide", "--groups", "--strata", "--order"])
def test_an_empty_column_name_is_an_error(files, capsys, option):
    code, out = run(capsys, *files(COIN), option, "")
    assert code == 2 and "no column ''" in out.err


def test_a_wrong_column_name_shows_the_columns_there_are(files, capsys):
    code, out = run(capsys, *files(COIN), "--groups", "Patient")
    assert code == 2 and "It has: 'site', 'patient', 'outcome'" in out.err


def test_errors_name_the_option_and_not_the_python_argument(files, capsys):
    code, out = run(capsys, *files(COIN), "--jobs", "0")
    assert code == 2 and "--jobs" in out.err
    code, out = run(capsys, *files(COIN), "--groups", "site")
    assert code == 2 and "--infer-groups" in out.err and 'groups="inferred"' not in out.err


@pytest.mark.parametrize("gap", ["", "NA"])
@pytest.mark.parametrize("who", [["--groups", "patient"], ["--no-repeats"]])
def test_a_missing_outcome_is_counted_and_named(files, capsys, gap, who):
    script, data = files(COIN)
    table = pd.read_csv(data, dtype=str)
    table.loc[3, "outcome"] = gap
    table.to_csv(data, index=False)
    code, out = run(capsys, script, data, *who)
    assert code == 2 and "`outcome` has empty or NA cells in 1 row. Drop those rows first" in out.err


def test_a_clear_excess_along_time_is_not_called_a_leak_on_its_own(series, capsys):
    code, out = run(capsys, *series(), "--order", "hour", "--hide", "hour", "--hide", "time", "--fail-if-inflated")
    if "INFLATED" in out.out:
        pytest.fail(out.out)
    assert code == 0


def test_strata_are_named_as_an_option_for_outcomes_that_change(files, capsys):
    script, data = files(COIN)
    table = pd.read_csv(data, dtype=str).assign(outcome=np.arange(120) % 2)
    table.to_csv(data, index=False)
    code, out = run(capsys, script, data, "--groups", "patient")
    assert code == 2 and "--strata, with --no-repeats" in out.err
