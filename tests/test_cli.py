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
    assert code == 0 and result["above_chance"] and result["inflation"] > 0.3 and result["groups"] == "patient"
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


R2_SCRIPT = """
import json, sys
import numpy as np, pandas as pd
d = pd.read_csv(sys.argv[1]); y = d.pop("outcome").to_numpy(); x = d.to_numpy()
best = max(np.corrcoef(column, y)[0, 1] ** 2 for column in x.T)
json.dump({"r2": %s}, open(sys.argv[2], "w"))
"""


def numbers(tmp_path):
    rng = np.random.default_rng(0)
    table = pd.DataFrame(rng.normal(size=(60, 30))).rename(columns="f{}".format).assign(outcome=rng.normal(size=60))
    table.to_csv(tmp_path / "numbers.csv", index=False)
    (tmp_path / "best.py").write_text(R2_SCRIPT % "best")
    (tmp_path / "sound.py").write_text(R2_SCRIPT % "-0.02 - best / 100")
    return [str(tmp_path / name) for name in ("best.py", "numbers.csv", "sound.py")]


def test_another_score_is_compared_with_a_second_script(tmp_path, capsys):
    script, data, sound = numbers(tmp_path)
    assert main(["replay", script, data, "--score", "r2", "--baseline", sound, "--no-repeats", "--n-null", "5", "--json"]) == 0
    found = json.loads(capsys.readouterr().out)
    assert found["verdict"] == "inflated" and found["score"] == "r2" and -0.03 < found["chance"] < -0.02
    assert len(found["script_sha256"]) == len(found["data_sha256"]) == 64 and found["design"]["n_null"] == 5


def test_another_score_is_compared_with_a_number_and_named_in_words(tmp_path, capsys):
    script, data, _ = numbers(tmp_path)
    assert main(["replay", script, data, "--score", "r2", "--chance", "0", "--no-repeats", "--n-null", "5"]) == 0
    assert capsys.readouterr().out.startswith("INFLATED. r2 ")


def test_another_score_without_a_chance_level_is_refused(tmp_path, capsys):
    script, data, _ = numbers(tmp_path)
    assert main(["replay", script, data, "--score", "r2", "--no-repeats"]) == 2
    assert "--baseline" in capsys.readouterr().err


def test_a_misspelt_column_gets_a_suggestion_and_a_fixed_path_gets_advice(tmp_path, capsys):
    script, data, _ = numbers(tmp_path)
    assert main(["replay", script, data, "--groups", "outcom"]) == 2
    assert "Did you mean 'outcome'?" in capsys.readouterr().err
    Path(script).write_text("open('my_table.csv')")
    assert main(["replay", script, data, "--no-repeats"]) == 2
    assert "sys.argv[1]" in capsys.readouterr().err


def test_guessing_repeats_and_ruling_them_out_cannot_be_combined(tmp_path, capsys):
    script, data, _ = numbers(tmp_path)
    assert main(["replay", script, data, "--infer-groups", "--no-repeats"]) == 2
    assert "Use one of them" in capsys.readouterr().err


def test_groups_can_be_said_to_be_complete(tmp_path, monkeypatch):
    script, data, _ = numbers(tmp_path)
    seen = {}
    monkeypatch.setattr("deadsalmon.cli.replay_audit", lambda *_, **options: seen.update(options) or 1 / 0)
    with pytest.raises(ZeroDivisionError):
        main(["replay", script, data, "--groups", "f1", "--no-repeats"])
    assert seen["check_groups"] is False


def test_the_defaults_are_the_documented_ones():
    from deadsalmon.cli import _parser

    given = vars(_parser().parse_args(["replay", "a.py", "b.csv"]))
    assert given == {
        "command": "replay", "script": "a.py", "data": "b.csv", "outcome": "outcome", "groups": None, "infer_groups": False, "no_repeats": False,
        "strata": None, "order": None, "hide": [], "score": "auc", "lower_is_better": False, "chance": None, "baseline": None, "n_null": 20, "alpha": 0.05,
        "min_inflation": None, "timeout": 180, "jobs": 4, "seed": 0, "checkpoint": None, "json": False, "fail_if_inflated": False, "strict": False, "no_sandbox": False, "beside": []}


ERROR = """
import sys, json, hashlib
n = int(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest(), 16) % 1000
json.dump({"rmse": LEVEL + n / 10_000}, open(sys.argv[2], "w"))
"""


def test_an_error_where_lower_is_better_is_audited_as_it_is(files, tmp_path, capsys):
    arguments = [*files(ERROR.replace("LEVEL", "3")), "--groups", "patient", "--n-null", "5", "--score", "rmse", "--lower-is-better"]
    (tmp_path / "trusted.py").write_text(ERROR.replace("LEVEL", "5"))
    code, out = run(capsys, *arguments, "--baseline", str(tmp_path / "trusted.py"))
    assert code == 0 and out.out.startswith("INFLATED. Negative rmse -3.0")
    _, out = run(capsys, *arguments, "--chance", "5", "--json")
    result = json.loads(out.out)
    assert result["chance"] == -5 and result["real_score"] < -3 and result["inflation"] > 1.8 and result["lower_is_better"]


def test_an_auc_is_never_better_when_lower(files, capsys):
    code, out = run(capsys, *files(COIN), "--groups", "patient", "--lower-is-better")
    assert code == 2 and "--score" in out.err


def test_a_script_can_bring_the_files_it_imports(files, tmp_path, capsys):
    arguments = [*files("import helper\n" + COIN), "--groups", "patient", "--n-null", "5"]
    (tmp_path / "helper.py").write_text("")
    code, out = run(capsys, *arguments)
    assert code == 2 and "No module named 'helper'" in out.err and "--with" in out.err
    code, out = run(capsys, *arguments, "--with", str(tmp_path / "helper.py"), "--json")
    assert code == 0 and list(json.loads(out.out)["with_sha256"]) == ["helper.py"]


@pytest.mark.parametrize("name", ["missing.py", "input.csv", "."])
def test_a_file_that_cannot_be_brought_is_refused(files, tmp_path, capsys, name):
    (tmp_path / "input.csv").write_text("")
    code, out = run(capsys, *files(COIN), "--groups", "patient", "--with", str(tmp_path / name))
    assert code == 2 and "cannot lie beside the script" in out.err


@pytest.mark.parametrize("when, name", [("first", "SIGINT"), ("on shuffled outcomes", "SIGINT"), ("first", "SIGTERM")])
def test_stopping_the_command_stops_the_script(files, when, name):
    import signal
    import time

    # The outcomes as given follow the row number, so a script can tell shuffled ones apart.
    waits = "if True" if when == "first" else "if not (y == y.index // 4 % 2).all()"
    script, data = files(COIN + f"\nimport pandas as pd, time\ny = pd.read_csv(sys.argv[1])['outcome']\n{waits}: time.sleep(60)\n")
    command = [sys.executable, "-m", "deadsalmon", "replay", script, data, "--groups", "patient", "--no-sandbox"]
    environment = {**os.environ, "PYTHONPATH": str(Path(agents.__file__).parents[1])}
    process = subprocess.Popen(command, env=environment, stderr=subprocess.PIPE, text=True, start_new_session=True,
                               preexec_fn=lambda: signal.signal(signal.SIGINT, signal.default_int_handler))  # a background job ignores Ctrl-C
    deadline, children = time.monotonic() + 40, []
    while time.monotonic() < deadline and len(children) < (1 if when == "first" else 4):
        time.sleep(0.3)
        children = subprocess.run(["pgrep", "-P", str(process.pid)], capture_output=True, text=True).stdout.split()
    time.sleep(0.5)
    process.send_signal(getattr(signal, name))
    _, errors = process.communicate(timeout=20)
    assert process.returncode == 130 and errors.strip().splitlines()[-1] == "deadsalmon: stopped"
    assert children and not any(subprocess.run(["ps", "-p", child], capture_output=True).returncode == 0 for child in children)


def test_two_files_of_the_same_name_cannot_both_lie_beside_the_script(files, tmp_path, capsys):
    arguments = [*files(COIN), "--groups", "patient", "--n-null", "2"]
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "helper.py").write_text("")
    (tmp_path / "Input.csv").write_text("")
    code, out = run(capsys, *arguments, "--with", str(tmp_path / "a/helper.py"), "--with", str(tmp_path / "b/helper.py"))
    assert code == 2 and "same name" in out.err
    assert run(capsys, *arguments, "--with", str(tmp_path / "Input.csv"))[0] == 2  # on a Mac that is the same file as input.csv
    assert run(capsys, *arguments, "--with", str(tmp_path / "a/helper.py"), "--with", str(tmp_path / "a/helper.py"))[0] == 0


def test_a_link_beside_the_script_keeps_its_own_name(files, tmp_path, capsys):
    (tmp_path / "helper_v2.py").write_text("")
    (tmp_path / "helper.py").symlink_to(tmp_path / "helper_v2.py")
    assert run(capsys, *files("import helper\n" + COIN), "--groups", "patient", "--n-null", "2", "--with", str(tmp_path / "helper.py"))[0] == 0


def test_a_missing_file_names_the_option_that_brings_it(files, capsys):
    code, out = run(capsys, *files("open('weights.txt')"), "--groups", "patient")
    assert code == 2 and "sys.argv[1]" in out.err and "name that file in --with" in out.err


def test_an_error_in_the_baseline_is_not_blamed_on_the_script(files, tmp_path, capsys):
    (tmp_path / "bad.py").write_text("import nothere")
    code, out = run(capsys, *files(COIN), "--groups", "patient", "--baseline", str(tmp_path / "bad.py"))
    assert code == 2 and out.err.startswith("deadsalmon: the baseline: script failed")


def test_an_error_score_that_is_worse_than_the_baseline_gets_the_right_option(files, tmp_path, capsys):
    arguments = [*files(ERROR.replace("LEVEL", "5")), "--groups", "patient", "--n-null", "5", "--score", "rmse", "--baseline", str(tmp_path / "trusted.py")]
    (tmp_path / "trusted.py").write_text(ERROR.replace("LEVEL", "3"))
    _, out = run(capsys, *arguments)
    assert out.out.startswith("INFLATED") and "If rmse is an error, add --lower-is-better" in out.out
    (tmp_path / "trusted.py").write_text(ERROR.replace("LEVEL", "8"))
    _, out = run(capsys, *arguments)
    assert "add --lower-is-better" in out.err and "negative numbers" not in out.err
    assert "--lower-is-better" not in run(capsys, *files(NEAREST), "--groups", "patient", "--n-null", "5")[1].out


@pytest.mark.parametrize("option, value", [("--n-null", "1"), ("--seed", "-1"), ("--timeout", "nan"), ("--timeout", "0"), ("--min-inflation", "inf")])
def test_a_wrong_number_is_named_as_its_option(files, capsys, option, value):
    code, out = run(capsys, *files(COIN), "--groups", "patient", option, value)
    assert code == 2 and out.err.startswith(f"deadsalmon: {option} must be")


def test_json_names_every_setting(files, tmp_path, capsys):
    arguments = files(COIN)
    (tmp_path / "trusted.py").write_text(COIN)
    _, out = run(capsys, *arguments, "--no-repeats", "--n-null", "2", "--hide", "site", "--baseline", str(tmp_path / "trusted.py"), "--json")
    found = json.loads(out.out)
    assert found["sandbox"] and found["jobs"] == 4 and found["hide"] == ["site"] and found["outcome"] == "outcome" and found["no_repeats"] and found["timeout"] == 180
    assert found["baseline_sha256"] == found["script_sha256"]


def test_advice_that_was_already_followed_is_not_repeated(files, tmp_path, capsys):
    arguments = [*files(ERROR.replace("LEVEL", "5")), "--groups", "patient", "--n-null", "5", "--score", "rmse", "--lower-is-better"]
    (tmp_path / "trusted.py").write_text(ERROR.replace("LEVEL", "3"))
    _, out = run(capsys, *arguments, "--baseline", str(tmp_path / "trusted.py"))
    assert "overfits more" in out.err and "--lower-is-better" not in out.err


def test_one_file_in_two_spellings_is_one_file(files, tmp_path, capsys):
    (tmp_path / "a").mkdir()
    (tmp_path / "a/helper.py").write_text("")
    spellings = ["--with", str(tmp_path / "a/helper.py"), "--with", str(tmp_path / "a/../a/helper.py")]
    assert run(capsys, *files(COIN), "--groups", "patient", "--n-null", "2", *spellings)[0] == 0


def test_an_endless_timeout_is_refused(files, capsys):
    code, out = run(capsys, *files(COIN), "--groups", "patient", "--timeout", "2.2e6")
    assert code == 2 and "--timeout must be" in out.err


def test_a_file_is_found_through_a_link_to_a_folder(files, tmp_path, capsys):
    """`link/..` is the folder above the one that the link points to, not the one that holds the link."""
    (tmp_path / "real/sub").mkdir(parents=True)
    (tmp_path / "here").mkdir()
    (tmp_path / "here/link").symlink_to(tmp_path / "real/sub")
    (tmp_path / "real/helper.py").write_text("LEVEL = 0.5")
    (tmp_path / "here/helper.py").write_text("raise SystemExit('the wrong file')")
    script = "import json, sys, helper\njson.dump({'auc': helper.LEVEL}, open(sys.argv[2], 'w'))"
    assert run(capsys, *files(script), "--groups", "patient", "--n-null", "2", "--with", str(tmp_path / "here/link/../helper.py"))[0] == 0


def test_the_margin_for_an_error_does_not_depend_on_its_unit(files, tmp_path, capsys):
    """0.05 is a margin for scores between 0 and 1. An error of 0.007 instead of 0.011 is a leak too."""
    (tmp_path / "trusted.py").write_text(ERROR.replace("LEVEL", "0.011").replace("10_000", "10_000_000"))
    arguments = [*files(ERROR.replace("LEVEL", "0.007").replace("10_000", "10_000_000")), "--groups", "patient", "--n-null", "5", "--score", "rmse", "--lower-is-better",
                 "--baseline", str(tmp_path / "trusted.py")]
    assert run(capsys, *arguments)[1].out.startswith("INFLATED")
    assert run(capsys, *arguments, "--min-inflation", "0.05")[1].out.startswith("Slightly above chance")


def test_opposite_signs_get_one_advice_only(files, tmp_path, capsys):
    (tmp_path / "trusted.py").write_text(ERROR.replace("LEVEL", "-3"))
    out = run(capsys, *files(ERROR.replace("LEVEL", "3")), "--groups", "patient", "--n-null", "5", "--score", "rmse", "--baseline", str(tmp_path / "trusted.py"))[1].out
    assert "return them as negative numbers in both" in out and "add --lower-is-better" not in out


@pytest.mark.parametrize("name", ["SIGINT", "SIGTERM", "SIGHUP"])
@pytest.mark.parametrize("times", [1, 3])
def test_signals_of_every_kind_and_number_stop_the_scripts(files, tmp_path, name, times):
    import os
    import signal
    import subprocess
    import sys
    import time

    import deadsalmon

    note = tmp_path / "started"
    waits = f"import time\nopen({str(note)!r}, 'w').close()\ntime.sleep(61.5)"
    command = subprocess.Popen([sys.executable, "-m", "deadsalmon", "replay", *files(waits), "--groups", "patient", "--no-sandbox"], stderr=subprocess.PIPE,
                               env={**os.environ, "PYTHONPATH": os.path.dirname(os.path.dirname(deadsalmon.__file__))})
    while not note.exists():
        assert command.poll() is None, command.stderr.read()
        time.sleep(0.05)
    for _ in range(times):
        command.send_signal(getattr(signal, name))
    assert b"stopped" in command.communicate(timeout=20)[1]
    assert command.returncode == 130 or times > 1  # a later one can still end this process itself, after the scripts
    assert subprocess.run(["pgrep", "-f", str(note)], capture_output=True).stdout == b""
