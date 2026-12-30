"""The documentation does what it says: its examples run and print what is shown, its links work, and versions agree."""

import dataclasses
import inspect
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import scipy.sparse

import deadsalmon
from deadsalmon.agents import replay_audit
from deadsalmon.testing import assert_not_inflated

ROOT = Path(__file__).parents[1]
README, GUIDE, TUTORIAL, API = (ROOT / name for name in ("README.md", "docs/GUIDE.md", "docs/TUTORIAL.md", "docs/API.md"))
PAGES = [ROOT / "README.md", ROOT / "CONTRIBUTING.md", ROOT / "CHANGELOG.md", ROOT / "SECURITY.md", ROOT / "CODE_OF_CONDUCT.md", *sorted((ROOT / "docs").glob("*.md"))]
# numpy gives these warnings on some Macs. The numbers are the same as without them.
pytestmark = pytest.mark.filterwarnings("ignore:.*encountered in matmul:RuntimeWarning")
OURS = "https://github.com/BANTURAKESH/deadsalmon/blob/main/"  # the README is also shown on PyPI, where short links break


def blocks(page, kind="python"):
    return re.findall(rf"```{kind}\n(.*?)```", page.read_text(), flags=re.S)


def guide(part, kind="python"):
    """The one block of the guide that contains `part`."""
    found, = (block for block in blocks(GUIDE, kind) if part in block)
    return found


SCRIPT, BASELINE = guide("cross_validate("), guide('groups=table["patient_id"]')
TABLE, CELLS, POOL, FORMATS = guide("data.csv"), guide("TruncatedSVD"), guide("ProcessPoolExecutor"), guide("SDMolSupplier")
OWN_TABLE, = (block for block in blocks(README) if "patients.csv" in block)
APART = SCRIPT, BASELINE, TABLE, CELLS, POOL, FORMATS, OWN_TABLE  # these are files of their own, and have tests of their own


def words(text):
    """The text without its line breaks, which the pages add to long lines, and without the version."""
    return re.sub(r"deadsalmon \d+\.\d+\.\d+", "deadsalmon", " ".join(text.split()))


@pytest.mark.parametrize("page", [README, GUIDE, TUTORIAL], ids=lambda page: page.name)
def test_the_examples_print_what_the_page_shows(page, capsys):
    names = {"__name__": "page"}
    for code, shown in re.findall(r"```python\n(.*?)```(?:\n\n```text\n(.*?)```)?", page.read_text(), flags=re.S):
        if code in APART:
            continue
        exec(code, names)
        shown = shown or "\n".join(re.findall(r"^print\(.*\)  # (.*)$", code, flags=re.M))
        assert words(capsys.readouterr().out) == words(shown), code


DEMO = json.loads((ROOT / "docs/demo.ipynb").read_text())
CELLS_OF_DEMO = [cell for cell in DEMO["cells"] if cell["cell_type"] == "code"]


def test_no_number_was_left_to_be_filled_in():
    for page in PAGES:
        assert not re.findall(r"@[A-Z_]{2,}@", page.read_text()), page.name


def test_the_demo_prints_what_it_shows(capsys):
    pytest.importorskip("matplotlib").use("Agg")
    install, *cells = CELLS_OF_DEMO
    assert "".join(install["source"]) == "%pip install -q git+https://github.com/BANTURAKESH/deadsalmon scikit-learn pandas matplotlib"
    names = {"__name__": "demo"}
    for cell in cells:
        exec("".join(cell["source"]), names)
        shown = "".join(line for output in cell["outputs"] for line in output.get("text", []))
        assert words(capsys.readouterr().out) == words(shown)


SPLITS_PEOPLE = 'cross_val_score(model, X, y, cv=StratifiedKFold(5, shuffle=True), scoring="roc_auc").mean()'
KEEPS_PEOPLE = 'trusted_cv(model, scoring="roc_auc", groups=people)(X, y)'


@pytest.mark.parametrize("rows, named, analysis, said", [
    (4, True, SPLITS_PEOPLE, "inflated"), (1, True, SPLITS_PEOPLE, "no inflation found"), (1, False, SPLITS_PEOPLE, "no inflation found"),
    (4, True, KEEPS_PEOPLE, "no inflation found")])
def test_the_demo_takes_a_table_of_your_own(rows, named, analysis, said, tmp_path, capsys, monkeypatch):
    pytest.importorskip("matplotlib").use("Agg")
    person = np.repeat(np.arange(60), rows)
    rng = np.random.default_rng(0)
    table = pd.DataFrame(rng.normal(size=(60, 30))[person] + rng.normal(size=(60 * rows, 30)) / 10)
    table = table.assign(patient_id=[f"p{i}" for i in person], disease=np.where(person % 2, "yes", "no"), note="text").sample(frac=1, random_state=0)
    table = table.mask(rng.random(table.shape) < 0.01).assign(patient_id=table["patient_id"], disease=table["disease"])
    (table if named else table.drop(columns="patient_id")).to_csv(tmp_path / "my_table.csv", index=False)
    monkeypatch.chdir(tmp_path)
    names = {"__name__": "demo"}
    exec("".join(CELLS_OF_DEMO[1]["source"]), names)
    own = "".join(CELLS_OF_DEMO[-1]["source"])
    assert own.count('file = ""') == own.count('individual = "patient_id"') == own.count(SPLITS_PEOPLE) == 1
    assert f"`return {KEEPS_PEOPLE}`" in "".join("".join(cell["source"]) for cell in DEMO["cells"])  # the repair that the page names
    own = own.replace(SPLITS_PEOPLE, analysis).replace('individual = "patient_id"', f'individual = "{"patient_id" if named else ""}"')
    capsys.readouterr()
    exec(own.replace('file = ""', 'file = "my_table.csv"'), names)
    shown = capsys.readouterr().out
    assert shown.startswith(said)
    assert "It used 30 columns to predict: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 ..." in shown


def test_the_demo_keeps_no_trace_of_the_computer_that_ran_it():
    assert set(DEMO["metadata"]) == {"kernelspec", "language_info"}
    assert not any(cell["metadata"] for cell in DEMO["cells"])


def test_the_picture_at_the_top_shows_the_two_audits_of_the_page():
    page = README.read_text()
    alt = re.search(r"!\[(Two pipelines.*?)\]", page)[1]
    means = re.findall(r"^(?:leaky|repaired): .*on shuffled outcomes (0\.\d\d) ->", page, flags=re.M)
    assert len(means) == 2
    assert re.findall(r"mean AUC of (0\.\d\d)", alt) == means
    picture = (ROOT / "docs/quickstart.svg").read_text()
    assert re.findall(r">(?:inflated|no inflation found), mean (0\.\d\d)<", picture) == means
    groups = re.findall(r'<g id="(dots-[^"]+)"[^>]*>(.*?)</g>', picture, flags=re.S)
    assert [(name, body.count("<circle ")) for name, body in groups] == [("dots-inflated", 20), ("dots-no-inflation-found", 20)]


RECIPES = re.split(r"^## ", GUIDE.read_text(), flags=re.M)


@pytest.mark.parametrize("recipe", [each for each in RECIPES[1:] if "```python" in each], ids=lambda each: each.splitlines()[0])
def test_each_recipe_of_the_guide_needs_only_the_first_block(recipe):
    names = {"__name__": "page"}
    for code in re.findall(r"```python\n(.*?)```", RECIPES[0] + recipe, flags=re.S):
        if code not in APART:
            exec(code, names)


@pytest.mark.parametrize("page", [README, GUIDE, TUTORIAL], ids=lambda page: page.name)
def test_every_shown_output_stands_right_below_the_code_that_prints_it(page):
    for before in page.read_text().split("```text\n")[:-1]:
        assert before.endswith(("```\n\n", "so your numbers will differ a little:\n\n"))


@pytest.mark.parametrize("groups, said", [("groups=donor)(X, y)", "no inflation found"), ("groups=None)(X, y)", "inflated")])
def test_the_single_cell_example_runs_and_catches_split_donors(groups, said, tmp_path, capsys, monkeypatch):
    rng = np.random.default_rng(0)
    donor = np.repeat(np.arange(20), rng.integers(10, 50, 20))
    counts = scipy.sparse.csr_matrix(rng.poisson(rng.gamma(1, 1, size=(20, 200))[donor]).astype(float))
    about = pd.DataFrame({"donor": donor, "disease": np.where(donor % 2, "sick", "healthy")}, index=[f"cell{i}" for i in range(len(donor))])
    try:
        import anndata
    except ImportError:  # it is not installed on GitHub, where a stand-in has the two parts that the example uses
        made_up = SimpleNamespace(X=counts, obs=about)
        monkeypatch.setitem(sys.modules, "anndata", SimpleNamespace(read_h5ad=lambda path: made_up))
    else:
        anndata.AnnData(counts, obs=about).write_h5ad(tmp_path / "my_cells.h5ad")
    monkeypatch.chdir(tmp_path)
    assert "groups=donor)(X, y)" in CELLS
    exec(CELLS.replace("groups=donor)(X, y)", groups), {})
    assert capsys.readouterr().out.startswith(said)


PERSON = np.repeat(np.arange(20), 2)
MEASURED = np.random.default_rng(0).normal(size=(40, 5))
ABOUT = pd.DataFrame({"disease": PERSON % 2, "patient": PERSON, "donor": PERSON, "label": PERSON % 2}, index=[f"row{i}" for i in range(40)])


def write_csv(folder, monkeypatch):
    ABOUT[["disease", "patient"]].assign(age=MEASURED[:, 0], weight=MEASURED[:, 1]).to_csv(folder / "patients.csv", index=False)


def write_cells(folder, monkeypatch):
    pytest.importorskip("anndata").AnnData(MEASURED, obs=ABOUT).write_h5ad(folder / "cells.h5ad")


def write_molecules(folder, monkeypatch):
    chem = pytest.importorskip("rdkit.Chem")
    with chem.SDWriter(str(folder / "molecules.sdf")) as file:
        for person in PERSON:
            molecule = chem.MolFromSmiles("C" * (person + 1))
            molecule.SetProp("active", str(person % 2))
            file.write(molecule)


def write_tensors(folder, monkeypatch):
    torch = pytest.importorskip("torch")
    torch.save({"scan": torch.zeros(40, 1, 8, 8), "disease": torch.tensor(PERSON % 2), "patient": torch.tensor(PERSON)}, folder / "scans.pt")


def write_dataset(folder, monkeypatch):
    """`datasets` is large, so a table stands in for it here: it also gives a column by its name."""
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_from_disk=lambda path: ABOUT))


def write_nothing(folder, monkeypatch):
    pass


PARTS = re.split(r"\n(?=# )", FORMATS)


@pytest.mark.parametrize("part, write, rows_in", [
    (PARTS[0], write_csv, len), (PARTS[1], write_cells, lambda X: X.n_obs), (PARTS[2], write_molecules, len), (PARTS[3], write_tensors, len),
    (PARTS[4], write_dataset, len), (PARTS[5], write_nothing, len)], ids=["csv", "h5ad", "sdf", "torch", "HuggingFace", "row numbers"])
def test_each_format_in_the_guide_goes_in_as_it_is(part, write, rows_in, tmp_path, monkeypatch):
    write(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    names = {"y": PERSON % 2, "groups": PERSON}  # the last part has none of its own
    exec(part, names)

    def pipeline(X, y):
        assert rows_in(X) == len(y) == 40
        return 0.5 + 0.01 * (np.mean(y[:20]) - np.mean(y[20:]))

    assert deadsalmon.audit(pipeline, names["X"], names["y"], groups=names["groups"], chance=0.5).design["units"] == 20


def test_the_guide_has_no_other_format():
    assert len(PARTS) == 6


REPAIR = 'return trusted_cv(model, scoring="roc_auc", groups=person)(X, y)'
SHOWN = 'return cross_val_score(model, X, y, cv=StratifiedKFold(5, shuffle=True), scoring="roc_auc").mean()'


@pytest.mark.parametrize("rows, analysis, said", [(4, SHOWN, "inflated"), (4, REPAIR, "no inflation found"), (1, SHOWN, "no inflation found")])
def test_the_example_with_your_own_table_takes_a_table_with_gaps_and_text(rows, analysis, said, tmp_path, capsys, monkeypatch):
    person = np.repeat(np.arange(60), rows)
    rng = np.random.default_rng(0)
    table = pd.DataFrame(rng.normal(size=(60, 30))[person] + rng.normal(size=(60 * rows, 30)) / 10)
    table = table.mask(rng.random(table.shape) < 0.01).assign(patient=[f"p{i}" for i in person], disease=np.where(person % 2, "yes", "no"), note="text")
    table.sample(frac=1, random_state=0).to_csv(tmp_path / "patients.csv", index=False)
    monkeypatch.chdir(tmp_path)
    assert OWN_TABLE.count(SHOWN) == 1 and f"`{REPAIR}`" in README.read_text()
    names = {"trusted_cv": deadsalmon.trusted_cv}
    exec(OWN_TABLE.replace(SHOWN, analysis), names)
    unused, verdict, *_ = capsys.readouterr().out.splitlines()
    assert unused == "Not used, because they are not numbers: note" and verdict.startswith(said)
    assert names["X"].shape == (60 * rows, 30)


@pytest.mark.parametrize("leaks", [False, True])
def test_the_example_for_automated_tests_fails_only_for_a_leak(leaks):
    example, = blocks(README, "py")
    X = np.random.default_rng(0).normal(size=(40, 5))
    names = {"audit": deadsalmon.audit, "X": X, "y": np.repeat([0, 1], 20), "person": np.arange(40)}
    random = np.random.default_rng(0)
    names["my_pipeline"] = lambda X, y: random.uniform(0.4, 0.6) + 0.4 * leaks
    exec(example, names)
    if leaks:
        with pytest.raises(AssertionError, match="inflated"):
            names["test_the_analysis_does_not_leak"]()
    else:
        names["test_the_analysis_does_not_leak"]()


def test_the_example_with_processes_runs_as_a_file(tmp_path):
    (tmp_path / "my_audit.py").write_text(POOL)
    ran = subprocess.run([sys.executable, "my_audit.py"], cwd=tmp_path, env=library_on_path(), capture_output=True, text=True)
    assert ran.stdout == "(20,)\n", ran.stderr


def library_on_path():
    import os

    return {**os.environ, "PYTHONPATH": str(ROOT / "src"), "OMP_NUM_THREADS": "1"}


@pytest.fixture
def shell(tmp_path):
    """Runs a block of shell commands beside the example files, with fewer shuffles to save time."""
    exec(TABLE.replace('"data.csv"', repr(str(tmp_path / "data.csv"))), {})
    (tmp_path / "analysis.py").write_text(SCRIPT)
    (tmp_path / "baseline.py").write_text(BASELINE)

    def run(commands, n_null):
        command = f'deadsalmon() {{ "{sys.executable}" -m deadsalmon "$@" --n-null {n_null} --jobs 2; }}\n'
        return subprocess.run(["bash", "-c", command + commands], cwd=tmp_path, env=library_on_path(), capture_output=True, text=True)

    return run


@pytest.mark.skipif(not (shutil.which("sandbox-exec") or shutil.which("bwrap")), reason="no sandbox here")
def test_the_example_script_is_caught_as_shown(shell):
    ran = shell(guide("analysis.py data.csv --groups patient_id\n", "sh"), 3)
    shown = guide("INFLATED. AUC", "text")
    seen, told = (re.search(r"^INFLATED\. AUC (0\.\d+) on the outcomes as given, (0\.\d+) on average", text) for text in (ran.stdout, shown))
    assert seen and told, ran.stderr
    # The folds of the script are random. In 9,000 runs, the first number was 0.865 to 0.980.
    assert np.allclose([float(seen[i]) for i in (1, 2)], [float(told[i]) for i in (1, 2)], atol=0.1)
    # The sentence on real labels is only there if their score lies among the shuffled ones, which depends on the folds.
    advice = ran.stdout.splitlines()[1:]
    assert advice and all(words(line) in words(shown) for line in advice)


@pytest.mark.skipif(not (shutil.which("sandbox-exec") or shutil.which("bwrap")), reason="no sandbox here")
def test_the_example_with_a_baseline_script_is_caught(shell):
    ran = shell(guide("--baseline baseline.py", "sh"), 3)
    assert ran.stdout.startswith("INFLATED. average_precision 0."), ran.stderr


@pytest.mark.skipif(not (shutil.which("sandbox-exec") or shutil.which("bwrap")), reason="no sandbox here")
def test_the_loop_over_scripts_saves_a_result_and_names_a_script_that_fails(shell, tmp_path):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/first.py").write_text('import sys\nopen(sys.argv[2], "w").write(\'{"auc": 1.0}\')\n')
    (tmp_path / "scripts/second.py").write_text("1 / 0\n")
    ran = shell(guide("for script in", "sh"), 2)
    assert ran.stdout == "scripts/second.py could not be audited\n"
    assert '"verdict": "inflated"' in (tmp_path / "scripts/first.py.json").read_text()


@pytest.mark.skipif(not (shutil.which("sandbox-exec") or shutil.which("bwrap")), reason="no sandbox here")
def test_the_examples_on_the_page_of_all_functions_print_what_they_say(shell, tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)  # `shell` has put data.csv and analysis.py here
    for code in blocks(API):
        exec(code, {})
        assert capsys.readouterr().out == re.search(r"\)  # (.*\n)$", code)[1]


def documented(name):
    """The names at the start of each line about `name` on the page of all functions."""
    section = re.search(rf"^## {name}\n(.*?)(?=^## |\Z)", API.read_text(), flags=re.M | re.S)
    assert section, f"docs/API.md has no section {name}"
    listed = " ".join(re.findall(r"^- (`.*?`): ", section[1], flags=re.M))
    return re.findall(r"`(\w+)", listed), dict(re.findall(r"`(\w+)=([^`]+)`", listed))


@pytest.mark.parametrize("function", [
    *(each for name in deadsalmon.__all__ if inspect.isfunction(each := getattr(deadsalmon, name))), replay_audit, assert_not_inflated], ids=lambda each: each.__name__)
def test_every_parameter_is_on_the_page_of_all_functions_with_its_default(function):
    parameters = inspect.signature(function).parameters.values()
    names, defaults = documented(function.__name__)
    assert sorted(names) == sorted(each.name for each in parameters)
    given = {each.name: "map" if each.default is map else repr(each.default).replace("'", '"') for each in parameters if each.default is not each.empty}
    assert defaults == given


@pytest.mark.parametrize("result", [each for name in deadsalmon.__all__ if inspect.isclass(each := getattr(deadsalmon, name))], ids=lambda each: each.__name__)
def test_every_field_of_a_result_is_on_the_page_of_all_functions(result):
    fields = {each.name for each in dataclasses.fields(result)} | {name for name in vars(result) if not name.startswith("_")}
    assert sorted(documented(result.__name__)[0]) == sorted(fields)


def test_the_guide_explains_messages_that_the_library_really_gives():
    source = "".join(path.read_text() for path in (ROOT / "src/deadsalmon").glob("*.py"))
    source = re.sub(r"[\"']\s*\n\s*f?[\"']", "", source)  # joins messages that are written over several lines
    table = GUIDE.read_text().split("## Common messages")[1].split("\n## ")[0]
    quoted = [message for row in re.findall(r"^\| (\".*?) \|", table, flags=re.M) for message in re.findall(r'"([^"]+)"', row)]
    assert len(quoted) > 20
    for message in quoted:
        assert message in source, message


def anchors(page):
    """The names GitHub gives to headings."""
    headings = re.findall(r"^#+ (.*)$", re.sub(r"```.*?```", "", page.read_text(), flags=re.S), flags=re.M)
    return {re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-") for heading in headings}


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_links_between_pages_work(page):
    for link in re.findall(r"\]\((?!https?://)([^)\s]+)\)", page.read_text().replace(OURS, "")):
        path, _, anchor = link.replace("?raw=true", "").partition("#")
        target = (page.parent / path).resolve() if path else page
        assert target.exists(), link
        assert not anchor or anchor in anchors(target), link


def test_the_readme_has_no_links_that_break_on_pypi():
    assert not re.findall(r"\]\((?!https?://|#)[^)]+\)", README.read_text())


def test_the_files_that_the_pages_name_exist():
    for page in PAGES:
        for name in re.findall(r"`((?:experiments|results|docs|src)/[\w./-]+\.\w+)", page.read_text()):
            assert "NAME" in name or (ROOT / name).exists(), f"{page.name} names {name}"


def test_the_citation_and_the_changelog_have_the_version_of_the_library():
    assert f"\nversion: {deadsalmon.__version__}\n" in (ROOT / "CITATION.cff").read_text()
    assert f"## {deadsalmon.__version__} " in (ROOT / "CHANGELOG.md").read_text()


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_no_table_is_cut_in_two_by_a_blank_line(page):
    lines = page.read_text().splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith("|") and (i == 0 or not lines[i - 1].startswith("|"))]
    assert all(set(lines[i + 1]) <= set("|-: ") for i in starts)


def installs_this_library(command):
    """From this repository, also one commit of it, or from PyPI after the first release."""
    here = r'(git\+|@ git\+)https://github\.com/BANTURAKESH/deadsalmon(@[0-9a-f]{40})?"'
    return bool(re.search(here, command) or re.fullmatch(r'pip install "?deadsalmon(\[replay\])?(==\d+\.\d+\.\d+)?"?( scikit-learn)?( pandas)?', command))


def test_every_install_command_names_this_library():
    commands = [line.strip() for page in PAGES for line in page.read_text().splitlines() if line.strip().startswith("pip install") and "deadsalmon" in line]
    assert len(commands) >= 3 and all(map(installs_this_library, commands)), commands
    assert all(map(installs_this_library, ["pip install deadsalmon scikit-learn", 'pip install "deadsalmon[replay]"', "pip install deadsalmon==0.6.0"]))
    assert not installs_this_library('pip install "git+https://github.com/someone/deadsalmon"')


def test_every_saved_result_is_named_on_a_page():
    text = "".join(page.read_text() for page in [*PAGES, ROOT / "results/README.md", ROOT / "PROTOCOL.md"])
    for path in (ROOT / "results").iterdir():
        assert path.is_dir() or path.name == "README.md" or path.name in text, path.name


def _recipe(number=False):
    """The function from the guide that lists the columns that separate the outcomes best on their own."""
    page = GUIDE.read_text()
    code = re.search(r"def alone\(.*?nlargest\(10\)\n", page, flags=re.S)[0]
    if number:
        code = code[:code.rindex("    return")] + "    " + re.search(r"end the function with `(return ranks.*?)`", page)[1]
    space = {"pd": pd}
    exec(code, space)
    return space["alone"]


@pytest.mark.parametrize("kind", ["plain", "one cell <0.5", "gaps", "text", "nearly empty columns", "a number", "half empty", "yes or no", "dates with gaps", "a code among many texts"])
def test_the_list_in_the_guide_shows_a_column_that_gives_the_outcome_away(kind):
    rng, person = np.random.default_rng(3), np.repeat(np.arange(60), 2)
    ill = pd.Series(person % 4 == 0)  # a quarter are cases
    table = pd.DataFrame(rng.normal(size=(120, 80))).add_prefix("lab ")
    planted, outcome = pd.Series(ill + rng.normal(size=120) / 5), ill
    if kind == "one cell <0.5":
        planted = planted.astype(object)
        planted[7] = "<0.5"
        planted = planted.astype(str)
    elif kind == "gaps":
        planted = pd.Series(rng.normal(size=120)).where(ill)
    elif kind == "text":
        planted = pd.Series(np.where(ill, "ward B", "ward A"))
    elif kind == "nearly empty columns":
        for i in range(20):
            table[f"rare {i}"] = pd.Series(rng.normal(size=120)).where(person % 20 == i)
    elif kind == "half empty":
        planted = planted.where(pd.Series(rng.random(60) < 0.5)[person].to_numpy())
    elif kind == "dates with gaps":
        planted = (pd.Timestamp("2024-01-01") + pd.to_timedelta(planted * 1000, unit="h")).where(pd.Series(rng.random(60) < 0.7)[person].to_numpy())
    elif kind == "a code among many texts":
        planted = pd.Series([f"note {i}" for i in range(120)]).where(~ill | (rng.random(120) < 0.3), "code 7")
    elif kind == "yes or no":  # six real features take places too, but only one each
        for i in range(6):
            table[f"real {i}"] = ill ^ pd.Series(rng.random(60) < 0.05)[person].to_numpy()
        planted = ill ^ pd.Series(np.arange(60) % 5 == 1)[person].to_numpy()
    elif kind == "a number":
        outcome = pd.Series(rng.normal(size=60)[person])
        planted = outcome + rng.normal(size=120) / 5
    table["known afterwards"] = planted
    found = _recipe(kind == "a number")(table, outcome, person)
    assert any(column.startswith("known afterwards") for column in found.index) and len(found) == 10
    if kind not in ("half empty", "yes or no", "dates with gaps", "a code among many texts"):
        assert found.index[0].startswith("known afterwards") and found.iloc[0] > 0.9


@pytest.mark.parametrize("kind", ["filtered", "categories nobody has"])
def test_the_list_in_the_guide_matches_people_by_position(kind):
    rng, ill = np.random.default_rng(5), np.arange(80) % 2 == 0
    kept = pd.DataFrame({"person": np.arange(100), "adult": rng.random(100) < 0.8}).query("adult").iloc[:60]
    person = kept["person"] if kind == "filtered" else pd.Series(pd.Categorical(np.arange(60), categories=np.arange(90)))
    table = pd.DataFrame(rng.normal(size=(60, 30))).add_prefix("lab ")
    table["known afterwards"] = ill[:60] * 1.0  # its rows are numbered afresh, as after a scaler
    found = _recipe()(table, pd.Series(ill[:60], index=person.index), person)
    assert found.index[0] == "known afterwards" and found.iloc[0] == 1


def test_the_list_in_the_guide_gives_the_same_auc_as_scikit_learn():
    metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(4)
    ill, column = pd.Series(np.arange(50) % 3 == 0), pd.Series(rng.integers(0, 9, size=50).astype(float))  # with ties
    area = metrics.roc_auc_score(ill, column)
    assert _recipe()(pd.DataFrame({"lab": column}), ill, column.index)["lab"] == pytest.approx(max(area, 1 - area))
