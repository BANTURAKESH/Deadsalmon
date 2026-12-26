"""The documentation does what it says: its examples run, its links work, and versions agree."""

import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import scipy.sparse
from sklearn.model_selection import StratifiedKFold

import deadsalmon
from deadsalmon.cli import main

ROOT = Path(__file__).parents[1]
PAGES = [ROOT / name for name in ("README.md", "CONTRIBUTING.md", "CHANGELOG.md", "docs/BENCHMARK.md", "docs/VALIDATION.md", "docs/TASKSET.md")]
BLOCKS = re.findall(r"```python\n(.*?)```", (ROOT / "README.md").read_text(), flags=re.S)
SCRIPT = next(block for block in BLOCKS if "sys.argv" in block)
TABLE = next(block for block in BLOCKS if "data.csv" in block)
CELLS = next(block for block in BLOCKS if "read_h5ad" in block)
OURS = "https://github.com/BANTURAKESH/deadsalmon/blob/main/"  # the README is also shown on PyPI, where short links break


def test_the_python_examples_print_what_their_comments_say(capsys):
    names = {}
    for block in BLOCKS:
        if block not in (SCRIPT, TABLE, CELLS):
            exec(block, names)
    promised = re.findall(r"^print\(.*\)  # (.*)$", "".join(BLOCKS), flags=re.M)
    assert capsys.readouterr().out.splitlines() == promised and len(promised) == 4


@pytest.mark.parametrize("split, said", [("cv=StratifiedGroupKFold(5)", "no inflation found"), ("cv=StratifiedKFold(5, shuffle=True, random_state=0)", "inflated")])
def test_the_single_cell_example_runs_and_catches_split_donors(split, said, tmp_path, capsys, monkeypatch):
    rng = np.random.default_rng(0)
    donor = np.repeat(np.arange(20), 30)
    counts = scipy.sparse.csr_matrix(rng.poisson(rng.gamma(1, 1, size=(20, 200))[donor]).astype(float))
    about = pd.DataFrame({"donor": donor, "disease": np.where(donor % 2, "sick", "healthy")}, index=[f"cell{i}" for i in range(600)])
    try:
        import anndata
    except ImportError:  # it is not installed on GitHub, where a stand-in has the two parts that the example uses
        made_up = SimpleNamespace(X=counts, obs=about)
        monkeypatch.setitem(sys.modules, "anndata", SimpleNamespace(read_h5ad=lambda path: made_up))
    else:
        anndata.AnnData(counts, obs=about).write_h5ad(tmp_path / "my_cells.h5ad")
    monkeypatch.chdir(tmp_path)
    names = {"StratifiedKFold": StratifiedKFold}
    exec(BLOCKS[0].split("rng =")[0], names)  # the imports of the quick start
    assert "cv=StratifiedGroupKFold(5)" in CELLS
    exec(CELLS.replace("cv=StratifiedGroupKFold(5)", split), names)
    assert capsys.readouterr().out.startswith(said)


def test_the_example_script_is_caught_as_shown(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    exec(TABLE, {})
    Path("analysis.py").write_text(SCRIPT)
    assert main(["replay", "analysis.py", "data.csv", "--groups", "patient_id", "--n-null", "5"]) == 0
    seen, shown = capsys.readouterr().out, re.search(r"INFLATED\. AUC .*", (ROOT / "README.md").read_text())[0]
    scores = [[float(number) for number in re.findall(r"0\.\d{3}", text)] for text in (seen, shown)]
    assert seen.startswith("INFLATED. AUC 0.") and np.allclose(*scores, atol=0.06)  # its folds are random: 0.93 to 0.99 in 60 runs


def anchors(page):
    """The names GitHub gives to headings."""
    headings = re.findall(r"^#+ (.*)$", re.sub(r"```.*?```", "", page.read_text(), flags=re.S), flags=re.M)
    return {re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-") for heading in headings}


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_links_between_pages_work(page):
    for link in re.findall(r"\]\((?!https?://)([^)\s]+)\)", page.read_text().replace(OURS, "")):
        path, _, anchor = link.partition("#")
        target = (page.parent / path).resolve() if path else page
        assert target.exists(), link
        assert not anchor or anchor in anchors(target), link


def test_the_readme_has_no_links_that_break_on_pypi():
    assert not re.findall(r"\]\((?!https?://|#)[^)]+\)", (ROOT / "README.md").read_text())


def test_the_files_that_the_pages_name_exist():
    for page in PAGES:
        for name in re.findall(r"`((?:experiments|results|docs|src)/[\w./-]+\.\w+)", page.read_text()):
            assert (ROOT / name).exists(), f"{page.name} names {name}"


def test_the_citation_and_the_changelog_have_the_version_of_the_library():
    assert f"\nversion: {deadsalmon.__version__}\n" in (ROOT / "CITATION.cff").read_text()
    assert f"## {deadsalmon.__version__} " in (ROOT / "CHANGELOG.md").read_text()


@pytest.mark.parametrize("page", PAGES)
def test_no_table_is_cut_in_two_by_a_blank_line(page):
    lines = (ROOT / page).read_text().splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith("|") and (i == 0 or not lines[i - 1].startswith("|"))]
    assert all(set(lines[i + 1]) <= set("|-: ") for i in starts)
