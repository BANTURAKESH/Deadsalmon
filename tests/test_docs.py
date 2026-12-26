"""The documentation does what it says: its examples run, its links work, and versions agree."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import deadsalmon
from deadsalmon.cli import main

ROOT = Path(__file__).parents[1]
PAGES = [ROOT / name for name in ("README.md", "CONTRIBUTING.md", "CHANGELOG.md", "docs/BENCHMARK.md", "docs/VALIDATION.md")]
BLOCKS = re.findall(r"```python\n(.*?)```", (ROOT / "README.md").read_text(), flags=re.S)
SCRIPT = next(block for block in BLOCKS if "sys.argv" in block)


def test_the_python_examples_print_what_their_comments_say(capsys):
    names = {}
    for block in BLOCKS:
        if block != SCRIPT:
            exec(block, names)
    promised = re.findall(r"^print\(.*\)  # (.*)$", "".join(BLOCKS), flags=re.M)
    assert capsys.readouterr().out.splitlines() == promised and len(promised) == 3


def test_the_example_script_is_caught(tmp_path, capsys):
    rng = np.random.default_rng(0)
    patient = np.repeat(np.arange(40), 4)
    genes = rng.normal(size=(40, 200))[patient] + rng.normal(size=(160, 200))
    table = pd.DataFrame(genes.round(3), columns=[f"gene_{i}" for i in range(200)]).assign(patient_id=patient, outcome=patient % 2)
    table.to_csv(tmp_path / "data.csv", index=False)
    (tmp_path / "analysis.py").write_text(SCRIPT)
    assert main(["replay", str(tmp_path / "analysis.py"), str(tmp_path / "data.csv"), "--groups", "patient_id", "--n-null", "5"]) == 0
    assert capsys.readouterr().out.startswith("INFLATED. AUC 0.")


def anchors(page):
    """The names GitHub gives to headings."""
    headings = re.findall(r"^#+ (.*)$", re.sub(r"```.*?```", "", page.read_text(), flags=re.S), flags=re.M)
    return {re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-") for heading in headings}


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_links_between_pages_work(page):
    for link in re.findall(r"\]\((?!https?://)([^)\s]+)\)", page.read_text()):
        path, _, anchor = link.partition("#")
        target = (page.parent / path).resolve() if path else page
        assert target.exists(), link
        assert not anchor or anchor in anchors(target), link


def test_the_files_that_the_pages_name_exist():
    for page in PAGES:
        for name in re.findall(r"`((?:experiments|results|docs|src)/[\w./-]+\.\w+)", page.read_text()):
            assert (ROOT / name).exists(), f"{page.name} names {name}"


def test_the_citation_and_the_changelog_have_the_version_of_the_library():
    assert f"\nversion: {deadsalmon.__version__}\n" in (ROOT / "CITATION.cff").read_text()
    assert f"## {deadsalmon.__version__} " in (ROOT / "CHANGELOG.md").read_text()
