import re

import pytest

pytest.importorskip("matplotlib")

from agent_pilot import ROOT, is_inflated, load_rows
from figure import DIAMOND, DOT, LIMIT, SAVED, draw, load, swarm
from robustness import id_runs

PAGE = (ROOT / "docs/BENCHMARK.md").read_text()


@pytest.fixture(scope="module")
def groups():
    return load()


def positions(svg):
    """Every dot in the file, by the name of its series. The rest of the file depends on the version of matplotlib."""
    found = {}
    for name, body in re.findall(r'<g id="(dots-[^"]+)">(.*?)</g>\s*</g>', svg, flags=re.S):
        found[name] = [(float(x), float(y)) for x, y in re.findall(r'<use [^>]*\bx="([-\d.]+)" y="([-\d.]+)"', body)]
    return found


def test_the_figure_shows_the_runs_of_the_main_comparison(groups):
    missing, named = id_runs(load_rows())
    for shown, runs in (("missing", missing), ("named", named)):
        drawn = [r for (_, id_), rows in groups.items() if id_ == shown for r in rows]
        assert sorted(r["run_id"] for r in drawn) == sorted(r["run_id"] for r in runs)
        assert {r["run_id"] for r in drawn if r["inflated"]} == {r["run_id"] for r in runs if is_inflated(r)}


def test_the_counts_are_those_of_the_page(groups):
    counts = {key: f"{sum(r['inflated'] for r in rows)} of {len(rows)}" for key, rows in groups.items()}
    assert counts == {("smaller", "named"): "0 of 46", ("smaller", "missing"): "43 of 46",
                      ("larger", "named"): "0 of 69", ("larger", "missing"): "12 of 69"}
    table = PAGE.split("| Eight real datasets, no signal |")[1].split("\n\n")[0]
    for size, line in (("smaller", "Two smaller models"), ("larger", "Three larger models")):
        cells = next(row for row in table.splitlines() if line in row).replace("*", "").split("|")
        assert [cell.strip() for cell in cells[2:4]] == [counts[size, "named"], counts[size, "missing"]]


def test_every_dot_is_on_the_side_of_the_limit_that_its_verdict_says(groups):
    scored = [r for rows in groups.values() for r in rows if r["score"] is not None]
    assert len(scored) == 227
    assert all((r["score"] >= LIMIT) == r["inflated"] for r in scored)
    assert not any(r["inflated"] for rows in groups.values() for r in rows if r["score"] is None)


def test_the_runs_of_an_older_model_are_marked(groups):
    marked = {key: sum(r["older"] for r in rows) for key, rows in groups.items()}
    assert marked == {("smaller", "named"): 0, ("smaller", "missing"): 0, ("larger", "named"): 4, ("larger", "missing"): 4}


def test_marks_do_not_overlap_and_stay_near_the_middle():
    heights, sizes = [0, 0, 0, 1, 1, 5, 30], [DOT, DIAMOND, DOT, DOT, DOT, DIAMOND, DOT]
    sides = swarm(heights, sizes)
    marks = list(zip(sides, heights, sizes))
    assert swarm(heights, sizes) == sides and sides[-1] == 0 and max(map(abs, sides)) < 3 * DIAMOND
    assert all(((x - u) ** 2 + (y - v) ** 2) ** 0.5 >= (a + b) / 2 - 1e-5 for i, (x, y, a) in enumerate(marks) for u, v, b in marks[:i])


def test_drawing_twice_gives_the_same_file_without_a_date(groups):
    svg = draw(groups)
    assert svg == draw(groups) and "<dc:date>" not in svg


def test_the_saved_figure_has_the_dots_that_the_script_draws(groups):
    saved, drawn = positions(SAVED.read_text()), positions(draw(groups))
    assert saved.keys() == drawn.keys() and sum(map(len, saved.values())) == 227
    for name, dots in drawn.items():
        assert [x for dot in saved[name] for x in dot] == pytest.approx([x for dot in dots for x in dot], abs=0.01), name


def test_the_page_shows_the_figure_and_says_what_is_in_it():
    alt, = re.findall(r"!\[([^\]]+)\]\(inflation\.svg\)", PAGE)
    assert all(count in alt for count in ("0 of 46", "43 of 46", "0 of 69", "12 of 69"))
