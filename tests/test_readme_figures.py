import re

import pytest

pytest.importorskip("matplotlib")

from readme_figures import ROOT, Picture, counts, draw_agents, results

AGENTS, QUICKSTART = (ROOT / "docs/agents.svg").read_text(), (ROOT / "docs/quickstart.svg").read_text()


def test_the_bars_have_the_counts_of_the_saved_runs_and_of_the_description():
    bars = counts()
    drawn = {tuple(name.split("-", 1)): f"{hits} of {total}" for name, hits, total in re.findall(r'id="(\w-[^"]+)"[^>]*>(\d+)/(\d+)<', AGENTS)}
    saved = {(panel, f"{group}-{shown}".replace(" ", "-")): f"{hits} of {total}" for (panel, group, shown), (hits, total, _) in bars.items()}
    assert drawn == saved
    alt = re.search(r"!\[(Bar chart.*?)\]", (ROOT / "README.md").read_text())[1]
    assert re.findall(r"\d+ of \d+", alt) == list(saved.values())


def test_the_datasets_of_a_bar_add_up_to_its_count():
    for hits, total, parts in counts().values():
        assert (sum(a for a, _ in parts), sum(b for _, b in parts)) == (hits, total)
    assert [len(parts) for *_, parts in counts().values()] == [8, 8, 8, 8, 5, 5, 8, 8, 8]


def test_the_saved_bars_are_those_that_the_script_draws():
    assert draw_agents(counts()) == AGENTS


@pytest.mark.parametrize("picture", [AGENTS, QUICKSTART], ids=["agents", "quickstart"])
def test_the_pictures_stand_still_and_complete_for_readers_who_ask_for_less_motion(picture):
    style = re.search(r"<style>(.*?)</style>", picture, flags=re.S)[1]
    assert style.startswith("@media (prefers-reduced-motion:no-preference){") and picture.count("animation:") == style.count("animation:")
    hidden = [line for line in picture.splitlines() if ' opacity="0"' in line]
    assert all(re.search(r">shuffles? \d", line) for line in hidden)  # only the counter, whose last text stays


@pytest.mark.parametrize("picture", [AGENTS, QUICKSTART], ids=["agents", "quickstart"])
def test_the_pictures_need_nothing_from_elsewhere(picture):
    assert not re.search(r"href|url\(|<script|@import|/Users/", picture)


def test_what_appears_is_there_until_the_loop_starts_again():
    pic = Picture(10, 10, 20, "a title")
    pic.appears(5)
    assert "25.00%{opacity:0" in pic.css[0] and "27.00%{opacity:1" in pic.css[0] and "97.50%{opacity:1" in pic.css[0]


def test_every_dot_of_the_audit_lies_at_its_score():
    groups = dict(re.findall(r'<g id="dots-([^"]+)"[^>]*>(.*?)</g>', QUICKSTART, flags=re.S))
    for result in results():
        drawn = [float(x) for x in re.findall(r'cx="([\d.]+)"', groups[result.verdict.replace(" ", "-")])]
        assert drawn == pytest.approx([426 + (score - 0.3) / 0.7 * 238 for score in result.null_scores], abs=2)  # 2 units are 0.006 AUC


def test_every_bar_and_dataset_has_the_height_of_its_share():
    bars = counts().values()
    heights = [float(h) for h in re.findall(r'<rect [^>]*width="40" height="([\d.]+)"', AGENTS)]
    assert heights == pytest.approx([156 * hits / total or 1.5 for hits, total, _ in bars], abs=0.1)
    dots = [float(y) for y in re.findall(r'cy="([\d.]+)" r="2.9"', AGENTS)]
    assert len(dots) == 66 and dots == pytest.approx([262 - 156 * a / b for *_, parts in bars for a, b in parts], abs=0.1)
