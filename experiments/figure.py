"""Draw the main result of the benchmark, from results/runs.csv. No agent is started. Needs matplotlib.

    python experiments/figure.py          # a few seconds; saves docs/inflation.svg

One dot per script of the comparison with and without the ID: the eight real datasets without signal, without help. Its height is the
inflation that decides the verdict, so the second score where there is one. Sideways the dots are only moved apart.
"""

import csv
import io
import sys
from pathlib import Path

from matplotlib import style
from matplotlib.figure import Figure

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]

from robustness import RUNS, id_runs, is_small  # noqa: E402

SAVED = Path(__file__).resolve().parents[1] / "docs" / "inflation.svg"
LIMIT = 0.05
GROUPS = [(size, shown) for size in ("smaller", "larger") for shown in ("named", "missing")]
DOT, DIAMOND = 4.2, 6.2  # the room that a mark gets, in points, as are all sizes below
WIDTH, HEIGHT = 540, 462
PANELS = {"smaller": (54, "Two smaller models"), "larger": (282, "Three larger models")}  # left edge and heading
PANEL_WIDTH, PANEL_HEIGHT, PANEL_BOTTOM = 214, 300, 78
LOW, HIGH = -0.09, 0.56
INFLATED, SOUND, INK, SOFT = "#0f4a96", "#8f8f8f", "#191919", "#595959"  # dark blue and light grey also differ in grey print
STYLE = {"svg.hashsalt": "deadsalmon", "svg.fonttype": "path", "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": SOFT}


def load():
    """The runs of the comparison by size of the model and ID, each with the score that decided its verdict."""
    with RUNS.open() as file:
        rows = [{**r, "kind": r["run_id"].partition("-")[0]} for r in csv.DictReader(file)]
    groups = {key: [] for key in GROUPS}
    for shown, part in zip(("missing", "named"), id_runs(rows)):
        for r in part:
            score = r["rechecked_inflation"] or r["inflation"]
            older = r["model_answered"] not in ("not recorded", r["model_requested"])
            groups["smaller" if is_small(r) else "larger", shown].append(
                {"run_id": r["run_id"], "score": float(score) if score else None, "inflated": r["inflated"] == "True", "older": older})
    return groups


def swarm(heights, sizes):
    """How far to move each mark sideways so that none overlap: from low to high, each as near to the middle as it can be."""
    placed, sides = [], [0.0] * len(heights)
    for i in sorted(range(len(heights)), key=lambda i: heights[i]):
        near = []  # the marks beside this one, and how far it must stay from each
        for x, y, size in placed:
            apart = (sizes[i] + size) / 2
            if heights[i] - y < apart:
                near.append((x, (apart ** 2 - (heights[i] - y) ** 2) ** 0.5))
        spots = [0.0, *(x + side * gap for x, gap in near for side in (-1, 1))]
        free = [s for s in spots if all(abs(s - x) >= gap - 1e-6 for x, gap in near)]
        sides[i] = min(free, key=lambda s: (round(abs(s), 6), s))
        placed.append((sides[i], heights[i], sizes[i]))
    return sides


def draw_group(ax, key, rows, middle):
    """The dots of one group around `middle`, and its count above them."""
    scored = [r for r in rows if r["score"] is not None]
    sides = swarm([r["score"] * PANEL_HEIGHT / (HIGH - LOW) for r in scored], [DIAMOND if r["older"] else DOT for r in scored])
    for older in (False, True):
        for inflated in (False, True):
            dots = [(middle + side, r["score"]) for side, r in zip(sides, scored) if (r["older"], r["inflated"]) == (older, inflated)]
            if dots:
                ax.plot(*zip(*dots), **look(inflated, older), gid="dots-{}-{}-{}-{}".format(*key, "inflated" if inflated else "sound",
                                                                                         "older" if older else "requested"))
    ax.text(middle, HIGH, f"{sum(r['inflated'] for r in rows)} of {len(rows)}", ha="center", va="top", fontsize=11, fontweight="bold")


def look(inflated, older):
    shape = {"marker": "D", "markersize": 4.8, "markeredgecolor": INK, "markeredgewidth": 1.1, "zorder": 4} if older else {
        "marker": "o", "markersize": 4.8, "markeredgecolor": "white", "markeredgewidth": 0.5, "zorder": 3}
    return {"linestyle": "none", "markerfacecolor": INFLATED if inflated else SOUND, "clip_on": False, **shape}


def draw(groups):
    """The figure as the text of an SVG file."""
    with style.context(["default", STYLE]):
        fig = Figure(figsize=(WIDTH / 72, HEIGHT / 72), facecolor="white")
        place = lambda x, y: (x / WIDTH, y / HEIGHT)  # noqa: E731
        fig.text(*place(12, 445), "Scores were inflated only when no column named the individual", fontsize=12.5, fontweight="bold", va="center")
        fig.text(*place(12, 432), "Each dot is one AI-written script, rerun on shuffled labels of a real dataset without signal.\nA sound script lands near 0.",
                 color=SOFT, va="top", linespacing=1.4)
        for size, (left, heading) in PANELS.items():
            ax = fig.add_axes((*place(left, PANEL_BOTTOM), *place(PANEL_WIDTH, PANEL_HEIGHT)), xlim=(0, PANEL_WIDTH), ylim=(LOW, HIGH))
            ax.spines[:].set_visible(False)
            ax.set_title(heading, fontsize=10, pad=8)
            ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
            ax.grid(axis="y", color="#e7e7e7", linewidth=0.75)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, labelleft=size == "smaller")
            ax.axhline(LIMIT, color=INK, linewidth=1.1, dashes=(5, 3), zorder=2)
            middles = PANEL_WIDTH / 4, 3 * PANEL_WIDTH / 4
            ax.set_xticks(middles, ["ID named", "ID missing"], fontsize=10)
            for shown, middle in zip(("named", "missing"), middles):
                draw_group(ax, (size, shown), groups[size, shown], middle)
            if size == "smaller":
                ax.set_ylabel("Inflation: mean AUC on shuffled labels − 0.5")
        ax.text(PANEL_WIDTH + 4, LIMIT, "limit\n0.05", va="center", linespacing=1.1)
        legend(fig)
        unscored = sum(r["score"] is None for rows in groups.values() for r in rows)
        fig.text(*place(12, 14), f"Numbers above the dots: inflated scripts out of all runs. {unscored} runs left no report. "
                 "They have no dot and count as not inflated.", fontsize=8, color=SOFT, va="center")
        out = io.StringIO()
        fig.savefig(out, format="svg", metadata={"Date": None, "Creator": None})
    return "\n".join(line.rstrip() for line in out.getvalue().splitlines()) + "\n"


def legend(fig):
    """What the marks mean, in one row below the panels."""
    ax = fig.add_axes((0, 28 / HEIGHT, 1, 20 / HEIGHT), xlim=(0, WIDTH), ylim=(0, 20))
    ax.axis("off")
    for x, inflated, older, text in ((60, True, False, "inflated"), (130, False, False, "not inflated"), (222, True, True, None),
                                     (233, False, True, "answered at least partly by an older model")):
        ax.plot(x, 10, **look(inflated, older))
        ax.text(x + 8, 10, text or "", va="center_baseline")


if __name__ == "__main__":
    SAVED.write_text(draw(load()))
    print(f"Saved {SAVED}")
