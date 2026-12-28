"""Draw the two audits of the first example side by side, for the top of the front page.

    python experiments/quickstart_figure.py          # a few seconds; saves docs/quickstart.svg

It runs the code that README.md shows, so the picture cannot say anything else than the page.
"""

import re
import sys
from pathlib import Path

from matplotlib import style
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
import deadsalmon  # noqa: E402
from deadsalmon import audit  # noqa: E402
from figure import INFLATED, INK, SOFT, SOUND, STYLE, swarm  # noqa: E402

SAVED = ROOT / "docs" / "quickstart.svg"
WIDTH, HEIGHT = 560, 284  # in points, as are all sizes below
PANELS = ((56, "With a leak: features chosen before the split"), (314, "Repaired: features chosen inside each fold"))  # left edge and heading
PANEL_WIDTH, PANEL_HEIGHT, PANEL_BOTTOM = 230, 156, 10
LOW, HIGH, DOT = 0.3, 1.0, 9


def results():
    """The leaky and the repaired audit, as the first example of the page runs them."""
    kept = []
    example = re.search(r"```python\n(.*?)```", (ROOT / "README.md").read_text(), flags=re.S)[1]

    def keep(*args, **kwargs):
        kept.append(audit(*args, **kwargs))
        return kept[-1]

    deadsalmon.audit = keep
    try:
        exec(example, {})
    finally:
        deadsalmon.audit = audit
    return kept


def draw_panel(ax, result):
    color = INFLATED if result.verdict == "inflated" else SOUND
    ax.axhline(result.chance, color=INK, linestyle="--", linewidth=1.2)
    scale = PANEL_HEIGHT / (HIGH - LOW)
    sides = swarm([score * scale for score in result.null_scores], [DOT] * len(result.null_scores))
    ax.scatter(sides, result.null_scores, s=(DOT - 1) ** 2, color=color, linewidths=0, zorder=2, clip_on=False, gid=f"dots-{result.verdict.replace(' ', '-')}")
    ax.set(xlim=(-PANEL_WIDTH / 2, PANEL_WIDTH / 2), ylim=(LOW, HIGH), xticks=[], yticks=[0.4, 0.6, 0.8, 1.0])
    ax.grid(axis="y", color="0.9", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)


def draw(audits, saved=SAVED):
    with style.context(["default", STYLE]):
        figure = Figure(figsize=(WIDTH / 72, HEIGHT / 72))
        figure.text(12 / WIDTH, 1 - 24 / HEIGHT, "Same data, pure noise. Only one pipeline finds signal in it.", fontsize=14, weight="bold")
        figure.text(12 / WIDTH, 1 - 42 / HEIGHT, f"Each dot is the whole pipeline, rerun on shuffled outcomes ({len(audits[0].null_scores)} times each).", fontsize=10, color=SOFT)
        for i, ((left, heading), result) in enumerate(zip(PANELS, audits)):
            ax = figure.add_axes((left / WIDTH, PANEL_BOTTOM / HEIGHT, PANEL_WIDTH / WIDTH, PANEL_HEIGHT / HEIGHT))
            draw_panel(ax, result)
            middle = (left + PANEL_WIDTH / 2) / WIDTH
            figure.text(middle, 1 - 76 / HEIGHT, heading, ha="center", fontsize=9.5)
            figure.text(middle, 1 - 95 / HEIGHT, f"{result.verdict}: mean AUC {result.null_scores.mean():.2f}", ha="center", fontsize=11.5, weight="bold")
            if i == 0:
                ax.set_ylabel("AUC", fontsize=10)
                ax.annotate("0.5, what guessing scores", (-PANEL_WIDTH / 2, result.chance), (2, -11), textcoords="offset points", fontsize=9, color=SOFT)
            else:
                ax.set_yticklabels([])
        figure.savefig(saved, metadata={"Date": None})


if __name__ == "__main__":
    draw(results())
