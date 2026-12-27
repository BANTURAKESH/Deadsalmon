"""Draw the two audits of the quick start, for the front page.

    python experiments/quickstart_figure.py          # a few seconds; saves docs/quickstart.svg

It runs the code that README.md shows, so the picture cannot say anything else than the page.
"""

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from figure import INFLATED, SOUND, STYLE  # noqa: E402

SAVED = ROOT / "docs" / "quickstart.svg"


def results():
    """The leaky and the repaired audit, as the page runs them."""
    kept, names = [], {}
    names["print"] = kept.append
    for code in re.findall(r"```python\n(.*?)```", (ROOT / "README.md").read_text(), flags=re.S)[:2]:
        exec(code, names)
    return kept


def draw(audits):
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(2, 1, figsize=(6.4, 2.5), sharex=True, layout="constrained")
        for ax, result, title in zip(axes, audits, ("Features chosen before the split", "Repaired")):
            ax.axvline(result.chance, color="0.4", linestyle="--", linewidth=1)
            ax.scatter(result.null_scores, [0] * len(result.null_scores), s=26, color=INFLATED if result.verdict == "inflated" else SOUND, alpha=0.7, linewidths=0)
            ax.set_title(f"{title}: {result.verdict}", loc="left", fontsize=9)
            ax.set(yticks=[], ylim=(-1, 1), xlim=(0.2, 1))
            ax.spines[["left", "right", "top"]].set_visible(False)
        axes[1].set_xlabel("AUC on outcomes that mean nothing, one dot per shuffle. Dashed: chance")
        figure.savefig(SAVED, metadata={"Date": None})
        plt.close(figure)


if __name__ == "__main__":
    draw(results())
