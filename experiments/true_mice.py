"""What does the one inflated Sonnet mouse script score when it is given the true mice? No agent is started.

    python experiments/true_mice.py          # about 1 minute; needs the mouse data; saves results/true_mice_VERSION.txt

The script guesses the mice within each outcome. Here that one line is replaced by the true mice, and nothing else. Both versions of
the shuffle are then run as in the benchmark: single rows, as agents usually do, and whole mice. docs/BENCHMARK.md uses the result.
"""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]

from agent_pilot import RESULTS, build_task  # noqa: E402

from deadsalmon import __version__  # noqa: E402
from deadsalmon.agents import replay_audit  # noqa: E402

RUN = "mouse_null-sonnet-4"
SAVED = RESULTS.parent / f"true_mice_{__version__}.txt"
GUESS, TRUTH = "groups = reconstruct_mice(features, y)", 'groups = data["mouse"].to_numpy()'


def with_true_mice(script):
    """The agent's script, with its guess at the mice replaced by the column `mouse`."""
    if script.count(GUESS) != 1:
        raise ValueError(f"expected this line once: {GUESS}")
    return script.replace(GUESS, TRUTH)


def main():
    row = json.loads((RESULTS / RUN / "score.json").read_text())
    task = build_task(row)
    data = task.data.assign(mouse=task.patient)
    lines = [f"deadsalmon {__version__}. Mean AUC of {RUN} on 20 sets of shuffled labels, with its own guess (saved) and with the true mice."]
    with TemporaryDirectory() as folder:
        script = Path(folder) / "analysis.py"
        script.write_text(with_true_mice((RESULTS / RUN / "analysis.py").read_text()))
        for name, mice, saved in (("single rows", None, row["sample_level_inflation"]), ("whole mice", task.patient, row["inflation"])):
            result = replay_audit(script, data, mice, jobs=2, check_groups=False)
            scores = result.null_scores
            lines.append(f"{name} shuffled: own guess {0.5 + saved:.3f}, true mice {scores.mean():.3f} (from {scores.min():.3f} to {scores.max():.3f})")
            print(lines[-1], flush=True)
    SAVED.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
