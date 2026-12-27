"""How many passes over the task set tell two agents apart? Exact numbers for docs/TASKSET.md, without any data.

    python experiments/taskset_power.py          # about a second; saves results/taskset_power.txt

It counts inflated scripts on tasks 1 to 8 and compares two agents with a two-sided Fisher test. It takes the runs as independent.
Repeats of one task are not, so the real power is likely to be lower.
"""

from pathlib import Path

from scipy.stats import binom, fisher_exact

SAVED = Path(__file__).resolve().parents[1] / "results/taskset_power.txt"
TASKS, WORSE, BETTER = 8, 0.6, 0.2


def p_value(first, second, runs):
    """Two agents with the same number of runs, from how many of their scripts were inflated."""
    return fisher_exact([[first, runs - first], [second, runs - second]]).pvalue


def power(passes):
    """How often p < 0.05 when the two agents fail at the two rates."""
    runs = TASKS * passes
    return sum(binom.pmf(a, runs, WORSE) * binom.pmf(b, runs, BETTER)
               for a in range(runs + 1) for b in range(runs + 1) if p_value(a, b, runs) < 0.05)


if __name__ == "__main__":
    lines = [f"One pass, {worse} against {better} of {TASKS} inflated: p = {p_value(worse, better, TASKS):.3f}" for worse, better in ((5, 1), (6, 1))]
    lines += [f"{passes} pass(es), true rates {WORSE:.0%} and {BETTER:.0%}: p < 0.05 in {power(passes):.0%} of comparisons" for passes in (1, 3, 5)]
    SAVED.write_text("\n".join(lines) + "\n")
    print(SAVED.read_text())
