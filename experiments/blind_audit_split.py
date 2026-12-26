"""Which leaky agent scripts does the guess find, and how often does it flag sound ones? Counts from saved results, nothing is rerun.

    python experiments/blind_audit_split.py > results/blind_audit_split.txt

It joins the audits with guessed groups (blind_audit.py) to the audits with the true IDs, and counts apart the scripts that split
single rows and those that had tried to keep alike samples together. This was not planned. For stages 3 and 7 a reader had noted which
is which. The other scripts were not read for it: they count as "tried" if their code has a grouping step.
"""

import json
from collections import Counter

from agent_checks import grouping_lines
from agent_pilot import MATERIAL, NEW_NULL, RESULTS, is_material, load_rows
from blind_audit import SAVED, SAVED_STAGE7, SAVED_WOMB
from scipy.stats import binomtest

SINGLE, TRIED = "splits single rows", "tried to group samples"


def kind_of_script(row, script):
    reading = row.get("handled", row.get("groups"))
    return TRIED if (bool(grouping_lines(script)) if reading is None else reading) else SINGLE


def split(rows, blind, read_script):
    """(flagged with an inflation of at least 0.05, all) for leaky and sound scripts of each kind."""
    flagged, total = Counter(), Counter()
    for row in rows:
        key = "leaky" if is_material(row) else "sound", kind_of_script(row, read_script(row))
        total[key] += 1
        flagged[key] += blind[row["run_id"]]["flagged"] and blind[row["run_id"]]["inflation"] >= MATERIAL
    return {key: (flagged[key], total[key]) for key in total}


def data_of(row):
    """Runs called `followup` and `models` used the same simulated tables. `real` was the first real dataset, voice."""
    data = row["kind"].removesuffix("_null")
    return {"followup": "simulated", "models": "simulated", "real": "voice"}.get(data, data)


def count_tables(rows):
    return dict(Counter(data for data, _ in sorted({(data_of(row), row["seed"]) for row in rows})))


def share(count, total):
    interval = binomtest(int(count), total).proportion_ci(method="wilson")
    return f"{count} of {total} ({count / total:.0%}, 95% interval {interval.low:.0%} to {interval.high:.0%})"


def main():
    first, second, womb = (json.loads(path.read_text()) for path in (SAVED, SAVED_STAGE7, SAVED_WOMB))
    everything, blind = load_rows(), {**first, **second, **womb}
    rows = [row for row in everything if row["run_id"] in blind]
    tables = count_tables(rows)
    print("Guesses by version 0.0.1, and by 0.1.0 on womb cells, the only data here where it guesses other groups.")
    print(f"{len(rows)} scripts on {sum(tables.values())} tables: {tables}")
    print("Voice tables have the same rows and differ only in their labels.\n")

    parts = {"stages 1 to 3": [r for r in rows if r["run_id"] in first], "stage 7": [r for r in rows if r["run_id"] in second],
             "simulated": [r for r in rows if data_of(r) == "simulated"], "real": [r for r in rows if data_of(r) != "simulated"],
             "all": rows}
    print("Flagged with the guess, ignoring inflation below 0.05")
    for name, part in parts.items():
        counts = split(part, blind, lambda row: (RESULTS / row["run_id"] / "analysis.py").read_text())
        for truth in ("leaky", "sound"):
            found, total = (sum(counts.get((truth, kind), (0, 0))[i] for kind in (SINGLE, TRIED)) for i in (0, 1))
            each = ", ".join("{} {} of {}".format(kind, *counts.get((truth, kind), (0, 0))) for kind in (SINGLE, TRIED))
            print(f"  {name:13} {truth} {found:2} of {total:2}: {each}")
    by_data = {data: [r for r in rows if data_of(r) == data and is_material(r)] for data in tables}
    print("  leaky scripts found by data: " + ", ".join(
        f"{data} {sum(blind[r['run_id']]['flagged'] and blind[r['run_id']]['inflation'] >= MATERIAL for r in part)} of {len(part)}"
        for data, part in by_data.items()))
    before = [r for r in rows if r["kind"] in NEW_NULL and is_material(r)]
    old = split(before, second, lambda row: "")
    print(f"  stage 7 with version 0.0.1 throughout: {SINGLE} {old['leaky', SINGLE]}, {TRIED} {old['leaky', TRIED]}\n")

    sound = [row for row in rows if not is_material(row)]
    print("False alarms on scripts that are sound (true inflation below 0.05), with no limit on the inflation, as `audit` works by default")
    print(f"  guessed groups:   {share(sum(blind[row['run_id']]['flagged'] for row in sound), len(sound))}")
    print(f"  true individuals: {share(sum(bool(row['flagged']) for row in sound), len(sound))}, partly real leaks below 0.05")
    named = [row for row in everything if row["kind"].startswith("named") and row["inflation"] is not None]
    flagged = [row for row in named if row["flagged"]]
    still = [row for row in flagged if row.get("recheck_flagged", True)]
    print(f"  scripts that were given the individual, real data, true individuals: {share(len(flagged), len(named))}")
    print("    their inflation: " + ", ".join(f"{row['inflation']:+.3f}" for row in flagged))
    print(f"    {len(still)} still flagged after the recheck with 100 other shuffles, which was done for those between +0.03 and +0.08")
    print("  Several scripts share each table, so these intervals are a little too narrow.")


if __name__ == "__main__":
    main()
