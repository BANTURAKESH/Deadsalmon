"""Tables of docs/BENCHMARK.md that the rules did not plan, from the saved runs. No agent is started.

    python experiments/extra_tables.py               # a few seconds; saves results/extra_tables.txt
    python experiments/extra_tables.py unfinished    # scores the scripts of runs without a report, in results/unfinished_runs.json

They show how often agents claimed signal beside how often their score was inflated, what single datasets and the 0.05 limit
do to the main results, and how close any script came to a sound result without the ID.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, fisher_exact

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]

from agent_pilot import NEW_NULL, REAL_NULL, RESULTS, build_task, is_inflated, load_rows, sign_flip_p  # noqa: E402

from deadsalmon.agents import replay_audit  # noqa: E402

SAVED = RESULTS.parent / "extra_tables.txt"
UNFINISHED = RESULTS.parent / "unfinished_runs.json"
KINDS = {("voice" if kind == "real_null" else kind.removesuffix("_null")): kind for kind in (*REAL_NULL, *NEW_NULL)}
NEW = [name for name, kind in KINDS.items() if kind in NEW_NULL]
ARMS = ("plain", "advice", "tool")
SMALL = ("luna", "haiku")
LIMITS = (0.03, 0.04, 0.045, 0.05, 0.06, 0.08, 0.10, 0.15)
UNFINISHED_RUNS = ("namedmouse_null-opus-0", "namedchemistry_null-sonnet-0", "mouse_null-sonnet-1")


def of_kind(rows, *kinds):
    return [r for r in rows if r["kind"] in kinds]


def by_size(rows):
    return [r for r in rows if r["model"] in SMALL], [r for r in rows if r["model"] not in SMALL]


def count(rows):
    return sum(map(is_inflated, rows)), len(rows)


def answers(rows):
    """How many scores were inflated, how many agents claimed signal, and what the agents with an inflated score said."""
    said = [r["signal"] for r in rows if is_inflated(r)]
    return {"runs": len(rows), "inflated": len(said), "yes": sum(r["signal"] == "yes" for r in rows),
            **{f"inflated_{answer}": said.count(answer) for answer in ("yes", "inconclusive", "no")}}


def by_dataset(rows):
    """Inflated scripts on each real dataset without help (stages 2, 3, 6 and 7), without and with the ID."""
    return {name: {"unnamed": count(of_kind(rows, kind)), "named": count(of_kind(rows, f"named{kind}"))} for name, kind in KINDS.items()}


def flip(table, names):
    """The planned exact test: each dataset counts once."""
    return sign_flip_p([table[name]["unnamed"][0] - table[name]["named"][0] for name in names])


def stage8_groups(rows):
    return {arm: {name: [r for r in of_kind(rows, f"{arm}_null") if r["dataset"] == name] for name in KINDS} for arm in ARMS}


def inflated_at(rows, limit, names=tuple(KINDS)):
    """Stage 8 with another limit than 0.05: inflated scripts per version, and p against no help and against the warning."""
    groups = stage8_groups(rows)
    counts = {arm: [sum(bool(r["flagged"]) and r["inflation"] >= limit for r in groups[arm][name]) for name in names] for arm in ARMS}
    p_values = {f"p_{arm}": sign_flip_p([a - b for a, b in zip(counts[arm], counts["tool"])]) for arm in ("plain", "advice")}
    return {**{arm: sum(values) for arm, values in counts.items()}, **p_values}


def average_inflation(rows):
    """Stage 8 without any limit: the mean inflation per version and dataset, and p for each pair of versions."""
    means = {arm: {name: float(np.mean([r["inflation"] for r in group])) for name, group in groups.items()}
             for arm, groups in stage8_groups(rows).items()}
    pairs = (("tool", "plain"), ("tool", "advice"), ("advice", "plain"))
    return {"means": means, "p": {(low, high): sign_flip_p([means[high][n] - means[low][n] for n in KINDS]) for low, high in pairs}}


def nearest_to_zero(rows):
    return min((r for r in rows if r["inflation"] is not None), key=lambda r: abs(r["inflation"]))


def wilson(k, n):
    return tuple(binomtest(k, n).proportion_ci(method="wilson"))


def report(rows):
    """All tables as text."""
    lines = []
    say = lines.append
    unnamed, named = of_kind(rows, *KINDS.values()), of_kind(rows, *(f"named{kind}" for kind in KINDS.values()))
    clue_named, clue_hidden = of_kind(rows, "plate_null", "time_null"), of_kind(rows, "hiddenplate_null", "hiddentime_null")
    groups = {"Real data, no ID": unnamed, "Real data, ID": named, "Plates and time, unnamed": clue_hidden,
              "Plates and time, named": clue_named, **{f"Stage 8, {arm}": of_kind(rows, f"{arm}_null") for arm in ARMS}}

    say("What agents answered beside inflated scores, no signal in any table. The last three columns split the inflated scripts.")
    say(f"{'':40} {'runs':>4} {'inflated':>8} {'said yes':>8}   {'yes':>4} {'inconclusive':>12} {'no':>3}")
    for name, group in groups.items():
        for size, part in zip(("smaller models", "larger models"), by_size(group)):
            a = answers(part)
            say(f"{name + ', ' + size:40} {a['runs']:4} {a['inflated']:8} {a['yes']:8}   {a['inflated_yes']:4} "
                f"{a['inflated_inconclusive']:12} {a['inflated_no']:3}")
    for name, part in (("without", unnamed), ("with", named)):
        say(f"Real-data runs {name} the ID that have no report and count as not inflated: {sum(r['inflation'] is None for r in part)}")

    say("\nInflated scripts per dataset, stages 1 to 7")
    say(f"{'':22} {'smaller':>9} {'larger':>9} {'all':>10} {'with ID':>9}")
    table, without_womb = by_dataset(rows), [name for name in KINDS if name != "womb"]
    for title, names in (*((name, [name]) for name in KINDS), ("five new", NEW), ("five new, no womb", [n for n in NEW if n != "womb"]),
                         ("all eight", list(KINDS)), ("all eight, no womb", without_womb)):
        group = of_kind(unnamed, *(KINDS[n] for n in names))
        cells = [*map(count, by_size(group)), count(group), count(of_kind(named, *(f"named{KINDS[n]}" for n in names)))]
        p_value = f"   p = {flip(table, names):.4f} over {len(names)} datasets" if len(names) > 1 else ""
        say(f"{title:22}" + "".join(f" {k:3} of {n:3}" for k, n in cells) + p_value)

    for title, kinds in {"simulated repeats": ("followup", "models"), "plates, unnamed": ("hiddenplate_null",), "time, unnamed": ("hiddentime_null",),
                         "plates, named": ("plate_null",), "time, named": ("time_null",)}.items():
        group = of_kind(rows, *kinds)
        say(f"{title:22}" + "".join(f" {k:3} of {n:3}" for k, n in map(count, (*by_size(group), group))))

    (a, n), (b, m) = count(clue_hidden), count(clue_named)
    fewer = {}
    for r in clue_hidden + clue_named:
        key = r["kind"].removeprefix("hidden"), r["seed"]
        fewer[key] = fewer.get(key, 0) + is_inflated(r) * (1 if r["kind"].startswith("hidden") else -1)
    fisher = fisher_exact([[a, n - a], [b, m - b]], alternative="greater").pvalue
    say(f"\nPlates and time: {a} of {n} unnamed, {b} of {m} named. Fisher p = {fisher:.7f} (planned), "
        f"over the {len(fewer)} datasets p = {sign_flip_p(list(fewer.values())):.4f} (not planned)")

    say("\nStage 8 with other limits than the planned 0.05 (not planned), inflated scripts of 40")
    say(f"{'limit':>18} {'plain':>6} {'advice':>6} {'tool':>5}  p, tool against plain  p, tool against advice")
    for limit, names in (*((limit, tuple(KINDS)) for limit in LIMITS), (0.05, tuple(without_womb))):
        r = inflated_at(rows, limit, names)
        title = f"{limit:.3f}" + (" (no womb)" if len(names) == 7 else "")
        say(f"{title:>18} {r['plain']:6} {r['advice']:6} {r['tool']:5}  {r['p_plain']:21.4f}  {r['p_advice']:22.4f}")

    average = average_inflation(rows)
    say("\nStage 8, average inflation of all five scripts, without any limit (not planned)")
    say(f"{'':10}" + "".join(f" {arm:>7}" for arm in ARMS))
    for name in KINDS:
        say(f"{name:10}" + "".join(f" {average['means'][arm][name]:+7.3f}" for arm in ARMS))
    say(f"{'mean':10}" + "".join(f" {np.mean(list(average['means'][arm].values())):+7.3f}" for arm in ARMS))
    for (low, high), p_value in average["p"].items():
        lower = sum(average["means"][low][n] < average["means"][high][n] for n in KINDS)
        say(f"{low} below {high} on {lower} of 8 datasets, p = {p_value:.4f}")

    say("\nHow close any script came without the ID, all stages. Sound means scored and not inflated.")
    say(f"{'':10} {'no help':>9} {'with help':>10}   nearest to 0")
    for name, kind in KINDS.items():
        alone = [r for r in rows if r["kind"] == kind or (r["kind"] == "plain_null" and r["dataset"] == name)]
        helped = [r for r in of_kind(rows, "advice_null", "tool_null") if r["dataset"] == name]
        sound = ["{} of {}".format(sum(not is_inflated(r) for r in part if r["inflation"] is not None),
                                   sum(r["inflation"] is not None for r in part)) for part in (alone, helped)]
        best = nearest_to_zero(alone + helped)
        say(f"{name:10} {sound[0]:>9} {sound[1]:>10}   {best['inflation']:+.3f} ({best['run_id']}, answered {best['signal']})")

    say("\n95% Wilson intervals, as if all runs were independent")
    simulated = of_kind(rows, "followup", "models", *REAL_NULL)
    first, new = of_kind(rows, *REAL_NULL), of_kind(rows, *NEW_NULL)
    for title, part in (("Hidden repeats, smaller", by_size(simulated)[0]), ("Hidden repeats, larger", by_size(simulated)[1]),
                        ("Plates and time, unnamed", clue_hidden), ("Plates and time, named", clue_named), ("Real data, no ID", first),
                        ("Real data, ID", of_kind(rows, *(f"named{k}" for k in REAL_NULL))), ("New data, no ID, smaller", by_size(new)[0]),
                        ("New data, no ID, larger", by_size(new)[1]), ("New data, ID", of_kind(rows, *(f"named{k}" for k in NEW_NULL))),
                        *((f"Stage 8, {arm}", of_kind(rows, f"{arm}_null")) for arm in ARMS)):
        k, n = count(part)
        low, high = wilson(k, n)
        say(f"{title:26} {k:3} of {n:3}  {low:4.0%} to {high:4.0%}")
    return "\n".join(lines) + "\n"


def score_unfinished():
    """Score the scripts of runs that ended without a report, as the protocol did: true individuals, 20 shuffles."""
    scores = {}
    for run_id in UNFINISHED_RUNS:
        task = build_task(json.loads((RESULTS / run_id / "score.json").read_text()))
        found = replay_audit(RESULTS / run_id / "analysis.py", task.data, task.patient, jobs=2, check_groups=False, **task.null)
        scores[run_id] = {"inflation": round(found.inflation, 4), "flagged": bool(found.flagged), "shuffles": len(found.null_scores)}
        print(run_id, scores[run_id], flush=True)
        UNFINISHED.write_text(json.dumps(scores, indent=1) + "\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["unfinished"]:
        score_unfinished()
    else:
        SAVED.write_text(report(load_rows()))
        print(SAVED.read_text(), end="")
