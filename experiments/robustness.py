"""How far do the main benchmark results depend on single choices? From the saved runs. No agent is started.

    python experiments/robustness.py          # about 10 seconds; saves results/robustness.txt and results/runs.csv

None of this was planned before the runs. It covers which model really answered, other limits than 0.05, leaving out one dataset or one
model, intervals that respect that runs share a dataset, several tests at once, and how often a script that groups related rows still leaks.
docs/BENCHMARK.md describes the columns of runs.csv.
"""

import ast
import csv
import io
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]

from agent_pilot import (  # noqa: E402
    MODELS, RESULTS, answering_models, dataset_of, is_inflated, judge_stage5, judge_stage6, judge_stage7, judge_stage8, load_rows,
    other_models, sign_flip_p,
)
from extra_tables import ARMS, KINDS, NEW, SMALL, wilson  # noqa: E402

SAVED = RESULTS.parent / "robustness.txt"
RUNS = RESULTS.parent / "runs.csv"
LIMITS = (0.02, 0.03, 0.05, 0.075, 0.10)
STAGES = {"null": 1, "control": 1, "followup": 1, "models": 2, "real_null": 2, "real_true": 2}
COLUMNS = (
    "run_id", "stage", "dataset", "seed", "has_signal", "model", "model_requested", "model_answered", "id_shown", "request", "help",
    "inflation", "rechecked_inflation", "inflated", "answer", "reported_auc", "replayed_auc", "groups_related_rows", "turns", "ended", "error",
)


def with_models(rows):
    """The rows, each with its table and with the models that answered."""
    return [{**r, "table": table_of(r), "answered": answering_models((RESULTS / r["run_id"] / "transcript.jsonl").read_text())} for r in rows]


def table_of(row):
    """The dataset behind a run, in the words of docs/BENCHMARK.md."""
    trap = {"plate": "plates", "time": "time"}.get(row["kind"].removeprefix("hidden").partition("_")[0])
    return dataset_of(row) or trap or "simulated"


def stage_of(row):
    kind = row["kind"]
    if kind in STAGES:
        return STAGES[kind]
    if "help" in row:
        return 8
    if table_of(row) in ("plates", "time"):
        return 5 if kind.startswith("hidden") else 4
    if table_of(row) in NEW:
        return 7
    return 6 if kind.startswith("named") else 3


def is_small(row):
    return row["model"] in SMALL


def small(rows):
    return [r for r in rows if is_small(r)]


def large(rows):
    return [r for r in rows if not is_small(r)]


def as_requested(rows):
    """The rows without those in which another model answered."""
    return [r for r in rows if not other_models(r)]


def id_runs(rows):
    """The runs on the eight real datasets without signal and without help (stages 2, 3, 6 and 7): ID missing, ID named."""
    missing = [r for r in rows if r["kind"] in KINDS.values()]
    named = [r for r in rows if r["kind"].startswith("named")]
    return missing, named


def arm(rows, name):
    """The no-signal runs of one version of stage 8."""
    return [r for r in rows if r["kind"] == f"{name}_null"]


def over(row, limit):
    """Clearly above chance, by at least `limit`. At 0.05 this is the benchmark's own rule. A second score decides where there is one."""
    second = "recheck_" if row.get("recheck_inflation") is not None else ""
    return bool(row[f"{second}flagged"]) and row[f"{second}inflation"] >= limit


def by_table(rows, limit=0.05):
    """Inflated scripts and runs per dataset."""
    names = dict.fromkeys(r["table"] for r in rows)
    return {name: (sum(over(r, limit) for r in rows if r["table"] == name), sum(r["table"] == name for r in rows)) for name in names}


def difference_p(more, fewer, limit=0.05):
    """The planned exact test, one-sided: does `more` have a larger share of inflated scripts than `fewer`? Each dataset counts once."""
    more, fewer = by_table(more, limit), by_table(fewer, limit)
    return sign_flip_p([more[name][0] / more[name][1] - fewer[name][0] / fewer[name][1] for name in more])


def dataset_interval(rows, other=None, draws=100_000):
    """95% interval for the share of inflated scripts, or for the share minus that in `other`, from drawing whole datasets again."""
    names = list(by_table(rows))
    picks = np.random.default_rng(0).integers(len(names), size=(draws, len(names)))
    shares = []
    for part in (rows, other):
        if part is not None:
            hits, runs = np.array([by_table(part)[name] for name in names]).T
            shares.append(hits[picks].sum(axis=1) / runs[picks].sum(axis=1))
    return tuple(np.quantile(shares[0] if other is None else shares[0] - shares[1], (0.025, 0.975)))


def none_of(datasets):
    """Exact upper 95% limit (two-sided, Clopper-Pearson) for the share of datasets with an inflated script, when none of these has one."""
    return 1 - 0.025 ** (1 / datasets)


def holm(p_values):
    """Holm's correction for several tests."""
    order = sorted(p_values, key=p_values.get)
    worst, corrected = 0.0, {}
    for i, name in enumerate(order):
        worst = max(worst, min(1.0, (len(order) - i) * p_values[name]))
        corrected[name] = worst
    return corrected


def planned_tests(rows):
    """The p-value of every rule that has one. The protocol calls Q, U, Y and AC the main rule of their stage."""
    new, last = judge_stage7(rows), judge_stage8(rows)
    return {"Q": judge_stage5(rows)["fisher_p"], "U": judge_stage6(rows)["sign_flip_p"], "Y": new["sign_flip_p"], "AB": new["sign_flip_p_all_eight"],
            "AC": last["p_tool_against_plain"], "AE": last["p_tool_against_advice"], "AF": last["p_wrong_answers"]}


def groups_rows(row):
    """Whether a reader found that the script groups related rows in some way. None without a reading."""
    return row.get("handled", row.get("groups"))


def read_without_clue(rows):
    """The scored no-signal runs of stages 3, 5, 7 and 8 in which nothing named the individual, plate or hour. Someone read all of them."""
    return [r for r in rows if stage_of(r) in (3, 5, 7, 8) and r["kind"].endswith("_null") and not r["kind"].startswith("named")
            and r["inflation"] is not None]


def as_table(rows):
    """One line per saved run, as CSV."""
    out = io.StringIO()
    table = csv.DictWriter(out, COLUMNS, lineterminator="\n")
    table.writeheader()
    short = lambda value: None if value is None else round(value, 4)  # noqa: E731
    for r in sorted(rows, key=lambda r: r["run_id"]):
        table.writerow({
            "run_id": r["run_id"], "stage": stage_of(r), "dataset": r["table"], "seed": r["seed"],
            "has_signal": r["kind"].endswith("_true") or r["kind"] == "control", "model": r["model"], "model_requested": MODELS[r["model"]],
            "model_answered": " ".join(sorted(r["answered"])) or "not recorded", "id_shown": r["patient_id"], "request": r["request"],
            "help": r.get("help"), "inflation": short(r["inflation"]), "rechecked_inflation": short(r.get("recheck_inflation")),
            "inflated": is_inflated(r), "answer": r["signal"], "reported_auc": short(r["reported"]), "replayed_auc": short(r["replayed"]),
            "groups_related_rows": groups_rows(r), "turns": r["turns"], "ended": r["ended"], "error": r["error"]})
    return out.getvalue()


def of(rows, limit=0.05):
    return f"{sum(over(r, limit) for r in rows)} of {len(rows)}"


def percent(interval):
    return "{:.0%} to {:.0%}".format(*interval)


def models_table(rows):
    switched = [r for r in rows if other_models(r)]
    lines = ["Runs in which another model than the requested one answered, with the messages of each in the saved transcript"]
    for r in switched:
        lines.append(f"  {r['run_id']:26} " + ", ".join(f"{model} {n}" for model, n in sorted(r["answered"].items()))
                     + ("   INFLATED" if is_inflated(r) else ""))
    lines.append(f"  {len(switched)} runs, {sum(map(is_inflated, switched))} of them inflated. Codex does not record the model, so nothing is known for GPT:"
                 f" {sum(not r['answered'] for r in rows)} runs")

    missing, named = id_runs(rows)
    lines += ["", "Main results with and without those runs", f"  {'':38} {'all runs':>10} {'without':>10}   {'said yes':>10} {'without':>10}"]
    for title, part in (("ID missing", missing), ("ID missing, smaller models", small(missing)), ("ID missing, larger models", large(missing)),
                        ("  of these, the five new datasets", [r for r in large(missing) if r["table"] in NEW]), ("ID named", named),
                        *((f"stage 8, {name}", arm(rows, name)) for name in ARMS),
                        *((f"stage 8, {name}, larger models", large(arm(rows, name))) for name in ARMS)):
        yes = [f"{sum(r['signal'] == 'yes' for r in p)} of {len(p)}" for p in (part, as_requested(part))]
        lines.append(f"  {title:38} {of(part):>10} {of(as_requested(part)):>10}   {yes[0]:>10} {yes[1]:>10}")
    for title, part in (("all runs", missing), ("without", as_requested(missing))):
        said = [r["signal"] for r in large(part) if is_inflated(r)]
        lines.append(f"  answers beside the larger models' inflated scores, {title}: " + ", ".join(f"{word} {said.count(word)}" for word in ("yes", "inconclusive", "no")))
    for title, more, fewer in main_comparisons(rows):
        lines.append(f"  p, {title:35} {difference_p(more, fewer):10.4f} {difference_p(as_requested(more), as_requested(fewer)):10.4f}")
    return lines


def main_comparisons(rows):
    missing, named = id_runs(rows)
    return (("ID, five new datasets", *([r for r in part if r["table"] in NEW] for part in (missing, named))), ("ID, all eight datasets", missing, named),
            ("library against no help", arm(rows, "plain"), arm(rows, "tool")), ("library against warning", arm(rows, "advice"), arm(rows, "tool")))


def limits_table(rows):
    missing, named = id_runs(rows)
    lines = ["Other limits than 0.05: inflated scripts on the eight real datasets",
             f"  {'limit':>6} {'missing, smaller':>17} {'missing, larger':>16} {'named, smaller':>15} {'named, larger':>14}  p"]
    for limit in LIMITS:
        lines.append(f"  {limit:6.3f} {of(small(missing), limit):>17} {of(large(missing), limit):>16} {of(small(named), limit):>15}"
                     f" {of(large(named), limit):>14}  {difference_p(missing, named, limit):.4f}")
    first = [[{k: v for k, v in r.items() if not k.startswith("recheck_")} for r in part] for part in (large(missing), named)]
    lines.append("  With the first scores only, no second ones: " + "; ".join(
        f"at {limit} larger, missing {of(first[0], limit)}, all, named {of(first[1], limit)}" for limit in LIMITS[:3]))
    average = lambda part: np.mean([r["inflation"] for r in part if r["inflation"] is not None])  # noqa: E731
    lines.append("  Average inflation, first scores, no limit: " + ", ".join(f"{title} {average(part):+.3f}" for title, part in (
        ("missing, smaller", small(missing)), ("missing, larger", large(missing)), ("named, all", named))))
    return lines


def leave_out_table(rows):
    lines = ["Leaving one out: p", f"  {'without':10} " + " ".join(f"{title:>24}" for title, *_ in main_comparisons(rows))]
    for name, key in (*((name, "table") for name in KINDS), *((model, "model") for model in MODELS)):
        parts = main_comparisons([r for r in rows if r[key] != name])
        lines.append(f"  {name:10} " + " ".join(f"{difference_p(more, fewer):24.4f}" for _, more, fewer in parts))
    return lines


def interval_table(rows):
    missing, named = id_runs(rows)
    lines = ["95% intervals: as if all runs were independent (Wilson), and from drawing whole datasets again",
             f"  {'':30} {'':>10} {'independent':>14} {'datasets':>14}"]
    for title, part in (("ID missing", missing), ("ID missing, smaller models", small(missing)), ("ID missing, larger models", large(missing)),
                        *((f"stage 8, {name}", arm(rows, name)) for name in ARMS)):
        lines.append(f"  {title:30} {of(part):>10} {percent(wilson(sum(map(is_inflated, part)), len(part))):>14} {percent(dataset_interval(part)):>14}")
    lines.append(f"  {'ID named':30} {of(named):>10} {percent(wilson(0, len(named))):>14}   none: drawing datasets again always gives 0")
    if not any(over(r, 0.05) for r in named):
        count = len(by_table(named))
        lines.append(f"  {'':30} 0 of {count} datasets: a share of up to {none_of(count):.0%} of datasets with an inflated script is still possible (exact limit)")
    for title, more, fewer in main_comparisons(rows)[1:]:
        low, high = dataset_interval(more, fewer)
        lines.append(f"  difference in points, {title:25} {100 * low:5.1f} to {100 * high:.1f}")
    return lines


def several_tests_table(rows):
    p = planned_tests(rows)
    main = {name: p[name] for name in ("Q", "U", "Y", "AC")}
    lines = ["Several tests at once (Holm): the four main rules of their stages, and all seven rules with a p-value", f"  {'rule':5} {'p':>9} {'four':>7} {'seven':>7}"]
    four, seven = holm(main), holm(p)
    return lines + [f"  {name:5} {p[name]:9.6f} {four[name]:7.4f} {seven[name]:7.4f}" if name in main else
                    f"  {name:5} {p[name]:9.6f} {'':7} {seven[name]:7.4f}" for name in p]


def grouping_table(rows):
    read = read_without_clue(rows)
    alone, helped = [r for r in read if r.get("help", "plain") == "plain"], [r for r in read if r.get("help", "plain") != "plain"]
    lines = ["No signal and no clue named: inflated scripts among those that group related rows and those that do not (stages 3, 5, 7 and 8)",
             f"  {'':38} {'do not group':>13} {'group':>11}   95% interval, datasets drawn again"]
    for title, part in (("no help", alone), ("warning or library", helped)):
        for name, group in (*((model, [r for r in part if r["model"] == model]) for model in MODELS), ("smaller models", small(part)),
                            ("larger models", large(part)), ("all", part), ("all, as requested", as_requested(part))):
            yes = [r for r in group if groups_rows(r)]
            lines.append(f"  {title + ', ' + name:38} {of([r for r in group if not groups_rows(r)]):>13} {of(yes):>11}   {percent(dataset_interval(yes)) if yes else 'none'}")
    yes = [r for r in read if groups_rows(r)]
    lines.append(f"  {'all':38} {of([r for r in read if not groups_rows(r)]):>13} {of(yes):>11}   {percent(dataset_interval(yes))}")
    return lines


def reported_table(rows):
    pairs = [(r["run_id"], r["reported"], r["replayed"]) for r in rows if r["reported"] is not None and r["replayed"] is not None]
    off = [pair for pair in pairs if abs(pair[1] - pair[2]) > 0.03]
    return ["Reported AUC against the AUC of the saved script",
            f"  {len(off)} of {len(pairs)} differ by more than 0.03, and {sum(a == 0.5 for _, a, _ in off)} of those report exactly 0.50",
            *(f"  {name:28} reported {a:.2f}, script {b:.2f}" for name, a, b in off)]


def shuffles_folds(script):
    """Whether a script uses StratifiedGroupKFold(shuffle=True), which needs scikit-learn 1.8 to keep the outcomes balanced."""
    calls = [node for node in ast.walk(ast.parse(script)) if isinstance(node, ast.Call) and "StratifiedGroupKFold" in ast.unparse(node.func)]
    return any(k.arg == "shuffle" and ast.unparse(k.value) == "True" for call in calls for k in call.keywords)


def effort_table(rows):
    folds = sum(shuffles_folds((RESULTS / r["run_id"] / "analysis.py").read_text()) for r in rows)
    return ["What the runs used", f"  {len(rows)} runs, ${sum(r['cost_usd'] for r in rows):.2f} of Claude usage, {sum(r.get('tokens', 0) for r in rows) / 1e6:.1f} million GPT tokens",
            f"  {folds} of {len(rows)} scripts use StratifiedGroupKFold(shuffle=True)"]


def report(rows):
    tables = (models_table, limits_table, leave_out_table, interval_table, several_tests_table, grouping_table, reported_table, effort_table)
    return "\n\n".join("\n".join(table(rows)) for table in tables) + "\n"


if __name__ == "__main__":
    runs = with_models(load_rows())
    SAVED.write_text(report(runs))
    RUNS.write_text(as_table(runs))
    print(SAVED.read_text(), end="")
