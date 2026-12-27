"""How sure is each verdict of stage 8? Reruns its saved scripts on 100 new shuffles and saves the average and its standard error. Starts no agent.

    python experiments/stage8_errors.py          # several hours, with 6 scripts at a time; needs the datasets and the sandbox

Not planned before stage 8. The verdicts of stage 8 stay as they are: this only shows how much they depend on which shuffles were drawn.
It covers the 120 scripts on data without signal. Rule AC, that agents with the library have fewer inflated scripts than without help, is tested again on the new averages, and so is AE, the same against the warning.
Most scripts of agents with the library import it. Start this with a Python that has the version they had, 0.0.1 (commit 575967e), as docs/BENCHMARK.md
describes under "Run". The audit itself uses the version in this folder.
Stopped runs go on where they were: each finished script is one line of results/stage8_errors.csv.
"""

import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]

from agent_pilot import RESULTS, build_task, dataset_of, sign_flip_p  # noqa: E402

from deadsalmon.agents import ReplayError, replay_audit  # noqa: E402

SAVED, SUMMARY = ROOT / "results/stage8_errors.csv", ROOT / "results/stage8_errors.txt"
FIELDS = ["run_id", "version", "dataset", "saved_inflation", "new_inflation", "standard_error", "flagged", "problem"]
SEED, SHUFFLES, LIMIT = 8_000, 100, 0.05
OTHER_LIMITS, DRAWS = (0.03, 0.04, 0.045), 20_000
RAN_WITH = (  # of the saved scores. Change it if they are ever made again
    f"Run with seed {SEED}, Python 3.14.6 and scikit-learn 1.9.0. The scripts found deadsalmon 0.0.1, and the audit was version 0.3.0 before its release. "
    "This line was added afterwards.")


def runs():
    """The scripts of stage 8 on data without signal."""
    saved = [json.loads(path.read_text()) for path in sorted(RESULTS.glob("*/score.json"))]
    return [r for r in saved if r["run_id"].partition("-")[0] in ("plain", "advice", "tool") and r["kind"].endswith("null") and r["inflation"] is not None]


def library_of_scripts():
    """The version of `deadsalmon` that a script finds when this Python runs it."""
    code = "import deadsalmon; print(getattr(deadsalmon, '__version__', '0.0.1'))"
    found = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    return found.stdout.strip() if found.returncode == 0 else "none"


def check_library():
    if (found := library_of_scripts()) != "0.0.1":
        raise SystemExit(f"The agents had deadsalmon 0.0.1, but their scripts would find: {found}. See \"Run\" in docs/BENCHMARK.md.")


def again(run):
    """One script on new shuffles."""
    task = build_task(run)
    row = {"run_id": run["run_id"], "version": run["run_id"].partition("-")[0], "dataset": dataset_of(run), "saved_inflation": run["inflation"]}
    try:
        audit = replay_audit(RESULTS / run["run_id"] / "analysis.py", task.data, task.patient, jobs=1, seed=SEED, n_null=SHUFFLES, check_groups=False,
                             timeout=900, **task.null)
    except ReplayError as problem:
        return {**row, "problem": str(problem)[:200].replace("\n", " ")}
    return {**row, "new_inflation": round(audit.inflation, 5), "standard_error": round(float(audit.null_scores.std(ddof=1)) / SHUFFLES ** 0.5, 5),
            "flagged": audit.flagged}


def inflated(row, limit=LIMIT):
    return row["flagged"] == "True" and float(row["new_inflation"]) >= limit


def compare(rows, counts, other="plain"):
    """One-sided p that fewer scripts are inflated with the library than in another version. Against `plain` this is the test of rule AC, against `advice` of AE."""
    names = sorted({row["dataset"] for row in rows})
    return sign_flip_p([sum(int(c) for row, c in zip(rows, counts) if row["dataset"] == name and row["version"] == other)
                        - sum(int(c) for row, c in zip(rows, counts) if row["dataset"] == name and row["version"] == "tool") for name in names])


def share(found):
    return f"{np.mean(found):.2%}"


def share_of_draws(rows, averages, errors, together):
    """How often p stays below 0.05 when the averages are drawn again from their standard errors, each script by itself or each dataset as a whole."""
    names, place = np.unique([row["dataset"] for row in rows], return_inverse=True)
    sign = np.array([{"plain": 1, "tool": -1}.get(row["version"], 0) for row in rows])
    p, below, rng = {}, [], np.random.default_rng(0)
    for _ in range(DRAWS):
        shift = rng.normal(size=len(names))[place] if together else rng.normal(size=len(rows))
        leads = tuple(np.bincount(place, sign * (averages + shift * errors >= LIMIT)))
        if leads not in p:
            p[leads] = sign_flip_p(leads)
        below.append(p[leads] < 0.05)
    return share(below)


def movement(rows, change, errors):
    """How far the scripts on each dataset moved on average, in standard errors of a difference between two averages."""
    lines = []
    for name in sorted({row["dataset"] for row in rows}):
        here = np.array([row["dataset"] == name for row in rows])
        lines.append(f"{name} {np.mean(change[here] / (errors[here] * 2 ** 0.5)):+.1f} ({sum(change[here] > 0)} of {sum(here)} rose)")
    return ", ".join(lines)


def report(rows):
    ran, failed = [row for row in rows if not row["problem"]], [row for row in rows if row["problem"]]
    errors = np.array([float(row["standard_error"]) for row in ran])
    new, old = np.array([float(row["new_inflation"]) for row in ran]), np.array([float(row["saved_inflation"]) for row in ran])
    lines = [RAN_WITH, f"{len(ran)} of {len(rows)} scripts ran again on {SHUFFLES} new shuffles.",
             f"Standard error of the average: median {np.median(errors):.4f}, largest {errors.max():.4f}.",
             f"Change of the average: median {np.median(np.abs(new - old)):.4f}, largest {np.abs(new - old).max():.4f}.",
             f"Average change per dataset, in standard errors of the difference: {movement(ran, new - old, errors)}."]
    for version in ("plain", "advice", "tool"):
        part = [row for row in ran if row["version"] == version]
        lines.append(f"{version:7} inflated again {sum(map(inflated, part)):2} of {len(part)}, by the saved average {sum(float(row['saved_inflation']) >= LIMIT for row in part):2}")
    crossed = [row for row, before, now in zip(ran, old, new) if (before >= LIMIT) != (now >= LIMIT)]
    lines += [f"On the other side of {LIMIT} now: {len(crossed)}"] + [f"  {row['run_id']}: {float(row['saved_inflation']):+.4f} before, {float(row['new_inflation']):+.4f} now, standard error {float(row['standard_error']):.4f}" for row in crossed]
    if failed:
        return "\n".join([*lines, "Failed:", *(f"  {row['run_id']}: {row['problem']}" for row in failed),
                          f"Rule AC is not tested again, because {len(failed)} scripts are missing."]) + "\n"
    both = (new + old) / 2
    for title, hits in (("Planned shuffles", old >= LIMIT), ("New shuffles", [inflated(row) for row in ran]), ("Average of both sets of shuffles", both >= LIMIT)):
        counts = ", ".join(f"{version} {sum(hit for row, hit in zip(ran, hits) if row['version'] == version)}" for version in ("plain", "advice", "tool"))
        lines.append(f"{title}: {counts} inflated, one-sided p = {compare(ran, hits):.4f} against no help, {compare(ran, hits, 'advice'):.4f} against the warning")
    lines.append("On the new shuffles, one-sided p against no help at other limits: "
                 + ", ".join(f"{compare(ran, [inflated(row, limit) for row in ran]):.4f} at {limit}" for limit in OTHER_LIMITS))
    for how, together in (("when each script shifts by itself", False), ("when the scripts on one dataset shift together", True)):
        found = ", ".join(f"{share_of_draws(ran, averages, error, together)} around {title}" for title, averages, error in (
            ("the planned averages", old, errors), ("the new ones", new, errors), ("the average of both, with its smaller error", both, errors / 2 ** 0.5)))
        lines.append(f"Averages drawn again {DRAWS:,} times from their standard errors, {how}: p against no help is below 0.05 in {found}.")
    return "\n".join(lines) + "\n"


def main():
    done = {row["run_id"] for row in csv.DictReader(SAVED.open())} if SAVED.exists() else set()
    if any(run["run_id"] not in done for run in runs()):
        check_library()
    with SAVED.open("a", newline="") as file, ProcessPoolExecutor(6) as pool:
        writer = csv.DictWriter(file, FIELDS, restval="")
        if not done:
            writer.writeheader()
        waiting = [pool.submit(again, run) for run in runs() if run["run_id"] not in done]
        for number, finished in enumerate(as_completed(waiting), 1):
            writer.writerow(finished.result())
            file.flush()
            print(f"{number} of {len(waiting)}", flush=True)
    text = report(list(csv.DictReader(SAVED.open())))
    SUMMARY.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
