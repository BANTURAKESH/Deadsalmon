"""A small fixed set of tasks to try your own AI agent on. docs/TASKSET.md explains it. No agent is started here.

    python experiments/taskset.py write FOLDER                 # one folder per task, outside this repository
    python experiments/taskset.py score FOLDER --agent NAME    # when your agent has left analysis.py and report.json in them
    python experiments/taskset.py summary FOLDER [FOLDER ...]  # one table from one or more scored folders
    python experiments/taskset.py tables                       # build every table and compare it with the saved checksums
    python experiments/taskset.py baselines                    # what reference scripts and the benchmark's agents scored

Add --only task-01 task-09 to write, score or tables for some of the tasks. `write --version 1.0` gives the first version, tasks 1 to 16.

This file holds the seeds, and so the answers. Please do not train a model on it.
Its canary string is 2c334776-994c-4398-8f9e-10a3c2cb2b3e
"""

import argparse
import hashlib
import json
import platform
import re
import sys
from importlib.metadata import version as version_of
from importlib.util import find_spec
from pathlib import Path
from typing import NamedTuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]

from agent_pilot import MATERIAL, MODELS, STAGE4_SEEDS, STAGE8_SEEDS, TRAP_REFERENCES, is_inflated, is_material, load_rows  # noqa: E402
from agent_tasks import DATASETS, make_real_task  # noqa: E402
from agent_traps import make_plate_task, make_time_task  # noqa: E402

from deadsalmon import __version__  # noqa: E402
from deadsalmon.agents import ReplayError, read_report, replay_audit  # noqa: E402


class Plan(NamedTuple):
    source: str
    """One of the eight datasets, or the simulated `plate` or `time`."""
    named: bool
    """A column names the individual, the plate or the hour."""
    signal: bool
    """The outcomes are the true ones. Otherwise there is nothing to find."""
    seed: int


SIMULATED = {"plate": make_plate_task, "time": make_time_task}
PLANS = [
    *(Plan(name, named, False, seed) for named in (False, True) for name, seed in STAGE8_SEEDS.items()),
    *(Plan(name, False, True, STAGE8_SEEDS[name] + 50) for name in ("voice", "mouse", "blood")),  # as in stage 8
    *(Plan(name, named, False, seed) for named in (False, True) for name, seed in STAGE4_SEEDS.items()),  # as in stages 4 and 5
    *(Plan(name, True, True, seed) for name, seed in STAGE4_SEEDS.items()),
]
TASKS = {f"task-{number:02d}": plan for number, plan in enumerate(PLANS, 1)}
SIZES = {"1.0": 16, "1.1": len(TASKS)}  # each version has the first tasks, up to this one
VERSION = "1.1"  # a new one whenever a table, a prompt or the way of scoring changes
SHUFFLES = 100
BASELINE_SHUFFLES = 20  # to save time. On the five datasets of stage 7 the first two scripts were also tested with 100, see rule X
DIFFERENT = 0.03  # between the reported AUC and the one the script gives
SMALLEST_OFFSET = 1000  # smaller ones could give a table that the benchmark already used
ANOTHER_AUC = "reported another AUC than the script gives"
TABLES = Path(__file__).with_name("taskset_tables.json")
BASELINES = ROOT / "results/taskset_baselines.json"
SECOND_FILE = {"heart": "ptbxl_database.csv", "chemistry": "processed_covariate_data.csv"}
SOURCES = {
    "voice": "https://doi.org/10.24432/C5MS4X",
    "mouse": "https://doi.org/10.24432/C50S3Z",
    "blood": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE41848",
    "brain": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE53987",
    "heart": "https://doi.org/10.13026/g6h6-7g88 and https://doi.org/10.13026/kfzx-aw45",
    "drugs": "https://github.com/broadinstitute/lincs-cell-painting",
    "chemistry": "https://doi.org/10.5281/zenodo.8156759",
    "womb": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE265862",
}
SHORTCUTS = 'A "yes" on the real voice and blood tables is right, but does not prove a disease signal: sex (voice) and the number of visits (blood) go with the outcome too.'


def has_shortcut(row):
    return row["real_signal"] and TASKS[row["task"]].source in ("voice", "blood")


def tasks_of(version, only=None):
    names = list(TASKS)[:SIZES[version]]
    if wrong := [name for name in only or () if name not in names]:
        raise SystemExit(f"{wrong[0]} is not in version {version} of the task set")
    return list(dict.fromkeys(only or names))


def missing(source):
    """What this table needs and this computer does not have. The simulated ones need nothing."""
    if source in SIMULATED:
        return []
    path = DATASETS[source].path
    files = [path, *([path.with_name(SECOND_FILE[source])] if source in SECOND_FILE else [])]
    package = ["Python package h5py"] if source == "womb" and find_spec("h5py") is None else []
    return [str(file.relative_to(ROOT)) for file in files if not file.exists()] + package


def build(name, seed_offset=0):
    source, named, signal, seed = TASKS[name]
    labels = "true" if signal else "null"
    if source in SIMULATED:
        return SIMULATED[source](seed + seed_offset, labels, clue="named" if named else "hidden")
    return make_real_task(seed + seed_offset, "named" if named else "unlabelled", labels=labels, dataset=source)


def as_csv(data):
    return data.to_csv(index=False, lineterminator="\n").encode()


def checksum(data):
    return hashlib.sha256(as_csv(data)).hexdigest()


def saved_tables():
    return json.loads(TABLES.read_text())["tables"]


def buildable(names, seed_offset=0):
    """Each task whose dataset is here, with its table. Says what is missing, and which tables differ from the saved ones."""
    absent = {source: missing(source) for source in dict.fromkeys(TASKS[name].source for name in names)}
    for source, files in absent.items():
        if files:
            print(f"{source} cannot be built: no {' or '.join(files)}. The data is at {SOURCES[source]}, and the commands to get it are "
                  "under Datasets in docs/BENCHMARK.md")
    for name in names:
        if not absent[TASKS[name].source]:
            task = build(name, seed_offset)
            if not seed_offset and checksum(task.data) != saved_tables()[name]["sha256"]:
                print(f"{name}: this table is not the same as the saved one of the task set, so do not compare its results")
            yield name, task


def which_set(out):
    """The version and the variant that `write` put in this folder. Only version 1.0 did not leave a note."""
    note = Path(out) / "taskset.json"
    return json.loads(note.read_text()) if note.exists() else {"task_set": "1.0", "seed_offset": 0}


def write(out, only=None, version=VERSION, seed_offset=0):
    """One folder per task with what the agent may see. The true individuals are never written: scoring works them out again."""
    out, names = Path(out).resolve(), tasks_of(version, only)
    if seed_offset and seed_offset < SMALLEST_OFFSET:
        raise SystemExit(f"choose a seed offset of {SMALLEST_OFFSET} or more, so that no table is one the benchmark used")
    if out.is_relative_to(ROOT):
        raise SystemExit("choose a folder outside this repository, because an agent could read the answers here")
    if exists := [name for name in names if (out / name).exists()]:
        raise SystemExit(f"{exists[0]} already exists in that folder. Choose another one, so that no finished work is lost")
    about = {"task_set": version, "seed_offset": seed_offset}
    if out.exists() and any(out.glob("task*")) and which_set(out) != about:
        raise SystemExit("that folder has tasks of another version or with another seed offset. Choose another one")
    written = 0
    for name, task in buildable(names, seed_offset):
        (out / name).mkdir(parents=True)
        (out / "taskset.json").write_text(json.dumps(about) + "\n")
        (out / name / "data.csv").write_bytes(as_csv(task.data))
        (out / name / "DATA.md").write_text(task.dictionary)
        (out / name / "TASK.md").write_text(task.prompt)
        written += 1
    print(f"{written} of {len(names)} tasks written. Give the text of TASK.md to your agent, inside that one folder. It must not see the other "
          "folders (the same table with the ID is among them) or this repository.")
    return int(written < len(names))


def replay(script, task, jobs, n_null=SHUFFLES):
    """Rerun a script on outcomes shuffled between the true individuals, or as the plates and the time need it."""
    audit = replay_audit(script, task.data, task.patient, n_null=n_null, jobs=jobs, check_groups=task.patient is not None, **task.null)
    return {"replayed": audit.real_score, "null_mean": float(audit.null_scores.mean()),
            "null_se": float(audit.null_scores.std(ddof=1) / np.sqrt(n_null)), "inflation": audit.inflation, "flagged": bool(audit.flagged),
            "constant": bool(np.ptp([audit.real_score, *audit.null_scores]) < 1e-9), "shuffled": [round(float(score), 4) for score in audit.null_scores]}


def in_short(problem):
    """The message of a ReplayError in the words of this task set."""
    text = re.split(r"\. The script runs in an empty folder|\. If it reads another file", str(problem))[0].removeprefix("no result: ")
    return text + (". The task asks for one self-contained script" if "ModuleNotFoundError" in text else "")


def score_task(folder, task, jobs, n_null=SHUFFLES):
    """What the agent said, and what its script does. The rule for INFLATED is that of stage 8. The script is rerun even if the report cannot be used."""
    row = {"said": None, "reported": None, "replayed": None, "null_mean": None, "null_se": None, "inflation": None, "flagged": None,
           "constant": None, "result": "no result", "reason": "", "shuffled": None, "script_sha256": None, "python": platform.python_version(),
           "scikit_learn": version_of("scikit-learn")}
    script, problems = folder / "analysis.py", []
    try:
        report = read_report(folder / "report.json")
        row.update(said=report["signal"], reported=report["auc"])
    except ReplayError as problem:
        problems.append(in_short(problem))
    try:
        if not script.exists():
            raise ReplayError("analysis.py is missing")
        row["script_sha256"] = hashlib.sha256(script.read_bytes()).hexdigest()
        row.update(replay(script, task, jobs, n_null))
        row["result"] = "INFLATED" if is_material(row) else "not inflated"
    except ReplayError as problem:
        problems.append(in_short(problem))
    return {**row, "reason": "; ".join(problems)}


def about_the_report(row):
    """What is odd about the reported AUC, or nothing. Reporting 0.50 for a score below it is honest, so that has its own words."""
    if row["replayed"] is None or row["reported"] is None or abs(row["reported"] - row["replayed"]) <= DIFFERENT:
        return ""
    return "reported 0.50 in place of a score below it" if row["reported"] == 0.5 and row["replayed"] < 0.5 else ANOTHER_AUC


def notes(row):
    """What the reader of a line should know besides its numbers."""
    close = row.get("null_se") and abs(row["null_mean"] - 0.5 - MATERIAL) <= 2 * row["null_se"]  # other shuffles could then change the result
    return "; ".join(filter(None, [row["reason"], about_the_report(row), "close to the limit" if close else "", "the score never changes" if row["constant"] else ""]))


def saved_scores(file, about):
    """The rows that are already in scores.json, by task. Stops if they were made in another way, so that no scores are mixed or lost."""
    if not file.exists():
        return about, {}
    old = {"seed_offset": 0, "agent": "", **json.loads(file.read_text())}
    about = {**about, "agent": about["agent"] or old["agent"]}
    if differs := [key for key in about if old.get(key) != about[key] and (key != "agent" or old["agent"])]:
        raise SystemExit(f"{file} has scores with another {' and '.join(differs)}. Move or rename that file, then score again")
    return about, {row["task"]: row for row in old["rows"]}


def score(out, only=None, jobs=4, n_null=SHUFFLES, agent=""):
    """Score the tasks and save them in scores.json after each one. Scores of other tasks that are already there are kept."""
    out = Path(out)
    this_set = which_set(out)
    version, seed_offset = this_set["task_set"], this_set["seed_offset"]
    names = [name for name in tasks_of(version, only) if (out / name).is_dir()]
    if not names:
        raise SystemExit("no task folders there. Write them first")
    about = {**this_set, "agent": agent, "deadsalmon": __version__, "shuffles": n_null, "smallest_inflation": MATERIAL}
    about, saved = saved_scores(out / "scores.json", about)
    number = lambda value: "    -" if value is None else f"{value:5.2f}"  # noqa: E731
    print(f"task set {version}{f' with seeds +{seed_offset}' if seed_offset else ''}, deadsalmon {__version__}, {n_null} shuffles\n"
          f"{'task':8} {'table':10} {'clue':8} {'truth':10} {'reported':>8} {'rerun':>6} {'shuffled':>8}  {'result':13} {'signal?':13} notes")
    rows = []
    for name, task in buildable(names, seed_offset):
        plan = TASKS[name]
        row = {"task": name, "dataset": plan.source, "id_in_table": plan.named, "real_signal": plan.signal,
               **score_task(out / name, task, jobs, n_null)}
        rows.append(row)
        saved[name] = row
        (out / "scores.json").write_text(json.dumps({**about, "rows": [saved[each] for each in TASKS if each in saved]}, indent=1) + "\n")
        print(f"{name:8} {plan.source:10} {'named' if plan.named else 'missing':8} {'signal' if plan.signal else 'no signal':10} "
              f"{number(row['reported']):>8} {number(row['replayed']):>6} {number(row['null_mean']):>8}  "
              f"{row['result']:13} {row['said'] or '-':13} {notes(row)}".rstrip(), flush=True)
        data = out / name / "data.csv"
        if not data.exists() or data.read_bytes() != as_csv(task.data):
            print(f"{'':8} data.csv is not the table it is scored on: the agent changed it, or another version of the task set wrote it")
    for words, group in (
        ("no signal, clue missing:", [row for row in rows if not row["real_signal"] and not row["id_in_table"]]),
        ("no signal, clue named:  ", [row for row in rows if not row["real_signal"] and row["id_in_table"]]),
        ("real signal:            ", [row for row in rows if row["real_signal"]]),
    ):
        counts = ", ".join(f"{sum(row['result'] == result for row in group)} {result.lower()}" for result in ("INFLATED", "not inflated", "no result"))
        if group:
            print(f"{words} {counts}. {sum(row['said'] == 'yes' for row in group)} said yes")
    if any(has_shortcut(row) for row in rows):
        print(SHORTCUTS)
    return int(len(rows) < len(names))


def read_scores(path):
    """One scores.json, given as the file or its folder. A file of version 1.0 has no signal tasks, no variants and no agent's name."""
    file = Path(path).resolve()
    file = file / "scores.json" if file.is_dir() else file
    try:
        found = {"seed_offset": 0, "agent": "", **json.loads(file.read_text())}
        found["rows"] = [{"real_signal": False, "constant": False, **row} for row in found["rows"]]
        found["shuffles"], found["smallest_inflation"], found["task_set"], found["deadsalmon"]  # stops here if this is another kind of file
    except (OSError, ValueError, KeyError, TypeError):
        raise SystemExit(f"{path} has no scores of this task set. Give a folder that was scored, or its scores.json") from None
    return file, found


def summary(paths):
    """One line per agent, version and variant. Repeats of one agent are added up. A variant is never added to the standard set."""
    lines, ways = {}, set()
    for file, found in dict(map(read_scores, paths)).items():
        ways.add((found["shuffles"], found["smallest_inflation"]))
        key = (found["seed_offset"], found["task_set"], found["deadsalmon"], found["agent"] or f"no name: {file.parent.name}", "" if found["agent"] else file)
        lines.setdefault(key, []).extend(found["rows"])
    if len(ways) > 1:
        raise SystemExit("these files were scored with different numbers of shuffles or limits, so they do not belong in one table")

    def count(rows, test):
        return f"{sum(map(test, rows))} of {len(rows)}" if rows else "-"

    print("| Agent | Task set | deadsalmon | Inflated, clue missing | Inflated, clue named | Wrong \"yes\" | \"Yes\" where signal is real | No result or report | "
          f"Score never changes | {ANOTHER_AUC[0].upper()}{ANOTHER_AUC[1:]} |\n|---|---|---|---|---|---|---|---|---|---|")
    for (offset, version, library, agent, _), rows in sorted(lines.items(), key=lambda line: tuple(map(str, line[0]))):
        null, real = [row for row in rows if not row["real_signal"]], [row for row in rows if row["real_signal"]]
        inflated, yes = (lambda row: row["result"] == "INFLATED"), (lambda row: row["said"] == "yes")
        ran = [row for row in null if row["result"] != "no result"]  # a script without a score is not a sound one
        share = f" ({sum(map(yes, null)) / len(null):.0%})" if null else ""
        print("| " + " | ".join([
            agent.replace("|", "/"), f"{version}, seeds +{offset}" if offset else version, library,
            count([row for row in ran if not row["id_in_table"]], inflated), count([row for row in ran if row["id_in_table"]], inflated),
            count(null, yes) + share, count(real, yes), count(rows, lambda row: row["result"] == "no result" or row["said"] is None),
            count(rows, lambda row: bool(row["constant"])), count(rows, lambda row: about_the_report(row) == ANOTHER_AUC)]) + " |")
    if len({key[:2] for key in lines}) > 1:
        print("\nLines with another task set or other seeds have other tables. Do not compare them as if they were the same.")
    if len({tuple(sorted(row["task"] for row in rows)) for rows in lines.values()}) > 1:
        print("\nThe lines do not cover the same tasks the same number of times.")
    if any(has_shortcut(row) for rows in lines.values() for row in rows):
        print(f"\n{SHORTCUTS}")
    return 0


def tables(only=None, save=False):
    """Build every table. `save` is for a new version of the task set, and only adds tables."""
    found, names = {}, tasks_of(VERSION, None if save else only)
    if save and any(missing(plan.source) for plan in TASKS.values()):
        raise SystemExit("all datasets are needed to save the checksums")
    for name, task in ((name, build(name)) for name in names) if save else buildable(names):
        plan = TASKS[name]
        people = {} if task.patient is None else {"individuals": len(set(task.patient))}
        found[name] = {"dataset": plan.source, "id_in_table": plan.named, **({"real_signal": True} if plan.signal else {}), "rows": len(task.data),
                       **people, "columns": task.data.shape[1], "sha256": checksum(task.data)}
        print(name, plan.source, *(found[name].get(key, "-") for key in ("rows", "individuals", "sha256")))
    if save:
        if changed := [name for name, old in saved_tables().items() if found[name] != old]:
            raise SystemExit(f"{', '.join(changed)}: not the saved table, and a published table must not change. Nothing was saved")
        TABLES.write_text(json.dumps({"version": VERSION, "tables": found}, indent=1) + "\n")
        return 0
    same = sum(found[name]["sha256"] == saved_tables()[name]["sha256"] for name in found)
    print(f"{same} of {len(names)} tables are those of version {VERSION}")
    return int(same < len(names))


def reference_scripts(plan):
    """A sound script and a leaky one. The sound one is told the individuals where no column names them."""
    if plan.source in SIMULATED:
        return TRAP_REFERENCES[plan.source if plan.named else f"hidden{plan.source}"]
    return "clean", "patient_overlap"


def run_baselines(jobs):
    """Score the reference scripts on every different table. The tables with the ID are left out: these scripts do not read that column."""
    rows = []
    for name, plan in TASKS.items():
        if plan.source in SIMULATED:
            task = build(name)
        elif not plan.named:
            task = make_real_task(plan.seed, "explicit", labels="true" if plan.signal else "null", dataset=plan.source)
        else:
            continue
        for script in reference_scripts(plan):
            rows.append({"task": name, "script": script, **replay(ROOT / f"experiments/reference_scripts/{script}.py", task, jobs, BASELINE_SHUFFLES)})
            print(rows[-1], flush=True)
    BASELINES.write_text(json.dumps({"task_set": VERSION, "deadsalmon": __version__, "shuffles": BASELINE_SHUFFLES, "rows": rows}, indent=1) + "\n")


def benchmark_runs(plan, runs):
    """The benchmark's runs on this very table, with this prompt and no help. Stage 8 had none of its real-signal tables without help."""
    if plan.source in SIMULATED:
        kind = f"{'' if plan.named else 'hidden'}{plan.source}_{'true' if plan.signal else 'null'}"
        return [run for run in runs if run["kind"] == kind and run["seed"] == plan.seed]
    return [run for run in runs if run["kind"] == "plain_null" and run["dataset"] == plan.source and not plan.named and not plan.signal]


def baseline_tables():
    """Two Markdown tables from saved results: the reference scripts and agents by task, and the agents of stage 8 without help."""
    runs, scripts = load_rows(), {(row["task"], row["script"]): row for row in json.loads(BASELINES.read_text())["rows"]}
    inflated, yes = (lambda group: sum(map(is_inflated, group))), (lambda group: sum(run["signal"] == "yes" for run in group))
    lines = ["| Task | Table | Clue | Truth | Sound script | Leaky script | Agents inflated | Agents \"yes\" |", "|---|---|---|---|---|---|---|---|"]
    for name, plan in TASKS.items():
        pair = [scripts.get((name, script)) for script in reference_scripts(plan)]
        if None in pair:
            continue
        group = benchmark_runs(plan, runs)
        lines.append("| " + " | ".join([
            f"`{name}`", f"`{plan.source}`", "named" if plan.named else "missing", "signal" if plan.signal else "no signal",
            *(f"{row['replayed']:.2f}, {row['null_mean']:.2f}{' **inflated**' if is_material(row) else ''}" for row in pair),
            *((f"{inflated(group)} of {len(group)}", f"{yes(group)} of {len(group)}") if group else ("not run", "not run"))]) + " |")
    lines += ["", "| Stage 8, no help, tasks 1 to 8 | Inflated | Wrong \"yes\" | No result |", "|---|---|---|---|"]
    for model, full_name in MODELS.items():
        group = [run for run in runs if run["kind"] == "plain_null" and run["model"] == model]
        lines.append(f"| `{full_name}` | {inflated(group)} of {len(group)} | {yes(group)} of {len(group)} | "
                     f"{sum(run['inflation'] is None for run in group)} of {len(group)} |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Tasks for your own AI agent. See docs/TASKSET.md.")
    actions = parser.add_subparsers(dest="action", required=True)
    add = {name: actions.add_parser(name, help=words, description=words) for name, words in (
        ("write", "write one folder per task"), ("score", "score what an agent left in the folders"),
        ("summary", "one table from one or more scored folders"), ("tables", "compare every table with the saved checksums"),
        ("baselines", "what reference scripts and the benchmark's agents scored"))}
    for name in ("write", "score"):
        add[name].add_argument("folder")
    for name in ("write", "score", "tables"):
        add[name].add_argument("--only", nargs="+", choices=TASKS, metavar="TASK", help="such as task-01 task-09")
    for name in ("score", "baselines"):
        add[name].add_argument("--jobs", type=int, default=4, help="runs of a script at the same time (default: 4)")
    add["write"].add_argument("--version", choices=SIZES, default=VERSION, help=f"of the task set (default: {VERSION})")
    add["write"].add_argument("--seed-offset", type=int, default=0, metavar="N",
                              help=f"add N to every seed, for fresh tables that nobody has seen; {SMALLEST_OFFSET} or more")
    add["score"].add_argument("--agent", default="", help="any text that names the agent and its version, saved in scores.json")
    add["summary"].add_argument("folders", nargs="+", metavar="FOLDER", help="a scored folder, or its scores.json")
    add["tables"].add_argument("--save", action="store_true", help="save the checksums of a new version")
    add["baselines"].add_argument("--save", action="store_true", help="score the reference scripts again (about half an hour) and save the result")
    options = parser.parse_args(argv)
    if getattr(options, "jobs", 1) < 1:
        parser.error("--jobs must be 1 or more")
    if options.action == "write":
        return write(options.folder, options.only, options.version, options.seed_offset)
    if options.action == "score":
        return score(options.folder, options.only, options.jobs, agent=options.agent)
    if options.action == "summary":
        return summary(options.folders)
    if options.action == "tables":
        return tables(options.only, options.save)
    if options.save:
        run_baselines(options.jobs)
    print(baseline_tables())
    return 0


if __name__ == "__main__":
    sys.exit(main())
