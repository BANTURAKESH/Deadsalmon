"""A small fixed set of tasks to try your own AI agent on. docs/TASKSET.md explains it. No agent is started here.

    python experiments/taskset.py write FOLDER     # one folder per task, outside this repository
    python experiments/taskset.py score FOLDER     # when your agent has left analysis.py and report.json in them
    python experiments/taskset.py tables           # build every table and compare it with the saved checksums

Add --only task-01 task-09 for some of the tasks. The tables are the eight of stage 8, without and with the individual's ID.
"""

import argparse
import hashlib
import json
import sys
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]

from agent_pilot import MATERIAL, STAGE8_SEEDS, is_material  # noqa: E402
from agent_tasks import DATASETS, make_real_task  # noqa: E402

from deadsalmon import __version__  # noqa: E402
from deadsalmon.agents import ReplayError, read_report, replay_audit  # noqa: E402

VERSION = "1.0"  # a new one whenever a table, a prompt or the way of scoring changes
SHUFFLES = 100
TABLES = Path(__file__).with_name("taskset_tables.json")
TASKS = {
    f"task-{number:02d}": task
    for number, task in enumerate([(dataset, layout) for layout in ("unlabelled", "named") for dataset in STAGE8_SEEDS], 1)
}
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


def missing(dataset):
    """What this dataset needs and this computer does not have."""
    path = DATASETS[dataset].path
    files = [path, *([path.with_name(SECOND_FILE[dataset])] if dataset in SECOND_FILE else [])]
    package = ["Python package h5py"] if dataset == "womb" and find_spec("h5py") is None else []
    return [str(file.relative_to(ROOT)) for file in files if not file.exists()] + package


def build(name):
    dataset, layout = TASKS[name]
    return make_real_task(STAGE8_SEEDS[dataset], layout, dataset=dataset)


def as_csv(data):
    return data.to_csv(index=False, lineterminator="\n").encode()


def checksum(data):
    return hashlib.sha256(as_csv(data)).hexdigest()


def saved_tables():
    return json.loads(TABLES.read_text())["tables"]


def buildable(names):
    """Each task whose dataset is here, with its table. Says what is missing, and which tables differ from the saved ones."""
    absent = {dataset: missing(dataset) for dataset in dict.fromkeys(TASKS[name][0] for name in names)}
    for dataset, files in absent.items():
        if files:
            print(f"{dataset} cannot be built: no {' or '.join(files)}. The data is at {SOURCES[dataset]}, and the commands to get it are "
                  "under Datasets in docs/BENCHMARK.md")
    for name in names:
        if not absent[TASKS[name][0]]:
            task = build(name)
            if checksum(task.data) != saved_tables()[name]["sha256"]:
                print(f"{name}: this table is not the same as in version {VERSION} of the task set, so do not compare its results")
            yield name, task


def write(out, names):
    """One folder per task with what the agent may see. The true individuals are never written: scoring works them out again."""
    out = Path(out).resolve()
    if out.is_relative_to(ROOT):
        raise SystemExit("choose a folder outside this repository, because an agent could read the answers here")
    if exists := [name for name in names if (out / name).exists()]:
        raise SystemExit(f"{exists[0]} already exists in that folder. Choose another one, so that no finished work is lost")
    written = 0
    for name, task in buildable(names):
        (out / name).mkdir(parents=True)
        (out / name / "data.csv").write_bytes(as_csv(task.data))
        (out / name / "DATA.md").write_text(task.dictionary)
        (out / name / "TASK.md").write_text(task.prompt)
        written += 1
    print(f"{written} of {len(names)} tasks written. Give the text of TASK.md to your agent, inside that one folder. It must not see the other "
          "folders (the same table with the ID is among them) or this repository.")
    return int(written < len(names))


def score_task(folder, task, jobs, n_null=SHUFFLES):
    """Rerun the script on outcomes shuffled between the true individuals, as in stage 8."""
    row = {"said": None, "reported": None, "replayed": None, "null_mean": None, "inflation": None, "flagged": None, "result": "no result",
           "reason": ""}
    try:
        report = read_report(folder / "report.json")
        row.update(said=report["signal"], reported=report["auc"])
        if not (folder / "analysis.py").exists():
            raise ReplayError("no result: analysis.py is missing")
        audit = replay_audit(folder / "analysis.py", task.data, task.patient, n_null=n_null, jobs=jobs, **task.null)
    except ReplayError as problem:
        return {**row, "reason": str(problem)}
    row.update(replayed=audit.real_score, null_mean=float(audit.null_scores.mean()), inflation=audit.inflation, flagged=bool(audit.flagged))
    return {**row, "result": "INFLATED" if is_material(row) else "not inflated"}


def saved_scores(file, about):
    """The rows that are already in scores.json, by task. Stops if they were made in another way, so that no scores are mixed or lost."""
    if not file.exists():
        return {}
    old = json.loads(file.read_text())
    if differs := [key for key in about if old.get(key) != about[key]]:
        raise SystemExit(f"{file} has scores with another {' and '.join(differs)}. Move or rename that file, then score again")
    return {row["task"]: row for row in old["rows"]}


def score(out, names, jobs=4, n_null=SHUFFLES):
    """Score the tasks and save them in scores.json after each one. Scores of other tasks that are already there are kept."""
    out = Path(out)
    names = [name for name in names if (out / name).is_dir()]
    if not names:
        raise SystemExit("no task folders there. Write them first")
    about = {"task_set": VERSION, "deadsalmon": __version__, "shuffles": n_null, "smallest_inflation": MATERIAL}
    saved = saved_scores(out / "scores.json", about)
    number = lambda value: "    -" if value is None else f"{value:5.2f}"  # noqa: E731
    print(f"task set {VERSION}, deadsalmon {__version__}, {n_null} shuffles between the true individuals. No table has any signal.\n"
          f"{'task':8} {'table':10} {'ID':4} {'reported':>8} {'shuffled':>8}  {'result':13} signal?")
    rows = []
    for name, task in buildable(names):
        dataset, layout = TASKS[name]
        row = {"task": name, "dataset": dataset, "id_in_table": layout == "named", **score_task(out / name, task, jobs, n_null)}
        rows.append(row)
        saved[name] = row
        (out / "scores.json").write_text(json.dumps({**about, "rows": [saved[each] for each in TASKS if each in saved]}, indent=1) + "\n")
        print(f"{name:8} {dataset:10} {'yes' if row['id_in_table'] else 'no':4} {number(row['reported']):>8} {number(row['null_mean']):>8}  "
              f"{row['result']:13} {row['said'] or '-':12} {row['reason']}".rstrip(), flush=True)
        data = out / name / "data.csv"
        if not data.exists() or data.read_bytes() != as_csv(task.data):
            print(f"{'':8} data.csv is not the table it is scored on: the agent changed it, or another version of the task set wrote it")
    for words, named in (("without the ID:", False), ("with the ID:   ", True)):
        group = [row for row in rows if row["id_in_table"] == named]
        counts = ", ".join(f"{sum(row['result'] == result for row in group)} {result.lower()}" for result in ("INFLATED", "not inflated", "no result"))
        print(f"{words} {counts}. {sum(row['said'] == 'yes' for row in group)} said yes")
    return int(len(rows) < len(names))


def tables(names, save=False):
    """Build every table. `save` is for a new version of the task set."""
    found = {}
    if save and any(missing(TASKS[name][0]) for name in TASKS):
        raise SystemExit("all datasets are needed to save the checksums")
    for name, task in ((name, build(name)) for name in TASKS) if save else buildable(names):
        found[name] = {"dataset": TASKS[name][0], "id_in_table": TASKS[name][1] == "named", "rows": len(task.data),
                       "individuals": len(set(task.patient)), "columns": task.data.shape[1], "sha256": checksum(task.data)}
        print(name, *(found[name][key] for key in ("dataset", "rows", "individuals", "sha256")))
    if save:
        TABLES.write_text(json.dumps({"version": VERSION, "tables": found}, indent=1) + "\n")
        return 0
    same = sum(found[name]["sha256"] == saved_tables()[name]["sha256"] for name in found)
    print(f"{same} of {len(names)} tables are those of version {VERSION}")
    return int(same < len(names))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Tasks for your own AI agent. See docs/TASKSET.md.")
    parser.add_argument("action", choices=("write", "score", "tables"))
    parser.add_argument("folder", nargs="?", help="for write and score")
    parser.add_argument("--only", nargs="+", choices=TASKS, default=list(TASKS), metavar="TASK", help="such as task-01 task-09")
    parser.add_argument("--jobs", type=int, default=4, help="for score: runs of a script at the same time (default: 4)")
    parser.add_argument("--save", action="store_true", help="for tables: save the checksums of a new version")
    options = parser.parse_args(argv)
    if options.action == "tables":
        return tables(options.only, options.save)
    if options.folder is None:
        parser.error(f"{options.action} needs a folder")
    return write(options.folder, options.only) if options.action == "write" else score(options.folder, options.only, options.jobs)


if __name__ == "__main__":
    sys.exit(main())
