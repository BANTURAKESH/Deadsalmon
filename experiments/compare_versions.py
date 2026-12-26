"""Do two versions of the library guess the same groups and give the same audits? The page on validation uses results of several versions.

    python experiments/compare_versions.py FOLDER [WORKERS]

FOLDER is another version's `deadsalmon` folder, for example src/deadsalmon as it was in commit 575967e (version 0.0.1). Guesses are compared
on every table that the validation page uses, whole and with one row per individual. Audits are compared on the first tables of the kill test and
of the bioLeak comparison, and with the saved scores of the version that made those results. Needs the datasets.
"""

import csv
import importlib.util
import json
import sys
import tempfile
import warnings
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]

import compare_bioleak  # noqa: E402  first, because it limits the threads
import kill_test  # noqa: E402
import numpy as np  # noqa: E402
from agent_pilot import STAGE8_SEEDS  # noqa: E402
from agent_tasks import make_real_task, make_task  # noqa: E402
from compare_groups import SEEDS  # noqa: E402
from guessed_groups_fix import FIRST_SEED  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

import deadsalmon  # noqa: E402

AUDITED = 5


def load_version(folder):
    """Import a second copy of the library under another name."""
    folder = Path(folder).resolve()
    sys.dont_write_bytecode = True  # leave that folder as it is
    spec = importlib.util.spec_from_file_location("other_deadsalmon", folder / "__init__.py", submodule_search_locations=[str(folder)])
    module = sys.modules["other_deadsalmon"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def same_partition(first, second):
    """Whether two lists of group names join the same rows."""
    pairs = len(set(zip(first.tolist(), second.tolist())))
    return pairs == len(set(first.tolist())) == len(set(second.tolist()))


def guesses(folder, name, seed):
    """For the whole table and for one row per individual: same groups?, repeats seen by the other version, by this one."""
    other = load_version(folder)
    task = make_task(seed, patient_id="unlabelled") if name == "simulated" else make_real_task(seed, dataset=name)
    X = task.data.drop(columns=["sample_id", "outcome"]).to_numpy(float)
    order = np.random.default_rng(seed).permutation(len(X))
    single = X[order[np.unique(task.patient[order], return_index=True)[1]]]
    found = [(other.find_groups(table), deadsalmon.find_groups(table)) for table in (X, single)]
    return name, [(same_partition(old.groups, new.groups), bool(old.suspicious), bool(new.suspicious)) for old, new in found]


def audits(folder, seed):
    """The largest difference in any score between the versions, and between this version and the saved results."""
    warnings.simplefilter("ignore")
    versions, results = (load_version(folder), deadsalmon), []
    for version in versions:
        kill_test.audit = compare_bioleak.audit = version.audit
        rows = [kill_test.run_one("main", "", pipeline, null, seed, {}) for pipeline, null in kill_test.CRITERIA]
        with tempfile.TemporaryDirectory() as folder_:
            rows += [compare_bioleak.run(seed, name, Path(folder_)) for name in compare_bioleak.DATASETS]
        results.append(np.array([[row["real"], row["null_mean"], row["flagged"]] for row in rows], dtype=float))
    saved = [row for row in json.loads((ROOT / "results/kill_test.json").read_text())["rows"]
             if row["seed"] == seed and row["experiment"] == "main" and (row["pipeline"], row["null"]) in kill_test.CRITERIA]
    with open(ROOT / "results/compare_nullaudit.csv") as file:
        saved += [row | {"flagged": row["flagged"] == "True"} for row in csv.DictReader(file) if int(row["seed"]) == seed]
    saved = np.array([[row["real"], row["null_mean"], row["flagged"]] for row in saved], dtype=float)
    return len(saved), np.abs(results[0] - results[1]).max(), np.abs(results[1] - saved).max()


def main():
    folder, workers = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4
    print(f"version {getattr(load_version(folder), '__version__', '0.0.1')} against version {deadsalmon.__version__}")
    tables = {(name, seed) for name, seeds in SEEDS.items() for seed in seeds} | set(STAGE8_SEEDS.items())
    tables |= {(name, first + 100 * i) for name, first in FIRST_SEED.items() for i in range(2)}
    by_data = defaultdict(list)
    for name, found in Parallel(n_jobs=workers)(delayed(guesses)(folder, *table) for table in sorted(tables)):
        by_data[name].append(found)
    for name in SEEDS:
        for i, kind in enumerate(("whole tables", "one row per individual")):
            same, old, new = np.sum([found[i] for found in by_data[name]], axis=0)
            print(f"{name:10} {kind:23} same groups in {same:2} of {len(by_data[name]):2}, repeats seen in {old:2} before and {new:2} now")
    counts, versions, saved = zip(*Parallel(n_jobs=workers)(delayed(audits)(folder, 10_000 + i) for i in range(AUDITED)))
    print(f"{sum(counts)} audits of simulated data: scores differ by at most {max(versions):.1g} between the versions, "
          f"and by at most {max(saved):.1g} from the saved results")


if __name__ == "__main__":
    main()
