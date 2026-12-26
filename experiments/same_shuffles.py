"""Does this version of the library move the labels exactly as the version that scored the benchmark?

    python experiments/same_shuffles.py          # compare with the saved fingerprints
    PYTHONPATH=FOLDER python experiments/same_shuffles.py save     # with version 0.0.1 (commit 575967e, src/) in FOLDER

A fingerprint is a hash of the first 20 shuffles of one benchmark table. Needs the datasets and the saved runs.
"""

import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))  # last, so that another version on PYTHONPATH comes first

import deadsalmon  # noqa: E402  before agent_pilot, which would load the version in this folder

sys.path.insert(0, str(ROOT / "experiments"))
SAVED = ROOT / "results/shuffle_fingerprints.json"


def fingerprint(run_id):
    from agent_pilot import RESULTS, build_task

    task = build_task(json.loads((RESULTS / run_id / "score.json").read_text()))
    rules = {"groups": task.patient, **task.null}
    rng, moved = np.random.default_rng(0), hashlib.sha256()
    for _ in range(20):
        labels = deadsalmon.shuffle_labels(task.data["outcome"].to_numpy(), rng, **rules)
        moved.update(np.asarray(labels, dtype=float).tobytes())
    table = hashlib.sha256(task.data.to_csv(index=False).encode()).hexdigest()
    return table[:16], moved.hexdigest()[:16]


def main():
    runs = sorted(path.parent.name for path in (ROOT / "results/agents").glob("*/score.json"))
    with ProcessPoolExecutor(6) as pool:
        found = dict(pool.map(fingerprint, runs, chunksize=8))
    print(f"library: {getattr(deadsalmon, '__version__', '0.0.1')}")
    if "save" in sys.argv:
        assert not hasattr(deadsalmon, "__version__"), "only version 0.0.1 may save"
        SAVED.write_text(json.dumps(found, indent=1, sort_keys=True) + "\n")
    saved = json.loads(SAVED.read_text())
    same = sum(saved.get(table) == moved for table, moved in found.items())
    print(f"{same} of {len(found)} different tables, from {len(runs)} runs, have the same shuffles as version 0.0.1")


if __name__ == "__main__":
    main()
